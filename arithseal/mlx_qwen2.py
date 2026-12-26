"""Lightweight native MLX Qwen2ForCausalLM runner with low-RAM on-the-fly dtype casting & batching."""

from __future__ import annotations

import gc
import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np


def find_local_qwen_snapshot(model_id: str = "Qwen/Qwen2.5-1.5B") -> Path | None:
    """Locate a complete local HuggingFace snapshot directory without network access."""
    hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    repo_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}"
    if not repo_dir.exists():
        return None
    snaps = sorted(glob.glob(str(repo_dir / "snapshots" / "*")))
    for snap in reversed(snaps):
        p = Path(snap)
        if (p / "config.json").exists() and (p / "model.safetensors").exists():
            return p
    return None


class MLXQwen2Runner:
    """Pure mlx.core Qwen2ForCausalLM runner with explicit compute dtype, batching, and KV cache.

    Weights remain stored in native BF16 (~3.09 GB) in unified memory and are cast per-layer
    to the target compute dtype (fp32 / fp16 / bf16) during execution so even full-28-layer
    FP32 execution stays under ~3.6 GB unified RAM on a 16 GB Apple M1 Pro.
    """

    def __init__(self, snapshot_dir: str | Path, dtype: str = "fp16") -> None:
        import mlx.core as mx  # type: ignore

        self.mx = mx
        self.snapshot_dir = Path(snapshot_dir)
        self.dtype_name = dtype
        dt_map = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}
        if dtype not in dt_map:
            raise ValueError(f"Unsupported MLX dtype: {dtype}")
        self.dtype = dt_map[dtype]

        self.config = json.loads((self.snapshot_dir / "config.json").read_text(encoding="utf-8"))
        self.hidden_size = int(self.config["hidden_size"])
        self.num_layers = int(self.config["num_hidden_layers"])
        self.num_heads = int(self.config["num_attention_heads"])
        self.num_kv_heads = int(self.config["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.rms_norm_eps = float(self.config["rms_norm_eps"])
        self.rope_theta = float(self.config.get("rope_theta", 1000000.0))
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # Keep weights in compact 2-byte storage (BF16 natively, or FP16 when requested)
        # and cast per-layer for FP32 to avoid a 6.2 GB + 3.1 GB double allocation.
        raw_weights = mx.load(str(self.snapshot_dir / "model.safetensors"))
        self.weights: dict[str, Any] = {}
        store_dtype = mx.float16 if dtype == "fp16" else mx.bfloat16
        for k in list(raw_weights.keys()):
            v = raw_weights.pop(k)
            self.weights[k] = v.astype(store_dtype) if v.dtype != store_dtype else v
        mx.eval(self.weights)

    def _w(self, key: str) -> Any:
        v = self.weights[key]
        return v.astype(self.dtype) if v.dtype != self.dtype else v

    def close(self) -> None:
        mx = self.mx
        self.weights.clear()
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def _silu(self, x: Any) -> Any:
        mx = self.mx
        return x * mx.sigmoid(x)

    def _layer_forward(
        self,
        layer_idx: int,
        x: Any,
        *,
        offset: int = 0,
        kv_cache: tuple[Any, Any] | None = None,
        attn_mask: Any = None,
    ) -> tuple[Any, tuple[Any, Any]]:
        mx = self.mx
        p = f"model.layers.{layer_idx}"
        bsz, seq_len, _ = x.shape

        h = mx.fast.rms_norm(x, self._w(f"{p}.input_layernorm.weight"), self.rms_norm_eps)

        q = h @ self._w(f"{p}.self_attn.q_proj.weight").T + self._w(f"{p}.self_attn.q_proj.bias")
        k = h @ self._w(f"{p}.self_attn.k_proj.weight").T + self._w(f"{p}.self_attn.k_proj.bias")
        v = h @ self._w(f"{p}.self_attn.v_proj.weight").T + self._w(f"{p}.self_attn.v_proj.bias")

        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(
            q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset
        )

        if kv_cache is not None:
            k = mx.concatenate([kv_cache[0], k], axis=2)
            v = mx.concatenate([kv_cache[1], v], axis=2)
        new_cache = (k, v)

        mask = attn_mask
        if mask is None and seq_len > 1:
            mask = "causal"

        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
        x = x + (attn_out @ self._w(f"{p}.self_attn.o_proj.weight").T)

        h2 = mx.fast.rms_norm(x, self._w(f"{p}.post_attention_layernorm.weight"), self.rms_norm_eps)
        gate = self._silu(h2 @ self._w(f"{p}.mlp.gate_proj.weight").T)
        up = h2 @ self._w(f"{p}.mlp.up_proj.weight").T
        mlp_out = (gate * up) @ self._w(f"{p}.mlp.down_proj.weight").T
        x = x + mlp_out
        return x, new_cache

    def _layer_forward_split_post_attn(
        self,
        layer_idx: int,
        x: Any,
        *,
        attn_mask: Any = None,
    ) -> tuple[Any, Any]:
        """Run layer forward, also returning the post-attention hidden state before MLP RMSNorm."""
        mx = self.mx
        p = f"model.layers.{layer_idx}"
        bsz, seq_len, _ = x.shape

        h = mx.fast.rms_norm(x, self._w(f"{p}.input_layernorm.weight"), self.rms_norm_eps)
        q = h @ self._w(f"{p}.self_attn.q_proj.weight").T + self._w(f"{p}.self_attn.q_proj.bias")
        k = h @ self._w(f"{p}.self_attn.k_proj.weight").T + self._w(f"{p}.self_attn.k_proj.bias")
        v = h @ self._w(f"{p}.self_attn.v_proj.weight").T + self._w(f"{p}.self_attn.v_proj.bias")

        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0
        )
        k = mx.fast.rope(
            k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0
        )
        mask = attn_mask if attn_mask is not None else ("causal" if seq_len > 1 else None)
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
        x_post_attn = x + (attn_out @ self._w(f"{p}.self_attn.o_proj.weight").T)

        h2 = mx.fast.rms_norm(
            x_post_attn, self._w(f"{p}.post_attention_layernorm.weight"), self.rms_norm_eps
        )
        gate = self._silu(h2 @ self._w(f"{p}.mlp.gate_proj.weight").T)
        up = h2 @ self._w(f"{p}.mlp.up_proj.weight").T
        mlp_out = (gate * up) @ self._w(f"{p}.mlp.down_proj.weight").T
        x_out = x_post_attn + mlp_out
        return x_out, x_post_attn

    def apply_radix16_weight_quantization(
        self,
        layer_modes: dict[int, str],
        *,
        quantize_lm_head_mode: str | None = None,
    ) -> None:
        """In-place GPU-accelerated exact H_128 + E8M0 + Radix-16 INT4 weight quantization.

        layer_modes maps layer_idx -> one of {"s2", "s1_drop", "s1_direct"}.
        Matches arithseal.quant.quantize_radix16 mathematically on every 128-element block.
        """
        from arithseal.quant import fwht_128

        mx = self.mx
        h128_np = fwht_128(np.eye(128, dtype=np.float64)).astype(np.float32)
        h128 = mx.array(h128_np)

        def _q_mat(w_arr: Any, mode: str) -> Any:
            orig_shape = w_arr.shape
            wf = w_arr.astype(mx.float32).reshape(-1, 128)
            rot = wf @ h128
            amax = mx.max(mx.abs(rot), axis=-1, keepdims=True)
            eps = mx.array(1e-30, dtype=mx.float32)
            if mode in ("s2", "s1_drop"):
                exp = mx.where(amax > 0.0, mx.ceil(mx.log2(mx.maximum(amax, eps) / 127.0)), -127.0)
                exp = mx.clip(exp, -127.0, 127.0)
                scale = mx.power(mx.array(2.0, dtype=mx.float32), exp)
                q_full = mx.clip(mx.round(rot / scale), -128.0, 127.0)
                if mode == "s2":
                    recon_rot = q_full * scale
                else:
                    # Zero-copy S=2 -> S=1 slice drop with +0.5*s_coarse (+8*s_fine) midpoint offset
                    q0 = mx.floor(q_full / 16.0)
                    recon_rot = (q0 * 16.0 + 8.0) * scale
            elif mode == "s1_direct":
                exp = mx.where(amax > 0.0, mx.ceil(mx.log2(mx.maximum(amax, eps) / 7.5)), -123.0)
                exp = mx.clip(exp, -123.0, 127.0)
                scale = mx.power(mx.array(2.0, dtype=mx.float32), exp)
                q0 = mx.clip(mx.floor(rot / scale), -8.0, 7.0)
                recon_rot = (q0 + 0.5) * scale
            else:
                raise ValueError(f"Unknown radix16 mode: {mode}")
            unrot = (recon_rot @ h128).reshape(orig_shape)
            return unrot.astype(w_arr.dtype)

        proj_suffixes = (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        )
        for layer_idx, mode in sorted(layer_modes.items()):
            for suf in proj_suffixes:
                key = f"model.layers.{layer_idx}.{suf}"
                self.weights[key] = _q_mat(self.weights[key], mode)
            if layer_idx % 4 == 3:
                mx.eval(self.weights)

        if quantize_lm_head_mode is not None:
            # Tied embedding weight acts as lm_head; keep embed_tokens intact, store separate lm_head
            self.weights["lm_head.weight"] = _q_mat(
                self.weights["model.embed_tokens.weight"], quantize_lm_head_mode
            )
        mx.eval(self.weights)

    def _lm_head_weight(self) -> Any:
        if "lm_head.weight" in self.weights:
            return self._w("lm_head.weight")
        return self._w("model.embed_tokens.weight")

    def forward_batch_last_token(
        self,
        token_lists: list[list[int]],
        *,
        pad_id: int = 151643,
        batch_size: int = 16,
        return_pre_norm_hidden: bool = False,
        return_last_layer_post_attn: bool = False,
    ) -> dict[str, np.ndarray]:
        """Left-padded batched forward pass returning last-token FP32 logits (and optional hiddens)."""
        mx = self.mx
        all_logits = []
        all_pre_norm = []
        all_post_attn = []

        for start in range(0, len(token_lists), batch_size):
            chunk = token_lists[start : start + batch_size]
            bsz = len(chunk)
            max_len = max(len(seq) for seq in chunk)
            padded = np.full((bsz, max_len), pad_id, dtype=np.int32)
            valid_mask = np.zeros((bsz, max_len), dtype=np.bool_)
            for i, seq in enumerate(chunk):
                L = len(seq)
                padded[i, max_len - L :] = seq
                valid_mask[i, max_len - L :] = True

            causal = np.tril(np.ones((max_len, max_len), dtype=np.bool_))
            allow = causal[None, :, :] & valid_mask[:, None, :]
            diag = np.eye(max_len, dtype=np.bool_)[None, :, :]
            allow = allow | diag
            mask_np = np.where(allow, 0.0, -1e4).astype(np.float32)
            attn_mask = mx.array(mask_np[:, None, :, :]).astype(self.dtype)

            ids = mx.array(padded)
            x = self._w("model.embed_tokens.weight")[ids]
            captured_post_attn = None
            for idx in range(self.num_layers):
                if return_last_layer_post_attn and idx == self.num_layers - 1:
                    x, x_pa = self._layer_forward_split_post_attn(idx, x, attn_mask=attn_mask)
                    captured_post_attn = x_pa[:, -1, :]
                else:
                    x, _ = self._layer_forward(idx, x, offset=0, kv_cache=None, attn_mask=attn_mask)
                if self.dtype_name == "fp32" and (idx % 4 == 3):
                    mx.eval(x)

            pre_norm_last = x[:, -1, :]
            normed_last = mx.fast.rms_norm(
                pre_norm_last, self._w("model.norm.weight"), self.rms_norm_eps
            )
            logits_last = normed_last @ self._lm_head_weight().T

            eval_list = [logits_last]
            if return_pre_norm_hidden:
                eval_list.append(pre_norm_last)
            if captured_post_attn is not None:
                eval_list.append(captured_post_attn)
            mx.eval(*eval_list)

            all_logits.append(np.asarray(logits_last.astype(mx.float32), dtype=np.float32))
            if return_pre_norm_hidden:
                all_pre_norm.append(np.asarray(pre_norm_last.astype(mx.float32), dtype=np.float32))
            if captured_post_attn is not None:
                all_post_attn.append(
                    np.asarray(captured_post_attn.astype(mx.float32), dtype=np.float32)
                )

        out: dict[str, np.ndarray] = {"logits": np.concatenate(all_logits, axis=0)}
        if return_pre_norm_hidden:
            out["pre_norm_hidden"] = np.concatenate(all_pre_norm, axis=0)
        if return_last_layer_post_attn and all_post_attn:
            out["last_layer_post_attn"] = np.concatenate(all_post_attn, axis=0)
        return out

    def greedy_generate_batch(
        self,
        token_lists: list[list[int]],
        *,
        max_new_tokens: int = 64,
        pad_id: int = 151643,
        batch_size: int = 16,
        step_hook: Callable[[np.ndarray, np.ndarray, int, list[int]], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Batched T=0 greedy decoding with KV cache, tracking top-2 margins per step.

        step_hook(logits_np, pre_norm_np, step, prompt_indices) -> optional modified logits_np
        allows injecting silicon/NPU perturbation OR running live margin-gated escalation!
        """
        mx = self.mx
        n_total = len(token_lists)
        all_gen_ids: list[list[int]] = [[] for _ in range(n_total)]
        all_margins: list[list[float]] = [[] for _ in range(n_total)]
        all_logprobs: list[list[float]] = [[] for _ in range(n_total)]
        all_top2: list[list[tuple[int, int]]] = [[] for _ in range(n_total)]

        for start in range(0, n_total, batch_size):
            chunk = token_lists[start : start + batch_size]
            bsz = len(chunk)
            prompt_indices = list(range(start, start + bsz))
            max_len = max(len(seq) for seq in chunk)

            padded = np.full((bsz, max_len), pad_id, dtype=np.int32)
            valid_mask = np.zeros((bsz, max_len), dtype=np.bool_)
            for i, seq in enumerate(chunk):
                L = len(seq)
                padded[i, max_len - L :] = seq
                valid_mask[i, max_len - L :] = True

            causal = np.tril(np.ones((max_len, max_len), dtype=np.bool_))
            allow = (causal[None, :, :] & valid_mask[:, None, :]) | np.eye(max_len, dtype=np.bool_)[
                None, :, :
            ]
            prefill_mask = mx.array(np.where(allow, 0.0, -np.inf).astype(np.float32)[:, None, :, :]).astype(
                self.dtype
            )

            ids = mx.array(padded)
            x = self._w("model.embed_tokens.weight")[ids]
            caches: list[tuple[Any, Any] | None] = [None] * self.num_layers
            for idx in range(self.num_layers):
                x, caches[idx] = self._layer_forward(
                    idx, x, offset=0, kv_cache=None, attn_mask=prefill_mask
                )
            offset = max_len
            # Running valid mask over KV positions for decode steps
            kv_valid = valid_mask.copy()

            for step in range(max_new_tokens):
                pre_norm = x[:, -1, :]
                normed = mx.fast.rms_norm(
                    pre_norm, self._w("model.norm.weight"), self.rms_norm_eps
                )
                logits = normed @ self._lm_head_weight().T
                mx.eval(logits, pre_norm)
                logits_np = np.asarray(logits.astype(mx.float32), dtype=np.float64)
                pre_norm_np = np.asarray(pre_norm.astype(mx.float32), dtype=np.float64)

                if step_hook is not None:
                    logits_np = step_hook(logits_np, pre_norm_np, step, prompt_indices)

                # Extract top-2 tokens & margins per row
                next_tokens = np.empty((bsz,), dtype=np.int32)
                for i in range(bsz):
                    row = logits_np[i]
                    t2_idx = np.argpartition(row, -2)[-2:]
                    if row[t2_idx[1]] > row[t2_idx[0]]:
                        a, b = int(t2_idx[1]), int(t2_idx[0])
                    else:
                        a, b = int(t2_idx[0]), int(t2_idx[1])
                    margin = float(row[a] - row[b])
                    max_z = float(row[a])
                    lse = max_z + math.log(float(np.sum(np.exp(row - max_z))))
                    top_lp = float(row[a] - lse)
                    next_tokens[i] = a
                    gidx = prompt_indices[i]
                    all_gen_ids[gidx].append(a)
                    all_margins[gidx].append(margin)
                    all_logprobs[gidx].append(top_lp)
                    all_top2[gidx].append((a, b))

                if step + 1 < max_new_tokens:
                    kv_valid = np.concatenate([kv_valid, np.ones((bsz, 1), dtype=np.bool_)], axis=1)
                    dec_mask = mx.array(
                        np.where(kv_valid, 0.0, -np.inf).astype(np.float32)[:, None, None, :]
                    ).astype(self.dtype)
                    next_id_arr = mx.array(next_tokens[:, None])
                    x = self._w("model.embed_tokens.weight")[next_id_arr]
                    for idx in range(self.num_layers):
                        x, caches[idx] = self._layer_forward(
                            idx, x, offset=offset, kv_cache=caches[idx], attn_mask=dec_mask
                        )
                    offset += 1

            # Free KV caches per batch
            caches.clear()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

        return {
            "generated_ids": all_gen_ids,
            "margins_nats": all_margins,
            "token_logprobs": all_logprobs,
            "top2_ids": all_top2,
        }
