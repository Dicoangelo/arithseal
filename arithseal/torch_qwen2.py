"""Low-RAM native PyTorch Qwen2ForCausalLM runner for CPU FP32 and MPS FP32/FP16/BF16."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _apply_rope_neox(
    x: Any,
    cos: Any,
    sin: Any,
) -> Any:
    """Apply NeoX/HuggingFace rotary position embeddings to (B, H, L, D)."""
    import torch  # type: ignore

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


def _rms_norm_torch(x: Any, weight: Any, eps: float) -> Any:
    """Qwen2 RMSNorm: variance in FP32, matching HuggingFace Qwen2RMSNorm."""
    import torch  # type: ignore

    in_dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (xf.to(in_dtype)) * weight


class TorchQwen2Runner:
    """Pure PyTorch + safetensors Qwen2ForCausalLM runner for CPU and MPS.

    Stores weights compactly in 2-byte BF16/FP16 (~3.09 GB) and casts per-layer on
    the fly when compute dtype is FP32, preventing 6-12 GB RAM spikes on 16 GB unified memory.
    """

    def __init__(
        self,
        snapshot_dir: str | Path,
        *,
        device: str = "mps",
        dtype: str = "fp16",
        cpu_threads: int = 4,
    ) -> None:
        import torch  # type: ignore
        from safetensors.torch import load_file  # type: ignore

        self.torch = torch
        self.device_name = device
        self.device = torch.device(device)
        self.dtype_name = dtype
        dt_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        if dtype not in dt_map:
            raise ValueError(f"Unsupported torch dtype: {dtype}")
        self.dtype = dt_map[dtype]

        if device == "cpu":
            torch.set_num_threads(cpu_threads)

        self.snapshot_dir = Path(snapshot_dir)
        self.config = json.loads((self.snapshot_dir / "config.json").read_text(encoding="utf-8"))
        self.hidden_size = int(self.config["hidden_size"])
        self.num_layers = int(self.config["num_hidden_layers"])
        self.num_heads = int(self.config["num_attention_heads"])
        self.num_kv_heads = int(self.config["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rms_norm_eps = float(self.config["rms_norm_eps"])
        self.rope_theta = float(self.config.get("rope_theta", 1000000.0))
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # Keep compact 2-byte weights on target device (or CPU for cpu_fp32) to stay ~3.1 GB RAM
        raw = load_file(str(self.snapshot_dir / "model.safetensors"), device="cpu")
        store_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
        self.weights: dict[str, Any] = {}
        for k in list(raw.keys()):
            v = raw.pop(k)
            if v.dtype != store_dtype:
                v = v.to(store_dtype)
            self.weights[k] = v.to(self.device) if device != "cpu" else v

        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        self.inv_freq = inv_freq.to(self.device)

    def _w(self, key: str) -> Any:
        v = self.weights[key]
        return v.to(self.dtype) if v.dtype != self.dtype else v

    def close(self) -> None:
        torch = self.torch
        self.weights.clear()
        gc.collect()
        if self.device_name == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    def _rope_cos_sin(self, seq_len: int, offset: int = 0) -> tuple[Any, Any]:
        torch = self.torch
        pos = torch.arange(offset, offset + seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(self.dtype)[None, None, :, :]
        sin = emb.sin().to(self.dtype)[None, None, :, :]
        return cos, sin

    def _layer_forward(
        self,
        layer_idx: int,
        x: Any,
        *,
        cos: Any,
        sin: Any,
        attn_mask: Any,
        kv_cache: tuple[Any, Any] | None = None,
    ) -> tuple[Any, tuple[Any, Any]]:
        torch = self.torch
        F = torch.nn.functional
        p = f"model.layers.{layer_idx}"
        bsz, seq_len, _ = x.shape

        h = _rms_norm_torch(x, self._w(f"{p}.input_layernorm.weight"), self.rms_norm_eps)

        q = F.linear(h, self._w(f"{p}.self_attn.q_proj.weight"), self._w(f"{p}.self_attn.q_proj.bias"))
        k = F.linear(h, self._w(f"{p}.self_attn.k_proj.weight"), self._w(f"{p}.self_attn.k_proj.bias"))
        v = F.linear(h, self._w(f"{p}.self_attn.v_proj.weight"), self._w(f"{p}.self_attn.v_proj.bias"))

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_neox(q, cos, sin)
        k = _apply_rope_neox(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        # Expand GQA kv heads to match query heads
        k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=attn_mask, scale=self.scale
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        x = x + F.linear(attn_out, self._w(f"{p}.self_attn.o_proj.weight"))

        h2 = _rms_norm_torch(x, self._w(f"{p}.post_attention_layernorm.weight"), self.rms_norm_eps)
        gate = F.silu(F.linear(h2, self._w(f"{p}.mlp.gate_proj.weight")))
        up = F.linear(h2, self._w(f"{p}.mlp.up_proj.weight"))
        mlp_out = F.linear(gate * up, self._w(f"{p}.mlp.down_proj.weight"))
        x = x + mlp_out
        return x, new_cache

    def forward_batch_last_token(
        self,
        token_lists: list[list[int]],
        *,
        pad_id: int = 151643,
        batch_size: int = 16,
        return_pre_norm_hidden: bool = False,
        return_layer_input_idx: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Left-padded batched forward pass returning last-token FP32 logits."""
        torch = self.torch
        F = torch.nn.functional
        all_logits = []
        all_pre_norm = []
        all_layer_in = []

        with torch.no_grad():
            for start in range(0, len(token_lists), batch_size):
                chunk = token_lists[start : start + batch_size]
                bsz = len(chunk)
                max_len = max(len(seq) for seq in chunk)
                padded = np.full((bsz, max_len), pad_id, dtype=np.int64)
                valid_mask = np.zeros((bsz, max_len), dtype=np.bool_)
                for i, seq in enumerate(chunk):
                    L = len(seq)
                    padded[i, max_len - L :] = seq
                    valid_mask[i, max_len - L :] = True

                causal = np.tril(np.ones((max_len, max_len), dtype=np.bool_))
                allow = (causal[None, :, :] & valid_mask[:, None, :]) | np.eye(
                    max_len, dtype=np.bool_
                )[None, :, :]
                mask_np = np.where(allow, 0.0, -1e4).astype(np.float32)
                attn_mask = torch.from_numpy(mask_np[:, None, :, :]).to(
                    device=self.device, dtype=self.dtype
                )
                ids = torch.from_numpy(padded).to(self.device)
                cos, sin = self._rope_cos_sin(max_len, offset=0)

                x = F.embedding(ids, self._w("model.embed_tokens.weight"))
                captured_layer = None
                for idx in range(self.num_layers):
                    if return_layer_input_idx is not None and idx == return_layer_input_idx:
                        captured_layer = x[:, -1, :].detach().to("cpu", dtype=torch.float32).numpy()
                    x, _ = self._layer_forward(idx, x, cos=cos, sin=sin, attn_mask=attn_mask)

                pre_norm_last = x[:, -1, :]
                normed_last = _rms_norm_torch(
                    pre_norm_last, self._w("model.norm.weight"), self.rms_norm_eps
                )
                logits_last = F.linear(normed_last, self._w("model.embed_tokens.weight"))
                if self.device_name == "mps":
                    torch.mps.synchronize()

                all_logits.append(logits_last.detach().to("cpu", dtype=torch.float32).numpy())
                if return_pre_norm_hidden:
                    all_pre_norm.append(
                        pre_norm_last.detach().to("cpu", dtype=torch.float32).numpy()
                    )
                if captured_layer is not None:
                    all_layer_in.append(captured_layer)

        out: dict[str, np.ndarray] = {"logits": np.concatenate(all_logits, axis=0)}
        if return_pre_norm_hidden:
            out["pre_norm_hidden"] = np.concatenate(all_pre_norm, axis=0)
        if return_layer_input_idx is not None and all_layer_in:
            out["layer_input_hidden"] = np.concatenate(all_layer_in, axis=0)
        return out

    def greedy_generate_batch(
        self,
        token_lists: list[list[int]],
        *,
        max_new_tokens: int = 64,
        pad_id: int = 151643,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Batched T=0 greedy decoding with KV cache on PyTorch MPS/CPU."""
        torch = self.torch
        F = torch.nn.functional
        n_total = len(token_lists)
        all_gen_ids: list[list[int]] = [[] for _ in range(n_total)]
        all_margins: list[list[float]] = [[] for _ in range(n_total)]
        all_logprobs: list[list[float]] = [[] for _ in range(n_total)]

        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                chunk = token_lists[start : start + batch_size]
                bsz = len(chunk)
                prompt_indices = list(range(start, start + bsz))
                max_len = max(len(seq) for seq in chunk)

                padded = np.full((bsz, max_len), pad_id, dtype=np.int64)
                valid_mask = np.zeros((bsz, max_len), dtype=np.bool_)
                for i, seq in enumerate(chunk):
                    L = len(seq)
                    padded[i, max_len - L :] = seq
                    valid_mask[i, max_len - L :] = True

                causal = np.tril(np.ones((max_len, max_len), dtype=np.bool_))
                allow = (causal[None, :, :] & valid_mask[:, None, :]) | np.eye(
                    max_len, dtype=np.bool_
                )[None, :, :]
                prefill_mask = torch.from_numpy(
                    np.where(allow, 0.0, -1e4).astype(np.float32)[:, None, :, :]
                ).to(device=self.device, dtype=self.dtype)

                ids = torch.from_numpy(padded).to(self.device)
                cos, sin = self._rope_cos_sin(max_len, offset=0)
                x = F.embedding(ids, self._w("model.embed_tokens.weight"))
                caches: list[tuple[Any, Any] | None] = [None] * self.num_layers
                for idx in range(self.num_layers):
                    x, caches[idx] = self._layer_forward(
                        idx, x, cos=cos, sin=sin, attn_mask=prefill_mask, kv_cache=None
                    )
                offset = max_len
                kv_valid = valid_mask.copy()

                for step in range(max_new_tokens):
                    pre_norm = x[:, -1, :]
                    normed = _rms_norm_torch(
                        pre_norm, self._w("model.norm.weight"), self.rms_norm_eps
                    )
                    logits = F.linear(normed, self._w("model.embed_tokens.weight"))
                    logits_f32 = logits.to(torch.float32)
                    top2_vals, top2_idx = torch.topk(logits_f32, k=2, dim=-1)
                    lse = torch.logsumexp(logits_f32, dim=-1)
                    top1_lp = top2_vals[:, 0] - lse
                    if self.device_name == "mps":
                        torch.mps.synchronize()
                    t2_v = top2_vals.cpu().numpy()
                    t2_i = top2_idx.cpu().numpy()
                    t1_lp = top1_lp.cpu().numpy()

                    next_tokens = np.empty((bsz,), dtype=np.int64)
                    for i in range(bsz):
                        gidx = prompt_indices[i]
                        next_tokens[i] = int(t2_i[i, 0])
                        all_gen_ids[gidx].append(int(t2_i[i, 0]))
                        all_margins[gidx].append(float(t2_v[i, 0] - t2_v[i, 1]))
                        all_logprobs[gidx].append(float(t1_lp[i]))

                    if step + 1 < max_new_tokens:
                        kv_valid = np.concatenate(
                            [kv_valid, np.ones((bsz, 1), dtype=np.bool_)], axis=1
                        )
                        dec_mask = torch.from_numpy(
                            np.where(kv_valid, 0.0, -1e4).astype(np.float32)[:, None, None, :]
                        ).to(device=self.device, dtype=self.dtype)
                        cos_d, sin_d = self._rope_cos_sin(1, offset=offset)
                        next_t = torch.from_numpy(next_tokens[:, None]).to(self.device)
                        x = F.embedding(next_t, self._w("model.embed_tokens.weight"))
                        for idx in range(self.num_layers):
                            x, caches[idx] = self._layer_forward(
                                idx, x, cos=cos_d, sin=sin_d, attn_mask=dec_mask, kv_cache=caches[idx]
                            )
                        offset += 1

                caches.clear()
                if self.device_name == "mps":
                    torch.mps.empty_cache()

        return {
            "generated_ids": all_gen_ids,
            "margins_nats": all_margins,
            "token_logprobs": all_logprobs,
        }
