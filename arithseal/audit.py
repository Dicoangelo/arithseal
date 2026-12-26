"""Real Qwen/Qwen2.5-1.5B and standalone tiny-Transformer numerical audits for ArithSeal."""

from __future__ import annotations

import gc
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from arithseal.gate import (
    DEFAULT_TAU_GRID,
    evaluate_kill_criteria,
    evaluate_single_step_margin_gate,
    kl_divergence_from_logits,
    rmsnorm_fp64,
    rmsnorm_lowp,
    run_dual_call_canary,
    softmax_fp64,
    theorem1_flip_kl_bound,
)
from arithseal.kernels.triton_assoc import assoc_rmsnorm_numpy_q32
from arithseal.mlx_qwen2 import MLXQwen2Runner, find_local_qwen_snapshot
from arithseal.probe import _cast_bf16_as_fp64, simulate_nvidia_b200_dot
from arithseal.prompts import (
    MultipleChoicePrompt,
    build_autoregressive_prompts,
    build_mc_prompts,
)
from arithseal.quant import (
    fp4_e2m1_pigeonhole_audit,
    q32_linear,
    q32_linear_candidate_rows,
    quantize_radix16,
    verify_q32_invariance,
)
from arithseal.torch_qwen2 import TorchQwen2Runner

# ---------------------------------------------------------------------------
# Statistical Metrics & Theorem 2 Log-Log Flip Law Fitting
# ---------------------------------------------------------------------------


def compute_mc_and_vocab_metrics(
    logits_ref: np.ndarray,
    logits_arm: np.ndarray,
    choice_token_ids: list[int],
    truth_indices: np.ndarray,
) -> dict[str, Any]:
    """Compute exact 4-way MC metrics (Acc, |Delta Acc|, F_corr, mean_KL) and full-vocab metrics."""
    z_ref = np.asarray(logits_ref, dtype=np.float64)
    z_arm = np.asarray(logits_arm, dtype=np.float64)
    n = z_ref.shape[0]

    # 4-way choice distribution over {" A", " B", " C", " D"}
    mc_ref = z_ref[:, choice_token_ids]
    mc_arm = z_arm[:, choice_token_ids]
    pred_ref = np.argmax(mc_ref, axis=-1)
    pred_arm = np.argmax(mc_arm, axis=-1)

    corr_ref = pred_ref == truth_indices
    corr_arm = pred_arm == truth_indices
    acc_ref = float(np.mean(corr_ref))
    acc_arm = float(np.mean(corr_arm))

    flips_mc = pred_arm != pred_ref
    flip_1_to_0 = int(np.sum(corr_ref & (~corr_arm)))
    flip_0_to_1 = int(np.sum((~corr_ref) & corr_arm))
    f_corr = float(np.mean(flips_mc))
    kl_4way = kl_divergence_from_logits(mc_ref, mc_arm)

    # Full-vocabulary next-token distribution
    v_ref = np.argmax(z_ref, axis=-1)
    v_arm = np.argmax(z_arm, axis=-1)
    f_vocab = float(np.mean(v_arm != v_ref))
    kl_vocab = kl_divergence_from_logits(z_ref, z_arm)
    max_diff = float(np.max(np.abs(z_arm - z_ref)))

    return {
        "n_prompts": n,
        "mc_4way": {
            "acc_ref": acc_ref,
            "acc_arm": acc_arm,
            "delta_acc": acc_arm - acc_ref,
            "abs_delta_acc": abs(acc_arm - acc_ref),
            "flip_count": int(np.sum(flips_mc)),
            "f_corr": f_corr,
            "flip_1_to_0": flip_1_to_0,
            "flip_0_to_1": flip_0_to_1,
            "mean_kl": float(np.mean(kl_4way)),
            "p99_kl": float(np.percentile(kl_4way, 99)),
        },
        "full_vocab": {
            "flip_count": int(np.sum(v_arm != v_ref)),
            "f_vocab": f_vocab,
            "mean_kl": float(np.mean(kl_vocab)),
            "p99_kl": float(np.percentile(kl_vocab, 99)),
            "max_logit_abs_diff": max_diff,
        },
    }


def fit_theorem2_flip_law(points: list[tuple[str, float, float]]) -> dict[str, Any]:
    """Fit log(F) = alpha * log(mean_KL) + log(kappa) to test Theorem 2's 0.50 exponent."""
    valid = [(name, kl, f) for (name, kl, f) in points if kl > 1e-14 and f > 0.0]
    if len(valid) < 2:
        return {
            "num_points": len(valid),
            "points": [{"arm": n, "mean_kl": kl, "flip_rate": f} for (n, kl, f) in valid],
            "empirical_exponent_alpha": None,
            "theorem2_predicted_exponent": 0.50,
            "r2_log": None,
            "kappa_emp": None,
        }
    log_kl = np.array([math.log(kl) for (_, kl, _) in valid], dtype=np.float64)
    log_f = np.array([math.log(f) for (_, _, f) in valid], dtype=np.float64)
    slope, intercept = np.polyfit(log_kl, log_f, 1)
    pred = slope * log_kl + intercept
    ss_res = float(np.sum((log_f - pred) ** 2))
    ss_tot = float(np.sum((log_f - np.mean(log_f)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    # Also compute median F / sqrt(KL) for zero-exponent-fixed kappa_emp
    kappa_fixed_half = float(np.median([f / math.sqrt(kl) for (_, kl, f) in valid]))
    return {
        "num_points": len(valid),
        "points": [{"arm": n, "mean_kl": kl, "flip_rate": f} for (n, kl, f) in valid],
        "empirical_exponent_alpha": float(slope),
        "theorem2_predicted_exponent": 0.50,
        "abs_exponent_error_vs_0_50": abs(float(slope) - 0.50),
        "r2_log": float(r2),
        "kappa_fit": float(math.exp(intercept)),
        "kappa_fixed_sqrt_median": kappa_fixed_half,
    }


def summarize_trajectory_divergence(
    ref_ids: list[list[int]],
    ref_margins: list[list[float]],
    arm_ids: list[list[int]],
) -> dict[str, Any]:
    """Measure exact first-divergence step t_div and top-2 margin Delta(t_div) across chains."""
    n = len(ref_ids)
    t_divs: list[int] = []
    div_margins: list[float] = []
    for i in range(n):
        r_seq = ref_ids[i]
        a_seq = arm_ids[i]
        for t in range(min(len(r_seq), len(a_seq))):
            if r_seq[t] != a_seq[t]:
                t_divs.append(t)
                div_margins.append(float(ref_margins[i][t]))
                break

    all_m = np.array([m for seq in ref_margins for m in seq], dtype=np.float64)
    n_div = len(t_divs)
    return {
        "num_prompts": n,
        "tokens_per_prompt": len(ref_ids[0]) if n > 0 else 0,
        "diverged_prompts": n_div,
        "trajectory_divergence_rate": float(n_div / n) if n > 0 else 0.0,
        "exact_match_rate": float((n - n_div) / n) if n > 0 else 1.0,
        "first_div_step_median": float(np.median(t_divs)) if t_divs else None,
        "first_div_step_mean": float(np.mean(t_divs)) if t_divs else None,
        "first_div_step_min": int(min(t_divs)) if t_divs else None,
        "first_div_step_max": int(max(t_divs)) if t_divs else None,
        "margin_at_div_median_nats": float(np.median(div_margins)) if div_margins else None,
        "margin_at_div_mean_nats": float(np.mean(div_margins)) if div_margins else None,
        "share_splits_below_0_1_nats": (
            float(np.mean(np.array(div_margins) < 0.10)) if div_margins else 0.0
        ),
        "share_splits_below_0_25_nats": (
            float(np.mean(np.array(div_margins) < 0.25)) if div_margins else 0.0
        ),
        "share_all_ref_positions_below_0_1_nats": float(np.mean(all_m < 0.10)),
        "share_all_ref_positions_below_0_25_nats": float(np.mean(all_m < 0.25)),
    }


# ---------------------------------------------------------------------------
# Linear Q32 vs Non-Linear RMSNorm / SiLU / Softmax Attribution (Kill K3)
# ---------------------------------------------------------------------------


def _silu_fp64(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    return xf / (1.0 + np.exp(-np.clip(xf, -80.0, 80.0)))


def _silu_lowp(x: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "fp16":
        xf = np.asarray(x, dtype=np.float16)
        sig = (np.float16(1.0) / (np.float16(1.0) + np.exp((-xf).astype(np.float32)).astype(np.float16))).astype(
            np.float16
        )
        return (xf * sig).astype(np.float64)
    if dtype_name == "bf16":
        xf = _cast_bf16_as_fp64(x)
        sig = _cast_bf16_as_fp64(1.0 / (1.0 + np.exp(-np.clip(xf, -80.0, 80.0))))
        return _cast_bf16_as_fp64(xf * sig)
    raise ValueError(dtype_name)


def _linear_lowp(x: np.ndarray, w: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "fp16":
        # FP16 inputs, FP32 internal accumulation (matching Apple Metal/Tensor Core GEMM), FP16 output
        xf = np.asarray(x, dtype=np.float16).astype(np.float32)
        wf = np.asarray(w, dtype=np.float16).astype(np.float32)
        return (xf @ wf.T).astype(np.float16).astype(np.float64)
    if dtype_name == "bf16":
        xf = _cast_bf16_as_fp64(x)
        wf = _cast_bf16_as_fp64(w)
        # BF16 inputs, FP32 internal accumulation, BF16 output
        return _cast_bf16_as_fp64(xf.astype(np.float32) @ wf.astype(np.float32).T)
    raise ValueError(dtype_name)


def run_layer_block_q32_vs_nonlinear_attribution(
    h_post_attn: np.ndarray,
    *,
    w_post_ln: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    w_final_ln: np.ndarray,
    w_lm_head: np.ndarray,
    rms_norm_eps: float = 1e-6,
    choice_token_ids: list[int] | None = None,
    truth_indices: np.ndarray | None = None,
    qw_head_precomputed: Any | None = None,
) -> dict[str, Any]:
    """Compare exact FP64 vs lowp vs (Q32 linear + lowp norm/SiLU) vs (Q32 linear + FP64 norm/SiLU).

    Directly measures arXiv:2612.40897v1 Limitation 4 and Kill Criterion K3 on real
    Qwen2.5-1.5B final Transformer MLP + final RMSNorm + tied LM-head weights & hidden states!
    """
    x0 = np.asarray(h_post_attn, dtype=np.float64)
    w_pln = np.asarray(w_post_ln, dtype=np.float64)
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    w_fln = np.asarray(w_final_ln, dtype=np.float64)
    w_head = np.asarray(w_lm_head, dtype=np.float64)

    # 1. Exact FP64 Reference (FP64 linear + FP64 RMSNorm/SiLU/Softmax)
    h1_ref = rmsnorm_fp64(x0, w_pln, eps=rms_norm_eps)
    mlp_ref = (_silu_fp64(h1_ref @ wg.T) * (h1_ref @ wu.T)) @ wd.T
    x_final_ref = x0 + mlp_ref
    h_final_ref = rmsnorm_fp64(x_final_ref, w_fln, eps=rms_norm_eps)
    logits_fp64 = h_final_ref @ w_head.T

    # Pre-quantize weights ONCE to Radix-16 INT4 S=2 with H_128 + E8M0
    qw_g = quantize_radix16(wg, slices=2, rotate=True)
    qw_u = quantize_radix16(wu, slices=2, rotate=True)
    qw_d = quantize_radix16(wd, slices=2, rotate=True)
    qw_head = (
        qw_head_precomputed
        if qw_head_precomputed is not None
        else quantize_radix16(w_head, slices=2, rotate=True)
    )

    # 2. Full Associative Q32 (S=2) linear + FP64 RMSNorm/SiLU/Softmax
    qx_1 = quantize_radix16(h1_ref, slices=2, rotate=True)
    g_q32, _ = q32_linear(qx_1, qw_g)
    u_q32, _ = q32_linear(qx_1, qw_u)
    mid_q32_fp64 = _silu_fp64(g_q32) * u_q32
    qx_mid = quantize_radix16(mid_q32_fp64, slices=2, rotate=True)
    d_q32, _ = q32_linear(qx_mid, qw_d)
    x_fin_q32_fp64 = x0 + d_q32
    h_fin_q32_fp64 = rmsnorm_fp64(x_fin_q32_fp64, w_fln, eps=rms_norm_eps)
    qx_fin = quantize_radix16(h_fin_q32_fp64, slices=2, rotate=True)
    logits_q32_fp64, meta_head = q32_linear(qx_fin, qw_head)

    def _compare(z_arm: np.ndarray, label: str) -> dict[str, Any]:
        v_ref = np.argmax(logits_fp64, axis=-1)
        v_arm = np.argmax(z_arm, axis=-1)
        kl_v = kl_divergence_from_logits(logits_fp64, z_arm)
        # Also test softmax rounding drift in low precision when relevant
        entry: dict[str, Any] = {
            "label": label,
            "vocab_flips": int(np.sum(v_arm != v_ref)),
            "vocab_flip_rate": float(np.mean(v_arm != v_ref)),
            "mean_kl_vocab": float(np.mean(kl_v)),
            "max_logit_abs_diff": float(np.max(np.abs(z_arm - logits_fp64))),
        }
        if choice_token_ids is not None and truth_indices is not None:
            mc_ref = logits_fp64[:, choice_token_ids]
            mc_arm = z_arm[:, choice_token_ids]
            entry["mc_flips"] = int(np.sum(np.argmax(mc_arm, axis=-1) != np.argmax(mc_ref, axis=-1)))
            entry["mc_flip_rate"] = float(
                np.mean(np.argmax(mc_arm, axis=-1) != np.argmax(mc_ref, axis=-1))
            )
            entry["mean_kl_mc"] = float(np.mean(kl_divergence_from_logits(mc_ref, mc_arm)))
        return entry

    regimes: dict[str, Any] = {
        "q32_linear_plus_fp64_nonlinear": _compare(logits_q32_fp64, "Q32-S2 linear + FP64 RMSNorm/SiLU/Softmax"),
    }

    for dt in ("bf16", "fp16"):
        # 3a. Full low-precision baseline (lowp linear + lowp RMSNorm/SiLU + lowp residual)
        h1_lp = rmsnorm_lowp(x0, w_pln, dtype_name=dt, eps=rms_norm_eps)
        g_lp = _linear_lowp(h1_lp, wg, dt)
        u_lp = _linear_lowp(h1_lp, wu, dt)
        mid_lp = (
            (_silu_lowp(g_lp, dt).astype(np.float16) * u_lp.astype(np.float16)).astype(np.float64)
            if dt == "fp16"
            else _cast_bf16_as_fp64(_silu_lowp(g_lp, dt) * u_lp)
        )
        d_lp = _linear_lowp(mid_lp, wd, dt)
        x_fin_lp = (
            (x0.astype(np.float16) + d_lp.astype(np.float16)).astype(np.float64)
            if dt == "fp16"
            else _cast_bf16_as_fp64(_cast_bf16_as_fp64(x0) + d_lp)
        )
        h_fin_lp = rmsnorm_lowp(x_fin_lp, w_fln, dtype_name=dt, eps=rms_norm_eps)
        logits_lp = _linear_lowp(h_fin_lp, w_head, dt)

        # 3b. Linear-only associative Q32 + low-precision RMSNorm/SiLU/Softmax
        qx_1_lp = quantize_radix16(h1_lp, slices=2, rotate=True)
        g_q32_lp, _ = q32_linear(qx_1_lp, qw_g)
        u_q32_lp, _ = q32_linear(qx_1_lp, qw_u)
        mid_q32_lp = (
            (_silu_lowp(g_q32_lp, dt).astype(np.float16) * u_q32_lp.astype(np.float16)).astype(
                np.float64
            )
            if dt == "fp16"
            else _cast_bf16_as_fp64(_silu_lowp(g_q32_lp, dt) * _cast_bf16_as_fp64(u_q32_lp))
        )
        qx_mid_lp = quantize_radix16(mid_q32_lp, slices=2, rotate=True)
        d_q32_lp, _ = q32_linear(qx_mid_lp, qw_d)
        x_fin_q32_lp = (
            (x0.astype(np.float16) + d_q32_lp.astype(np.float16)).astype(np.float64)
            if dt == "fp16"
            else _cast_bf16_as_fp64(_cast_bf16_as_fp64(x0) + _cast_bf16_as_fp64(d_q32_lp))
        )
        h_fin_q32_lp = rmsnorm_lowp(x_fin_q32_lp, w_fln, dtype_name=dt, eps=rms_norm_eps)
        qx_fin_lp = quantize_radix16(h_fin_q32_lp, slices=2, rotate=True)
        logits_q32_lp, _ = q32_linear(qx_fin_lp, qw_head)
        # Apply low-precision softmax evaluation drift check on output logits
        probs_fp64 = softmax_fp64(logits_q32_lp)
        if dt == "fp16":
            z_s = logits_q32_lp.astype(np.float16)
            z_s = (z_s - np.max(z_s, axis=-1, keepdims=True)).astype(np.float16)
            e_s = np.exp(z_s.astype(np.float32)).astype(np.float16)
            p_lp = (e_s / np.sum(e_s, axis=-1, keepdims=True, dtype=np.float32)).astype(np.float64)
        else:
            z_s = _cast_bf16_as_fp64(logits_q32_lp)
            z_s = _cast_bf16_as_fp64(z_s - np.max(z_s, axis=-1, keepdims=True))
            e_s = _cast_bf16_as_fp64(np.exp(np.clip(z_s, -80.0, 0.0)))
            p_lp = _cast_bf16_as_fp64(e_s / np.sum(e_s, axis=-1, keepdims=True))
        softmax_l1_drift = float(np.mean(np.sum(np.abs(probs_fp64 - p_lp), axis=-1)))

        base_entry = _compare(logits_lp, f"{dt.upper()} linear + {dt.upper()} RMSNorm/SiLU/Softmax")
        q32_lp_entry = _compare(
            logits_q32_lp, f"Q32-S2 linear + {dt.upper()} RMSNorm/SiLU/Softmax"
        )
        q32_lp_entry["output_softmax_mean_l1_drift"] = softmax_l1_drift

        base_flips = base_entry["vocab_flips"]
        surv_flips = q32_lp_entry["vocab_flips"]
        fp64_flips = regimes["q32_linear_plus_fp64_nonlinear"]["vocab_flips"]
        surv_share = float(surv_flips / base_flips) if base_flips > 0 else 0.0

        # 3c (v0.2 K3-v2 Arm 2): Associative Q32 RMSNorm + lowp linear (isolates norm fix alone)
        h1_q32n = assoc_rmsnorm_numpy_q32(x0, w_pln, eps=rms_norm_eps)
        g_q32n = _linear_lowp(h1_q32n, wg, dt)
        u_q32n = _linear_lowp(h1_q32n, wu, dt)
        mid_q32n = (
            (_silu_fp64(g_q32n) * u_q32n).astype(np.float16).astype(np.float64)
            if dt == "fp16"
            else _cast_bf16_as_fp64(_silu_fp64(g_q32n) * u_q32n)
        )
        d_q32n = _linear_lowp(mid_q32n, wd, dt)
        x_fin_q32n = x0 + d_q32n
        h_fin_q32n = assoc_rmsnorm_numpy_q32(x_fin_q32n, w_fln, eps=rms_norm_eps)
        logits_q32n_lp_lin = _linear_lowp(h_fin_q32n, w_head, dt)
        q32n_lp_entry = _compare(
            logits_q32n_lp_lin, f"{dt.upper()} linear + Q32-assoc RMSNorm/FP64 SiLU"
        )

        # 3d (v0.2 K3-v2 Arm 3): Full-stack associative (Q32 linear + Q32-assoc RMSNorm + FP64 SiLU)
        qx_1_full = quantize_radix16(h1_q32n, slices=2, rotate=True)
        g_full, _ = q32_linear(qx_1_full, qw_g)
        u_full, _ = q32_linear(qx_1_full, qw_u)
        mid_full = _silu_fp64(g_full) * u_full
        qx_mid_full = quantize_radix16(mid_full, slices=2, rotate=True)
        d_full, _ = q32_linear(qx_mid_full, qw_d)
        h_fin_full = assoc_rmsnorm_numpy_q32(x0 + d_full, w_fln, eps=rms_norm_eps)
        qx_fin_full = quantize_radix16(h_fin_full, slices=2, rotate=True)
        logits_full_assoc, _ = q32_linear(qx_fin_full, qw_head)
        full_assoc_entry = _compare(
            logits_full_assoc, "Full-stack Q32 linear + Q32-assoc RMSNorm + FP64 SiLU"
        )
        full_flips = full_assoc_entry["vocab_flips"]
        k3_v2_eliminated_share = (
            float((base_flips - full_flips) / base_flips) if base_flips > 0 else 1.0
        )

        regimes[dt] = {
            "lowp_baseline": base_entry,
            "q32_linear_plus_lowp_nonlinear": q32_lp_entry,
            "lowp_linear_plus_q32_assoc_rmsnorm": q32n_lp_entry,
            "full_stack_q32_assoc": full_assoc_entry,
            "surviving_vocab_flip_share_under_q32_only": surv_share,
            "residual_flips_eliminated_by_fp64_nonlinear": max(0, surv_flips - fp64_flips),
            "k3_v2_full_stack_flip_reduction_share": k3_v2_eliminated_share,
        }

    return {
        "n_prompts": int(x0.shape[0]),
        "q32_int64_non_overflow_verified": meta_head["int64_non_overflow_verified"],
        "regimes": regimes,
        "logits_fp64": logits_fp64,
        "logits_q32_fp64": logits_q32_fp64,
    }


# ---------------------------------------------------------------------------
# Calibrated B200 Bias and NPU Handoff Noise Perturbations
# ---------------------------------------------------------------------------


def calibrate_b200_k1536_bias(k: int = 1536, seed: int = 2026) -> dict[str, float]:
    """Calibrate exact NVIDIA B200 systematic truncation error scale at hidden dim k=1536."""
    rng = np.random.default_rng(seed)
    x_pos = rng.uniform(0.0, 1.0, size=k).astype(np.float16).astype(np.float64)
    y_pos = rng.uniform(0.0, 1.0, size=k).astype(np.float16).astype(np.float64)
    ref_pos = float(np.sum(x_pos * y_pos))
    b200_pos = simulate_nvidia_b200_dot(x_pos, y_pos, input_fmt="fp16")
    rel_pos = (b200_pos - ref_pos) / ref_pos

    # Also measure RMS signed truncation error on zero-mean Gaussian LLM-like dot products (k=1536)
    errs = []
    for _ in range(32):
        xg = rng.standard_normal(k).astype(np.float16).astype(np.float64)
        yg = (rng.standard_normal(k) / math.sqrt(k)).astype(np.float16).astype(np.float64)
        ref_g = float(np.sum(xg * yg))
        b200_g = simulate_nvidia_b200_dot(xg, yg, input_fmt="fp16")
        errs.append(b200_g - ref_g)
    # Compound across 28 Transformer layers (~56 matrix reductions + final LM head)
    single_dot_rms = float(np.sqrt(np.mean(np.array(errs) ** 2)))
    compound_28layer_logit_sigma = single_dot_rms * math.sqrt(56.0) * 6.0
    return {
        "k": k,
        "non_negative_signed_rel_bias": rel_pos,
        "single_dot_gaussian_rms_err": single_dot_rms,
        "calibrated_28layer_logit_perturbation_sigma": max(compound_28layer_logit_sigma, 0.015),
    }


# ---------------------------------------------------------------------------
# Standalone Tiny Deterministic Transformer Audit (CI-safe, < 1s, zero weights)
# ---------------------------------------------------------------------------


def run_tiny_transformer_audit(
    *,
    n_prompts: int = 1000,
    n_traj: int = 32,
    traj_len: int = 32,
    d_model: int = 128,
    vocab: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """Self-contained deterministic 2-layer Transformer audit runnable on Ubuntu CI without weights."""
    rng = np.random.default_rng(seed)
    # Construct 2-layer MLP + RMSNorm + LM-head weights (all dims divisible by 128)
    w_emb = rng.standard_normal((vocab, d_model)) * 0.6
    w_ln1 = 1.0 + rng.standard_normal(d_model) * 0.05
    w_g1 = rng.standard_normal((256, d_model)) / math.sqrt(d_model)
    w_u1 = rng.standard_normal((256, d_model)) / math.sqrt(d_model)
    w_d1 = rng.standard_normal((d_model, 256)) / math.sqrt(256)
    w_ln2 = 1.0 + rng.standard_normal(d_model) * 0.05
    w_head = rng.standard_normal((vocab, d_model)) * (4.0 / math.sqrt(d_model))

    # Deterministic prompts: token ID sequences embedded & averaged
    prompt_toks = rng.integers(0, vocab, size=(n_prompts, 8))
    x0 = np.mean(w_emb[prompt_toks], axis=1)  # (n_prompts, d_model)
    choice_ids = [0, 1, 2, 3]
    truth = np.argmax(rmsnorm_fp64(x0, w_ln2) @ w_head.T[:, choice_ids], axis=-1)

    attr = run_layer_block_q32_vs_nonlinear_attribution(
        x0,
        w_post_ln=w_ln1,
        w_gate=w_g1,
        w_up=w_u1,
        w_down=w_d1,
        w_final_ln=w_ln2,
        w_lm_head=w_head,
        choice_token_ids=choice_ids,
        truth_indices=truth,
    )
    z_ref = attr.pop("logits_fp64")
    z_q32_fp64 = attr.pop("logits_q32_fp64")

    # Sweep small-KL perturbations spanning >2 orders of magnitude in KL to verify Theorem 2 O(KL^{1/2})
    arms: dict[str, Any] = {}
    fit_pts_vocab: list[tuple[str, float, float]] = []
    for name, sigma in [
        ("noise_2e-2", 0.02),
        ("noise_4e-2", 0.04),
        ("noise_8e-2", 0.08),
        ("noise_1.6e-1", 0.16),
        ("noise_3.2e-1", 0.32),
    ]:
        z_arm = z_ref + rng.standard_normal(z_ref.shape) * sigma
        m = compute_mc_and_vocab_metrics(z_ref, z_arm, choice_ids, truth)
        arms[name] = m
        fit_pts_vocab.append((name, m["full_vocab"]["mean_kl"], m["full_vocab"]["f_vocab"]))

    # Also evaluate S=1 vs S=2 Radix-16 LM head
    h_fin = rmsnorm_fp64(
        x0 + (_silu_fp64(rmsnorm_fp64(x0, w_ln1) @ w_g1.T) * (rmsnorm_fp64(x0, w_ln1) @ w_u1.T)) @ w_d1.T,
        w_ln2,
    )
    qw_s2 = quantize_radix16(w_head, slices=2, rotate=True)
    qw_s1 = qw_s2.drop_to_s1()
    qx_s2 = quantize_radix16(h_fin, slices=2, rotate=True)
    z_s2, _ = q32_linear(qx_s2, qw_s2)
    z_s1, _ = q32_linear(qx_s2, qw_s1)
    arms["radix16_s2_q32"] = compute_mc_and_vocab_metrics(z_ref, z_s2, choice_ids, truth)
    arms["radix16_s1_q32"] = compute_mc_and_vocab_metrics(z_ref, z_s1, choice_ids, truth)
    fit_pts_vocab.append(
        ("radix16_s2_q32", arms["radix16_s2_q32"]["full_vocab"]["mean_kl"], arms["radix16_s2_q32"]["full_vocab"]["f_vocab"])
    )
    fit_pts_vocab.append(
        ("radix16_s1_q32", arms["radix16_s1_q32"]["full_vocab"]["mean_kl"], arms["radix16_s1_q32"]["full_vocab"]["f_vocab"])
    )

    flip_law = fit_theorem2_flip_law(fit_pts_vocab)

    # Tiny autoregressive chain audit
    ref_ids_list: list[list[int]] = []
    ref_m_list: list[list[float]] = []
    noisy_ids_list: list[list[int]] = []
    for i in range(n_traj):
        state_r = x0[i].copy()
        state_n = x0[i].copy()
        seq_r, m_r, seq_n = [], [], []
        for t in range(traj_len):
            zr = rmsnorm_fp64(state_r, w_ln2) @ w_head.T
            b = theorem1_flip_kl_bound(zr)
            tr = int(b["top1_id"])
            seq_r.append(tr)
            m_r.append(float(b["delta_nats"]))
            state_r = 0.85 * state_r + 0.15 * w_emb[tr]

            zn = rmsnorm_fp64(state_n, w_ln2) @ w_head.T + rng.standard_normal(vocab) * 0.03
            tn = int(np.argmax(zn))
            seq_n.append(tn)
            state_n = 0.85 * state_n + 0.15 * w_emb[tn]
        ref_ids_list.append(seq_r)
        ref_m_list.append(m_r)
        noisy_ids_list.append(seq_n)

    traj_summary = summarize_trajectory_divergence(ref_ids_list, ref_m_list, noisy_ids_list)

    # Margin gate evaluation on S=1 fast path escalated to Q32-S2 + FP64 norm
    gate_eval = evaluate_single_step_margin_gate(
        z_ref, z_s1, z_q32_fp64, tau_grid=DEFAULT_TAU_GRID, fast_step_ms=1.0, escalate_step_ms=2.0
    )

    return {
        "mode": "synthetic_tiny_transformer",
        "d_model": d_model,
        "vocab": vocab,
        "q32_invariance": verify_q32_invariance(k=256, out_features=64, seed=seed),
        "fp4_pigeonhole": fp4_e2m1_pigeonhole_audit(seed=seed),
        "single_step_arms": arms,
        "theorem2_flip_law_vocab": flip_law,
        "autoregressive_chain_audit": traj_summary,
        "q32_vs_nonlinear_attribution": attr,
        "margin_gate_s1_to_q32": gate_eval,
    }


# ---------------------------------------------------------------------------
# Full Real Qwen/Qwen2.5-1.5B Live Audit & Margin Gate Benchmark
# ---------------------------------------------------------------------------


def _build_cross_vendor_snapshot(
    *,
    model_id: str,
    mc_prompts: list[MultipleChoicePrompt],
    choice_token_ids: list[int],
    arm_logits: dict[str, np.ndarray],
    gen_prompts: list[dict[str, Any]],
    gen_arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build compact cross-vendor snapshot JSON compatible 1-to-1 with diff_gate.py & rl_audit.py."""
    choice_letters = ("A", "B", "C", "D")
    single_step_arms: dict[str, Any] = {}
    for arm_name, logits_mat in arm_logits.items():
        z = np.asarray(logits_mat, dtype=np.float64)
        records = []
        for idx, p in enumerate(mc_prompts):
            row = z[idx]
            t2 = np.argpartition(row, -2)[-2:]
            if row[t2[1]] > row[t2[0]]:
                a, b = int(t2[1]), int(t2[0])
            else:
                a, b = int(t2[0]), int(t2[1])
            margin = float(row[a] - row[b])
            max_z = float(row[a])
            lse = max_z + math.log(float(np.sum(np.exp(row - max_z))))
            top_lp = float(row[a] - lse)

            mc_z = [float(row[cid]) for cid in choice_token_ids]
            pred_letter = choice_letters[int(np.argmax(mc_z))]
            records.append(
                {
                    "prompt_id": p.prompt_id,
                    "top_token_id": a,
                    "top2_token_id": b,
                    "top2_margin": round(margin, 6),
                    "top_logprob": round(top_lp, 6),
                    "predicted_choice": pred_letter,
                    "answer_letter": p.answer_letter,
                    "correct": bool(pred_letter == p.answer_letter),
                    "choice_logits": {
                        ltr: round(val, 6) for ltr, val in zip(choice_letters, mc_z)
                    },
                }
            )
        single_step_arms[arm_name] = {"records": records}

    greedy_arms: dict[str, Any] = {}
    for arm_name, gdata in gen_arms.items():
        if not gdata or "generated_ids" not in gdata:
            continue
        seqs = []
        ids_list = gdata["generated_ids"]
        m_list = gdata.get("margins_nats", [])
        lp_list = gdata.get("token_logprobs", [])
        for idx, gp in enumerate(gen_prompts):
            seqs.append(
                {
                    "prompt_id": gp["prompt_id"],
                    "token_ids": [int(t) for t in ids_list[idx]],
                    "token_logprobs": (
                        [round(float(v), 6) for v in lp_list[idx]] if idx < len(lp_list) else []
                    ),
                    "top2_margins": (
                        [round(float(v), 6) for v in m_list[idx]] if idx < len(m_list) else []
                    ),
                }
            )
        greedy_arms[arm_name] = {"sequences": seqs}

    return {
        "schema": "arithseal.snapshot.v1",
        "model_id": model_id,
        "hardware": {
            "device": "Apple M1 Pro",
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "choice_token_ids": {
            ltr: int(cid) for ltr, cid in zip(choice_letters, choice_token_ids)
        },
        "single_step": single_step_arms,
        "greedy_chains": greedy_arms,
    }


def run_torch_phase_to_cache(
    cache_dir: str | Path,
    *,
    model_id: str = "Qwen/Qwen2.5-1.5B",
    n_mc: int = 256,
    n_gen: int = 64,
    gen_tokens: int = 64,
    mps_batch_size: int = 16,
    cpu_batch_size: int = 32,
    verbose: bool = True,
) -> Path:
    """Run all PyTorch CPU/MPS Qwen2.5-1.5B passes in an isolated process and save cache.

    Running PyTorch MPS and Apple MLX in separate OS processes avoids Metal heap
    retention contention on 16 GB unified memory Apple Silicon hosts.
    """
    from tokenizers import Tokenizer  # type: ignore

    t_start = time.perf_counter()
    snap = find_local_qwen_snapshot(model_id)
    if snap is None:
        raise FileNotFoundError(f"Local snapshot for {model_id!r} not found.")

    def _log(msg: str) -> None:
        if verbose:
            print(f"[arithseal-torch {time.perf_counter() - t_start:6.1f}s] {msg}", flush=True)

    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    pad_id = 151643
    mc_prompts = build_mc_prompts(n_mc)
    mc_token_lists = [tok.encode(p.prompt).ids for p in mc_prompts]
    gen_prompts = build_autoregressive_prompts(n_gen)
    gen_token_lists = [tok.encode(p["prompt"]).ids for p in gen_prompts]

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}

    _log(f"Running Torch CPU FP32 reference on {n_mc} MC prompts (B={cpu_batch_size})...")
    t0 = time.perf_counter()
    r_cpu = TorchQwen2Runner(snap, device="cpu", dtype="fp32", cpu_threads=4)
    out_cpu = r_cpu.forward_batch_last_token(
        mc_token_lists, pad_id=pad_id, batch_size=cpu_batch_size, return_pre_norm_hidden=True
    )
    arrays["cpu_fp32"] = out_cpu["logits"]
    arrays["h_pre_norm_cpu"] = out_cpu["pre_norm_hidden"]
    timings["cpu_fp32_mc256_s"] = round(time.perf_counter() - t0, 3)
    r_cpu.close()
    del r_cpu, out_cpu
    gc.collect()
    _log(f"  cpu_fp32 done in {timings['cpu_fp32_mc256_s']}s")

    canary_mps: dict[str, Any] = {}
    gen_mps_fp16: dict[str, Any] = {}
    for dt_name in ("fp32", "fp16", "bf16"):
        _log(f"Running Torch MPS {dt_name.upper()} on {n_mc} MC prompts (B={mps_batch_size})...")
        t0 = time.perf_counter()
        r_mps = TorchQwen2Runner(snap, device="mps", dtype=dt_name)
        out_mps = r_mps.forward_batch_last_token(
            mc_token_lists, pad_id=pad_id, batch_size=mps_batch_size
        )
        key = "mps_fp16_b16" if dt_name == "fp16" else f"mps_{dt_name}"
        arrays[key] = out_mps["logits"]
        timings[f"{key}_mc256_s"] = round(time.perf_counter() - t0, 3)

        if dt_name == "fp16":
            _log(f"  Running Torch MPS FP16 B=1 pass on {n_mc} MC prompts...")
            t_b1 = time.perf_counter()
            out_b1 = r_mps.forward_batch_last_token(mc_token_lists, pad_id=pad_id, batch_size=1)
            arrays["mps_fp16_b1"] = out_b1["logits"]
            timings["mps_fp16_b1_mc256_s"] = round(time.perf_counter() - t_b1, 3)

            canary_mps = run_dual_call_canary(
                lambda _r=r_mps: _r.forward_batch_last_token(
                    mc_token_lists[:1], pad_id=pad_id, batch_size=1
                )["logits"][0],
                num_pairs=3,
            )

            _log(f"  Running Torch MPS FP16 {n_gen}x{gen_tokens} greedy chains...")
            t_g = time.perf_counter()
            gen_mps_fp16 = r_mps.greedy_generate_batch(
                gen_token_lists, max_new_tokens=gen_tokens, pad_id=pad_id, batch_size=min(32, n_gen)
            )
            timings["mps_fp16_gen_s"] = round(time.perf_counter() - t_g, 3)

        r_mps.close()
        del r_mps, out_mps
        gc.collect()
        _log(f"  torch mps {dt_name} done in {timings[f'{key}_mc256_s']}s")

    np.savez(out_dir / "torch_arrays.npz", **arrays)
    (out_dir / "torch_meta.json").write_text(
        json.dumps(
            {
                "timings": timings,
                "canary_mps": canary_mps,
                "gen_mps_fp16": gen_mps_fp16,
            }
        ),
        encoding="utf-8",
    )
    _log(f"Saved PyTorch phase cache to {out_dir}")
    return out_dir


def run_qwen25_full_audit_and_gate(
    *,
    model_id: str = "Qwen/Qwen2.5-1.5B",
    n_mc: int = 256,
    n_gen: int = 64,
    gen_tokens: int = 64,
    batch_size: int = 16,
    gen_batch_size: int = 32,
    cpu_batch_size: int = 32,
    seed: int = 2026,
    verbose: bool = True,
    snapshot_output: str | Path | None = None,
    torch_cache_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full live Qwen2.5-1.5B audit (Part A-C) and margin-gate evaluation (Part D).

    Executes PyTorch CPU/MPS in an isolated subprocess before starting Apple MLX so
    PyTorch's Metal heap is 100% released back to macOS prior to MLX execution.
    """
    from tokenizers import Tokenizer  # type: ignore

    t_start = time.perf_counter()
    snap = find_local_qwen_snapshot(model_id)
    if snap is None:
        raise FileNotFoundError(
            f"Local HuggingFace snapshot for {model_id!r} not found. "
            "ArithSeal never downloads weights during offline audit."
        )

    def _log(msg: str) -> None:
        if verbose:
            elapsed = time.perf_counter() - t_start
            print(f"[arithseal {elapsed:6.1f}s] {msg}", flush=True)

    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    pad_id = 151643

    mc_prompts: list[MultipleChoicePrompt] = build_mc_prompts(n_mc)
    mc_token_lists = [tok.encode(p.prompt).ids for p in mc_prompts]

    choice_letters = ("A", "B", "C", "D")
    choice_token_ids = [tok.encode(f" {ltr}").ids[-1] for ltr in choice_letters]
    letter_to_idx = {ltr: idx for idx, ltr in enumerate(choice_letters)}
    truth_indices = np.array([letter_to_idx[p.answer_letter] for p in mc_prompts], dtype=np.int64)

    gen_prompts = build_autoregressive_prompts(n_gen)
    gen_token_lists = [tok.encode(p["prompt"]).ids for p in gen_prompts]

    _log(f"Loaded tokenizer & prompts (n_mc={len(mc_prompts)}, n_gen={len(gen_prompts)}, choice_ids={choice_token_ids})")

    # =====================================================================
    # PART A (Phase 1): Isolated PyTorch CPU FP32 + MPS FP32/FP16/BF16
    # =====================================================================
    tmp_ctx = None
    if torch_cache_dir is not None:
        cache_path = Path(torch_cache_dir)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="arithseal_torch_")
        cache_path = Path(tmp_ctx.name)

    if not ((cache_path / "torch_arrays.npz").exists() and (cache_path / "torch_meta.json").exists()):
        _log("Launching isolated PyTorch CPU/MPS phase subprocess (releases Metal heap on exit)...")
        cmd = [
            sys.executable,
            "-c",
            (
                "from arithseal.audit import run_torch_phase_to_cache; "
                f"run_torch_phase_to_cache({str(cache_path)!r}, model_id={model_id!r}, "
                f"n_mc={n_mc}, n_gen={n_gen}, gen_tokens={gen_tokens}, "
                f"mps_batch_size={batch_size}, cpu_batch_size={cpu_batch_size}, verbose={verbose!r})"
            ),
        ]
        subprocess.run(cmd, check=True)
    else:
        _log(f"Reusing cached PyTorch phase outputs from {cache_path}")

    npz = np.load(cache_path / "torch_arrays.npz")
    torch_meta = json.loads((cache_path / "torch_meta.json").read_text(encoding="utf-8"))
    arm_logits: dict[str, np.ndarray] = {
        "cpu_fp32": npz["cpu_fp32"].copy(),
        "mps_fp32": npz["mps_fp32"].copy(),
        "mps_fp16_b16": npz["mps_fp16_b16"].copy(),
        "mps_fp16_b1": npz["mps_fp16_b1"].copy(),
        "mps_bf16": npz["mps_bf16"].copy(),
    }
    h_pre_norm_cpu = npz["h_pre_norm_cpu"].copy()
    npz.close()
    backend_timings: dict[str, float] = dict(torch_meta["timings"])
    canary_mps: dict[str, Any] = torch_meta["canary_mps"]
    gen_mps_fp16: dict[str, Any] = torch_meta["gen_mps_fp16"]
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    _log("PyTorch phase loaded; starting clean Apple MLX Metal phase...")

    # 3. Apple MLX FP32 (MC 256 + extract real layer-27 post-attn hidden states + 64x64 reference chains)
    _log("Running Apple MLX FP32 (MC 256 + layer-27 hiddens + 64x64 reference chains)...")
    t0 = time.perf_counter()
    r_mlx32 = MLXQwen2Runner(snap, dtype="fp32")
    out_mlx32 = r_mlx32.forward_batch_last_token(
        mc_token_lists,
        pad_id=pad_id,
        batch_size=batch_size,
        return_pre_norm_hidden=True,
        return_last_layer_post_attn=True,
    )
    arm_logits["mlx_fp32"] = out_mlx32["logits"]
    h_post_attn_l27 = out_mlx32["last_layer_post_attn"]
    backend_timings["mlx_fp32_mc256_s"] = round(time.perf_counter() - t0, 3)

    # Extract exact layer 27 MLP + final RMSNorm + tied LM-head weights for Part C (K3) & Q32 exact escalation
    import mlx.core as mx  # type: ignore

    w_l27_post_ln = np.asarray(
        r_mlx32.weights["model.layers.27.post_attention_layernorm.weight"].astype(mx.float32),
        dtype=np.float64,
    )
    w_l27_gate = np.asarray(
        r_mlx32.weights["model.layers.27.mlp.gate_proj.weight"].astype(mx.float32), dtype=np.float64
    )
    w_l27_up = np.asarray(
        r_mlx32.weights["model.layers.27.mlp.up_proj.weight"].astype(mx.float32), dtype=np.float64
    )
    w_l27_down = np.asarray(
        r_mlx32.weights["model.layers.27.mlp.down_proj.weight"].astype(mx.float32), dtype=np.float64
    )
    w_final_ln = np.asarray(
        r_mlx32.weights["model.norm.weight"].astype(mx.float32), dtype=np.float64
    )
    w_lm_head = np.asarray(
        r_mlx32.weights["model.embed_tokens.weight"].astype(mx.float32), dtype=np.float64
    )
    rms_eps = r_mlx32.rms_norm_eps

    _log(f"  Running Apple MLX FP32 {n_gen}x{gen_tokens} reference greedy chains...")
    t_g = time.perf_counter()
    gen_mlx_fp32 = r_mlx32.greedy_generate_batch(
        gen_token_lists, max_new_tokens=gen_tokens, pad_id=pad_id, batch_size=gen_batch_size
    )
    backend_timings["mlx_fp32_gen_s"] = round(time.perf_counter() - t_g, 3)
    r_mlx32.close()
    del r_mlx32, out_mlx32
    gc.collect()
    _log(f"  mlx_fp32 done (mc={backend_timings['mlx_fp32_mc256_s']}s, gen={backend_timings['mlx_fp32_gen_s']}s)")

    # 4. Apple MLX FP16 & MLX BF16 (MC 256 + 64x64 greedy chains + canary)
    gen_mlx_fp16: dict[str, Any] = {}
    gen_mlx_bf16: dict[str, Any] = {}
    canary_mlx: dict[str, Any] = {}
    for dt_name in ("fp16", "bf16"):
        _log(f"Running Apple MLX {dt_name.upper()} (MC 256 + 64x64 greedy chains)...")
        t0 = time.perf_counter()
        r_m = MLXQwen2Runner(snap, dtype=dt_name)
        out_m = r_m.forward_batch_last_token(mc_token_lists, pad_id=pad_id, batch_size=batch_size)
        arm_logits[f"mlx_{dt_name}"] = out_m["logits"]
        backend_timings[f"mlx_{dt_name}_mc256_s"] = round(time.perf_counter() - t0, 3)

        if dt_name == "fp16":
            canary_mlx = run_dual_call_canary(
                lambda _r=r_m: _r.forward_batch_last_token(
                    mc_token_lists[:1], pad_id=pad_id, batch_size=1
                )["logits"][0],
                num_pairs=3,
            )

        t_g = time.perf_counter()
        g_out = r_m.greedy_generate_batch(
            gen_token_lists, max_new_tokens=gen_tokens, pad_id=pad_id, batch_size=gen_batch_size
        )
        backend_timings[f"mlx_{dt_name}_gen_s"] = round(time.perf_counter() - t_g, 3)
        if dt_name == "fp16":
            gen_mlx_fp16 = g_out
        else:
            gen_mlx_bf16 = g_out
        r_m.close()
        del r_m, out_m
        gc.collect()
        _log(f"  mlx_{dt_name} done (mc={backend_timings[f'mlx_{dt_name}_mc256_s']}s, gen={backend_timings[f'mlx_{dt_name}_gen_s']}s)")

    # 5. Full-28-Layer Radix-16 INT4 (H_128 + E8M0) Sweep on MLX FP16
    #    (8-bit/4-bit quantization noise is 10x-100x above FP16 floor, giving exact KL^{1/2} curve at 5x speed)
    radix_configs = [
        ("radix16_s2_all28", {i: "s2" for i in range(28)}, "s2"),
        (
            "radix16_mix_rho75",
            {i: ("s2" if i < 21 else "s1_drop") for i in range(28)},
            "s2",
        ),
        (
            "radix16_mix_rho50",
            {i: ("s2" if i < 14 else "s1_drop") for i in range(28)},
            "s2",
        ),
        (
            "radix16_mix_rho25",
            {i: ("s2" if i < 7 else "s1_drop") for i in range(28)},
            "s1_drop",
        ),
        ("radix16_s1_drop_all28", {i: "s1_drop" for i in range(28)}, "s1_drop"),
        ("radix16_s1_direct_all28", {i: "s1_direct" for i in range(28)}, "s1_direct"),
    ]
    gen_radix16_s1: dict[str, Any] = {}
    for arm_name, layer_modes, head_mode in radix_configs:
        _log(f"Running full 28-layer {arm_name} on {n_mc} MC prompts...")
        t0 = time.perf_counter()
        r_q = MLXQwen2Runner(snap, dtype="fp16")
        r_q.apply_radix16_weight_quantization(layer_modes, quantize_lm_head_mode=head_mode)
        out_q = r_q.forward_batch_last_token(mc_token_lists, pad_id=pad_id, batch_size=batch_size)
        arm_logits[arm_name] = out_q["logits"]
        backend_timings[f"{arm_name}_mc256_s"] = round(time.perf_counter() - t0, 3)

        if arm_name == "radix16_s1_drop_all28":
            _log(f"  Running {arm_name} {n_gen}x{gen_tokens} greedy chains...")
            t_g = time.perf_counter()
            gen_radix16_s1 = r_q.greedy_generate_batch(
                gen_token_lists, max_new_tokens=gen_tokens, pad_id=pad_id, batch_size=gen_batch_size
            )
            backend_timings["radix16_s1_gen_s"] = round(time.perf_counter() - t_g, 3)

        r_q.close()
        del r_q, out_q
        gc.collect()

    # 6. Exact Associative Q32 int64 LM-Head (S=2 and S=1) on extracted CPU FP32 pre-norm hiddens
    _log("Running exact associative Q32 int64 LM-head (S=2 & S=1) + batch/tile invariance...")
    t0 = time.perf_counter()
    h_norm_fp64 = rmsnorm_fp64(h_pre_norm_cpu, w_final_ln, eps=rms_eps)
    qw_head_s2 = quantize_radix16(w_lm_head, slices=2, rotate=True)
    qw_head_s1 = qw_head_s2.drop_to_s1()
    qx_head_s2 = quantize_radix16(h_norm_fp64, slices=2, rotate=True)
    logits_q32_s2, q32_head_meta = q32_linear(qx_head_s2, qw_head_s2)
    logits_q32_s1, _ = q32_linear(qx_head_s2, qw_head_s1)
    arm_logits["q32_lm_head_s2"] = logits_q32_s2.astype(np.float32)
    arm_logits["q32_lm_head_s1"] = logits_q32_s1.astype(np.float32)
    backend_timings["q32_lm_head_mc256_s"] = round(time.perf_counter() - t0, 3)

    # Measure single-token Q32 + FP64 norm escalation latency:
    # (a) Full 151,936-way vocab Q32 (unfused Python/NumPy reference), and
    # (b) Exact top-256 candidate-subset Q32 (bit-identical logits on top-256 candidates)
    t_esc_0 = time.perf_counter()
    for i in range(4):
        hn_1 = rmsnorm_fp64(h_pre_norm_cpu[i : i + 1], w_final_ln, eps=rms_eps)
        qx_1 = quantize_radix16(hn_1, slices=2, rotate=True)
        _ = q32_linear(qx_1, qw_head_s2)
    q32_full_vocab_single_token_ms = ((time.perf_counter() - t_esc_0) / 4.0) * 1000.0

    # Verify top-256 candidate Q32 matches full 151,936-way Q32 argmax across ALL 256 MC prompts
    top256_exact_matches = 0
    t_sub_0 = time.perf_counter()
    for i in range(len(mc_prompts)):
        cand = np.argpartition(arm_logits["mlx_fp16"][i], -256)[-256:]
        hn_1 = rmsnorm_fp64(h_pre_norm_cpu[i : i + 1], w_final_ln, eps=rms_eps)
        qx_1 = quantize_radix16(hn_1, slices=2, rotate=True)
        z_sub, _ = q32_linear_candidate_rows(qx_1, qw_head_s2, cand)
        pred_sub = int(cand[int(np.argmax(z_sub[0]))])
        if pred_sub == int(np.argmax(logits_q32_s2[i])):
            top256_exact_matches += 1
    q32_single_token_ms = ((time.perf_counter() - t_sub_0) / float(len(mc_prompts))) * 1000.0
    top256_q32_parity_rate = float(top256_exact_matches / len(mc_prompts))
    _log(
        f"  Q32 single-token latency: top-256={q32_single_token_ms:.2f}ms "
        f"(parity={top256_exact_matches}/{len(mc_prompts)}), full-151936={q32_full_vocab_single_token_ms:.1f}ms"
    )

    # Compute exact single-step metrics against CPU FP32 reference for EVERY arm
    ref_logits = arm_logits["cpu_fp32"]
    single_step_metrics: dict[str, Any] = {}
    fit_pts_mc: list[tuple[str, float, float]] = []
    fit_pts_vocab: list[tuple[str, float, float]] = []

    for arm_name, z_arm in arm_logits.items():
        if arm_name == "cpu_fp32":
            continue
        m = compute_mc_and_vocab_metrics(ref_logits, z_arm, choice_token_ids, truth_indices)
        single_step_metrics[arm_name] = m
        fit_pts_mc.append((arm_name, m["mc_4way"]["mean_kl"], m["mc_4way"]["f_corr"]))
        fit_pts_vocab.append((arm_name, m["full_vocab"]["mean_kl"], m["full_vocab"]["f_vocab"]))

    # Direct B=1 vs B=16 MPS FP16 comparison
    mps_b1_vs_b16 = compute_mc_and_vocab_metrics(
        arm_logits["mps_fp16_b1"], arm_logits["mps_fp16_b16"], choice_token_ids, truth_indices
    )

    theorem2_fit_mc = fit_theorem2_flip_law(fit_pts_mc)
    theorem2_fit_vocab = fit_theorem2_flip_law(fit_pts_vocab)

    # =====================================================================
    # PART B: Calibrated B200-Bias & 0.0004-nat NPU-Noise 64x64 Chains
    #         AND Live Margin-Gated Autoregressive Decoding (Part D)
    # =====================================================================
    _log("Running calibrated B200-bias & 0.0004-nat NPU-noise 64x64 chains + live margin gating...")
    b200_cal = calibrate_b200_k1536_bias(k=1536, seed=seed)
    b200_sigma = b200_cal["calibrated_28layer_logit_perturbation_sigma"]
    # For Gaussian noise N(0, sigma^2), median(|N(0, sigma^2)|) = 0.67448975 * sigma.
    # Setting median(|noise|) = 0.0004 nats -> sigma = 0.0004 / 0.67448975 = 0.00059304 nats.
    npu_sigma = 0.0004 / 0.67448975

    # Also remove unused fast runner timing stub
    _log(f"Calibrated B200 k=1536 rel bias={b200_cal['non_negative_signed_rel_bias']:.6e}, 28-layer sigma={b200_sigma:.5f}")

    r_sim = MLXQwen2Runner(snap, dtype="fp16")

    # 1. Calibrated B200 truncation bias chain (64 x 64) on fast FP16 decode
    def _make_b200_hook(run_seed: int):
        def _hook(logits_np: np.ndarray, pre_norm_np: np.ndarray, step: int, p_idxs: list[int]) -> np.ndarray:
            out = logits_np.copy()
            for i, gidx in enumerate(p_idxs):
                rng_s = np.random.default_rng(run_seed + gidx * 1009 + step)
                out[i] += b200_cal["non_negative_signed_rel_bias"] * np.abs(out[i]) + rng_s.normal(
                    0.0, b200_sigma, size=out.shape[1]
                )
            return out

        return _hook

    # 2. NDGuard 0.0004-nat edge NPU handoff noise chain (64 x 64)
    def _make_npu_hook(run_seed: int):
        def _hook(logits_np: np.ndarray, pre_norm_np: np.ndarray, step: int, p_idxs: list[int]) -> np.ndarray:
            out = logits_np.copy()
            for i, gidx in enumerate(p_idxs):
                rng_s = np.random.default_rng(run_seed + gidx * 2027 + step)
                out[i] += rng_s.normal(0.0, npu_sigma, size=out.shape[1])
            return out

        return _hook

    t0 = time.perf_counter()
    gen_b200 = r_sim.greedy_generate_batch(
        gen_token_lists,
        max_new_tokens=gen_tokens,
        pad_id=pad_id,
        batch_size=gen_batch_size,
        step_hook=_make_b200_hook(seed + 10000),
    )
    backend_timings["b200_sim_gen_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    gen_npu = r_sim.greedy_generate_batch(
        gen_token_lists,
        max_new_tokens=gen_tokens,
        pad_id=pad_id,
        batch_size=gen_batch_size,
        step_hook=_make_npu_hook(seed + 20000),
    )
    backend_timings["npu_0_0004_gen_s"] = round(time.perf_counter() - t0, 3)

    # 3. LIVE Multi-Step Margin-Gated Autoregressive Escalation Sweep on fast FP16 + B200 bias
    #    Measures BOTH live trajectory-divergence elimination (K2) AND live end-to-end wall-clock
    #    overhead ratio vs unguarded MLX FP16 decode (K4) in a single pass per tau!
    _log("Running LIVE multi-step margin-gated escalation sweep on MLX FP16 (tau in {0.05, 0.10, 0.25, 0.50})...")
    unguarded_64x64_s = float(backend_timings["mlx_fp16_gen_s"])
    raw_div_b200_vs_fp16 = summarize_trajectory_divergence(
        gen_mlx_fp16["generated_ids"], gen_mlx_fp16["margins_nats"], gen_b200["generated_ids"]
    )["diverged_prompts"]
    raw_div_b200_vs_fp32 = summarize_trajectory_divergence(
        gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_b200["generated_ids"]
    )["diverged_prompts"]

    traj_gate_b200: dict[str, Any] = {}
    live_fp16_gate_overhead: dict[str, Any] = {}
    for tau in DEFAULT_TAU_GRID:
        esc_counter = {"escalated": 0, "total": 0}
        b200_base_hook = _make_b200_hook(seed + 10000)

        def _gated_hook(
            logits_np: np.ndarray,
            pre_norm_np: np.ndarray,
            step: int,
            p_idxs: list[int],
            _tau: float = tau,
            _cnt: dict[str, int] = esc_counter,
            _bh: Any = b200_base_hook,
        ) -> np.ndarray:
            pert = _bh(logits_np, pre_norm_np, step, p_idxs)
            out = pert.copy()
            esc_rows = []
            for i in range(pert.shape[0]):
                _cnt["total"] += 1
                row = pert[i]
                t2 = np.argpartition(row, -2)[-2:]
                margin = abs(float(row[t2[1]] - row[t2[0]]))
                if margin < _tau:
                    esc_rows.append(i)
            if esc_rows:
                _cnt["escalated"] += len(esc_rows)
                # Gather union of top-256 candidate tokens across escalated rows in batch,
                # evaluate bit-exact associative Q32 + FP64 RMSNorm on candidates (< 2 ms).
                cand_sets = [np.argpartition(pert[r_i], -256)[-256:] for r_i in esc_rows]
                cand_union = np.unique(np.concatenate(cand_sets))
                h_sub = rmsnorm_fp64(pre_norm_np[esc_rows], w_final_ln, eps=rms_eps)
                qx_sub = quantize_radix16(h_sub, slices=2, rotate=True)
                z_exact_sub, _ = q32_linear_candidate_rows(qx_sub, qw_head_s2, cand_union)
                for idx_local, row_idx in enumerate(esc_rows):
                    out[row_idx, cand_union] = z_exact_sub[idx_local]
            return out

        t_g0 = time.perf_counter()
        g_res = r_sim.greedy_generate_batch(
            gen_token_lists,
            max_new_tokens=gen_tokens,
            pad_id=pad_id,
            batch_size=gen_batch_size,
            step_hook=_gated_hook,
        )
        t_gated_s = time.perf_counter() - t_g0
        div_vs_fp16 = summarize_trajectory_divergence(
            gen_mlx_fp16["generated_ids"], gen_mlx_fp16["margins_nats"], g_res["generated_ids"]
        )
        div_vs_fp32 = summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], g_res["generated_ids"]
        )
        elim_vs_fp16 = (
            float(1.0 - div_vs_fp16["diverged_prompts"] / raw_div_b200_vs_fp16)
            if raw_div_b200_vs_fp16 > 0
            else 1.0
        )
        elim_vs_fp32 = (
            float(1.0 - div_vs_fp32["diverged_prompts"] / raw_div_b200_vs_fp32)
            if raw_div_b200_vs_fp32 > 0
            else 1.0
        )
        esc_rate = float(esc_counter["escalated"] / esc_counter["total"])
        overhead_vs_fp16 = float(t_gated_s / unguarded_64x64_s)
        overhead_vs_b200 = float(t_gated_s / backend_timings["b200_sim_gen_s"])

        traj_gate_b200[f"tau={tau:.2f}"] = {
            "tau_nats": float(tau),
            "escalated_tokens": esc_counter["escalated"],
            "total_tokens": esc_counter["total"],
            "escalation_rate": esc_rate,
            "raw_diverged_prompts_vs_fp16_truth": raw_div_b200_vs_fp16,
            "residual_diverged_prompts_vs_fp16_truth": div_vs_fp16["diverged_prompts"],
            "trajectory_divergence_elimination_rate": elim_vs_fp16,
            "raw_diverged_prompts_vs_fp32_truth": raw_div_b200_vs_fp32,
            "residual_diverged_prompts_vs_fp32_truth": div_vs_fp32["diverged_prompts"],
            "trajectory_divergence_elimination_rate_vs_fp32": elim_vs_fp32,
            "wall_clock_s": round(t_gated_s, 3),
            "overhead_vs_unguarded_b200_runner": round(overhead_vs_b200, 4),
            "overhead_vs_mlx_fp16_baseline": round(overhead_vs_fp16, 4),
        }
        live_fp16_gate_overhead[f"tau={tau:.2f}"] = {
            "tau_nats": float(tau),
            "unguarded_64x64_s": round(unguarded_64x64_s, 3),
            "gated_64x64_s": round(t_gated_s, 3),
            "wall_clock_overhead_ratio": round(overhead_vs_fp16, 4),
            "escalation_rate": esc_rate,
        }
        _log(
            f"  tau={tau:.2f}: esc={esc_rate:.3f}, elim_vs_fp16={elim_vs_fp16:.3f}, "
            f"elim_vs_fp32={elim_vs_fp32:.3f}, overhead={overhead_vs_fp16:.3f}x ({t_gated_s:.1f}s)"
        )
    r_sim.close()

    # Summarize all 64x64 autoregressive trajectory divergence regimes
    traj_audits = {
        "mlx_fp16_vs_mlx_fp32": summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_mlx_fp16["generated_ids"]
        ),
        "mlx_bf16_vs_mlx_fp32": summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_mlx_bf16["generated_ids"]
        ),
        "mps_fp16_vs_mlx_fp32": summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_mps_fp16["generated_ids"]
        ),
        "radix16_s1_vs_mlx_fp32": summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_radix16_s1["generated_ids"]
        ),
        "b200_truncation_bias_vs_mlx_fp32": summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_b200["generated_ids"]
        ),
        "b200_truncation_bias_vs_mlx_fp16": summarize_trajectory_divergence(
            gen_mlx_fp16["generated_ids"], gen_mlx_fp16["margins_nats"], gen_b200["generated_ids"]
        ),
        "npu_handoff_0_0004_vs_mlx_fp32": summarize_trajectory_divergence(
            gen_mlx_fp32["generated_ids"], gen_mlx_fp32["margins_nats"], gen_npu["generated_ids"]
        ),
        "npu_handoff_0_0004_vs_mlx_fp16": summarize_trajectory_divergence(
            gen_mlx_fp16["generated_ids"], gen_mlx_fp16["margins_nats"], gen_npu["generated_ids"]
        ),
    }

    # =====================================================================
    # PART C: Linear Q32 vs Non-Linear RMSNorm/SiLU/Softmax Drift (Kill K3)
    # =====================================================================
    _log("Running real Qwen2.5-1.5B Layer-27 MLP + Final RMSNorm + LM-Head Q32 vs Non-Linear audit (K3)...")
    t0 = time.perf_counter()
    k3_attr = run_layer_block_q32_vs_nonlinear_attribution(
        h_post_attn_l27,
        w_post_ln=w_l27_post_ln,
        w_gate=w_l27_gate,
        w_up=w_l27_up,
        w_down=w_l27_down,
        w_final_ln=w_final_ln,
        w_lm_head=w_lm_head,
        rms_norm_eps=rms_eps,
        choice_token_ids=choice_token_ids,
        truth_indices=truth_indices,
        qw_head_precomputed=qw_head_s2,
    )
    k3_attr.pop("logits_fp64", None)
    k3_attr.pop("logits_q32_fp64", None)
    backend_timings["k3_layer27_attribution_s"] = round(time.perf_counter() - t0, 3)

    # =====================================================================
    # PART D: Single-Step Margin Gate Sweeps & Kill Criteria K1-K4 Verdict
    # =====================================================================
    _log("Evaluating single-step margin gate sweeps & Kill Criteria K1-K4...")
    fast_token_ms = (unguarded_64x64_s / (float(n_gen) * float(gen_tokens))) * 1000.0

    # Construct single-step B200-perturbed and 0.0004-nat NPU-perturbed logits on the 256 MC prompts
    rng_mc = np.random.default_rng(seed + 555)
    logits_mc_b200 = (
        ref_logits.astype(np.float64)
        + b200_cal["non_negative_signed_rel_bias"] * np.abs(ref_logits.astype(np.float64))
        + rng_mc.normal(0.0, b200_sigma, size=ref_logits.shape)
    )
    logits_mc_npu = ref_logits.astype(np.float64) + rng_mc.normal(
        0.0, npu_sigma, size=ref_logits.shape
    )

    gate_single_step_regimes = {
        "mps_bf16_to_q32_fp64": evaluate_single_step_margin_gate(
            ref_logits,
            arm_logits["mps_bf16"],
            logits_q32_s2,
            tau_grid=DEFAULT_TAU_GRID,
            fast_step_ms=fast_token_ms,
            escalate_step_ms=q32_single_token_ms,
        ),
        "mlx_bf16_to_q32_fp64": evaluate_single_step_margin_gate(
            ref_logits,
            arm_logits["mlx_bf16"],
            logits_q32_s2,
            tau_grid=DEFAULT_TAU_GRID,
            fast_step_ms=fast_token_ms,
            escalate_step_ms=q32_single_token_ms,
        ),
        "q32_s1_to_q32_s2_fp64": evaluate_single_step_margin_gate(
            ref_logits,
            arm_logits["q32_lm_head_s1"],
            logits_q32_s2,
            tau_grid=DEFAULT_TAU_GRID,
            fast_step_ms=fast_token_ms,
            escalate_step_ms=q32_single_token_ms,
        ),
        "b200_bias_to_q32_fp64": evaluate_single_step_margin_gate(
            ref_logits,
            logits_mc_b200,
            logits_q32_s2,
            tau_grid=DEFAULT_TAU_GRID,
            fast_step_ms=fast_token_ms,
            escalate_step_ms=q32_single_token_ms,
        ),
        "npu_0_0004_to_q32_fp64": evaluate_single_step_margin_gate(
            ref_logits,
            logits_mc_npu,
            logits_q32_s2,
            tau_grid=DEFAULT_TAU_GRID,
            fast_step_ms=fast_token_ms,
            escalate_step_ms=q32_single_token_ms,
        ),
        "radix16_s1_all28_to_q32_fp64": evaluate_single_step_margin_gate(
            ref_logits,
            arm_logits["radix16_s1_drop_all28"],
            logits_q32_s2,
            tau_grid=DEFAULT_TAU_GRID,
            fast_step_ms=fast_token_ms,
            escalate_step_ms=q32_single_token_ms,
        ),
    }

    # Also verify canary contrast: a deterministically biased B200 path passes dual-call canary 100%!
    canary_b200_blindspot = run_dual_call_canary(lambda: logits_mc_b200[0], num_pairs=3)

    # Extract exact metrics for Kill Criteria K1-K4 (zero goalpost moving!)
    # K1: native M1 Pro cross-backend drift (max of MPS FP16/BF16 vs CPU FP32 classification flips
    #     and native Metal FP16/BF16 vs MLX FP32 64-token trajectory divergence)
    native_cls_flip = max(
        single_step_metrics["mps_fp16_b16"]["mc_4way"]["f_corr"],
        single_step_metrics["mps_bf16"]["mc_4way"]["f_corr"],
        single_step_metrics["mlx_fp16"]["mc_4way"]["f_corr"],
        single_step_metrics["mlx_bf16"]["mc_4way"]["f_corr"],
        mps_b1_vs_b16["mc_4way"]["f_corr"],
    )
    native_traj_div = max(
        traj_audits["mlx_fp16_vs_mlx_fp32"]["trajectory_divergence_rate"],
        traj_audits["mlx_bf16_vs_mlx_fp32"]["trajectory_divergence_rate"],
        traj_audits["mps_fp16_vs_mlx_fp32"]["trajectory_divergence_rate"],
    )

    # K2: Evaluate against the primary margin-gated target (B200 bias single-step & 64-token trajectory,
    #     plus report per-regime verdicts for MPS BF16, MLX BF16, S1->S2, NPU noise)
    primary_single_sweep = gate_single_step_regimes["b200_bias_to_q32_fp64"]["tau_sweep"]
    # K3: BF16 regime on real Layer-27 MLP + Final RMSNorm + LM-Head
    k3_bf16 = k3_attr["regimes"]["bf16"]
    k3_q32_fp64_flips = k3_attr["regimes"]["q32_linear_plus_fp64_nonlinear"]["vocab_flips"]

    # K4: Find lowest live wall-clock overhead ratio among taus achieving >= 90% single-step flip elimination
    #     (using LIVE measured MLX FP16 + Q32-FP64 overhead on M1 Pro!)
    best_overhead = float("inf")
    best_elim = 0.0
    for key, row in primary_single_sweep.items():
        live_ov = live_fp16_gate_overhead[key]["wall_clock_overhead_ratio"]
        elim_r = row["flip_elimination_rate"]
        if elim_r >= 0.90 and live_ov < best_overhead:
            best_overhead = live_ov
            best_elim = elim_r
    if best_overhead == float("inf"):
        # Pick highest elimination tau
        best_key = max(primary_single_sweep.keys(), key=lambda k: primary_single_sweep[k]["flip_elimination_rate"])
        best_overhead = live_fp16_gate_overhead[best_key]["wall_clock_overhead_ratio"]
        best_elim = primary_single_sweep[best_key]["flip_elimination_rate"]

    kill_criteria = evaluate_kill_criteria(
        k1_native_classification_flip_rate=native_cls_flip,
        k1_native_trajectory_div_rate=native_traj_div,
        k2_single_step_sweep=primary_single_sweep,
        k2_trajectory_sweep=traj_gate_b200,
        k3_linear_q32_lowp_norm_flips=k3_bf16["q32_linear_plus_lowp_nonlinear"]["vocab_flips"],
        k3_linear_q32_fp64_norm_flips=k3_q32_fp64_flips,
        k3_baseline_total_flips=k3_bf16["lowp_baseline"]["vocab_flips"],
        k4_best_overhead_ratio=best_overhead,
        k4_best_flip_elimination_rate=best_elim,
    )

    if snapshot_output is not None:
        snap_arms_ss = {
            k: arm_logits[k]
            for k in (
                "cpu_fp32",
                "mps_fp32",
                "mps_fp16_b16",
                "mps_fp16_b1",
                "mps_bf16",
                "mlx_fp32",
                "mlx_fp16",
                "mlx_bf16",
                "radix16_s2_all28",
                "radix16_s1_drop_all28",
                "q32_lm_head_s2",
            )
            if k in arm_logits
        }
        snap_arms_gen = {
            "mlx_fp32": gen_mlx_fp32,
            "mlx_fp16": gen_mlx_fp16,
            "mlx_bf16": gen_mlx_bf16,
            "mps_fp16": gen_mps_fp16,
            "radix16_s1_drop_all28": gen_radix16_s1,
        }
        snapshot_obj = _build_cross_vendor_snapshot(
            model_id=model_id,
            mc_prompts=mc_prompts,
            choice_token_ids=choice_token_ids,
            arm_logits=snap_arms_ss,
            gen_prompts=gen_prompts,
            gen_arms=snap_arms_gen,
        )
        snap_path = Path(snapshot_output)
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_text(json.dumps(snapshot_obj, indent=2) + "\n", encoding="utf-8")
        _log(f"Exported cross-vendor snapshot to {snap_path}")

    total_runtime_s = round(time.perf_counter() - t_start, 2)
    _log(f"Full Qwen2.5-1.5B audit & margin-gate evaluation completed in {total_runtime_s}s!")

    audit_payload: dict[str, Any] = {
        "model_id": model_id,
        "snapshot_path": str(snap),
        "n_mc_prompts": len(mc_prompts),
        "n_gen_prompts": len(gen_prompts),
        "gen_tokens": gen_tokens,
        "choice_token_ids": choice_token_ids,
        "q32_associativity_invariance": verify_q32_invariance(k=1536, out_features=256, seed=seed),
        "fp4_e2m1_pigeonhole_audit": fp4_e2m1_pigeonhole_audit(seed=seed),
        "q32_qwen_lm_head_meta": q32_head_meta,
        "b200_k1536_calibration": b200_cal,
        "single_step_flip_law_arms": single_step_metrics,
        "mps_fp16_b1_vs_b16_direct": mps_b1_vs_b16,
        "theorem2_fit_mc_4way": theorem2_fit_mc,
        "theorem2_fit_full_vocab": theorem2_fit_vocab,
        "autoregressive_64tok_chain_audits": traj_audits,
        "q32_vs_nonlinear_layer27_attribution": k3_attr,
        "timings_seconds": backend_timings,
        "total_runtime_seconds": total_runtime_s,
    }

    gate_payload: dict[str, Any] = {
        "model_id": model_id,
        "tau_grid_nats": list(DEFAULT_TAU_GRID),
        "fast_token_ms_mlx_fp16_amortized": round(fast_token_ms, 4),
        "q32_fp64_top256_single_token_escalation_ms": round(q32_single_token_ms, 4),
        "q32_fp64_full151936_single_token_escalation_ms": round(q32_full_vocab_single_token_ms, 4),
        "q32_top256_vs_full151936_argmax_parity_rate": top256_q32_parity_rate,
        "single_step_margin_gate_regimes": gate_single_step_regimes,
        "live_multistep_64x64_margin_gate_b200": traj_gate_b200,
        "live_mlx_fp16_end_to_end_overhead_sweep": live_fp16_gate_overhead,
        "dual_call_canary_checks": {
            "torch_mps_fp16": canary_mps,
            "mlx_metal_fp16": canary_mlx,
            "b200_deterministic_bias_blindspot": canary_b200_blindspot,
        },
        "kill_criteria_verdicts": kill_criteria,
        "total_runtime_seconds": total_runtime_s,
    }
    return audit_payload, gate_payload
