"""Margin-gated associative escalation, Theorem 1 KL bounds, canary check, and Kill Criteria K1-K4."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import numpy as np

from arithseal.quant import Radix16QuantizedTensor, q32_linear, quantize_radix16

DEFAULT_TAU_GRID = (0.05, 0.10, 0.25, 0.50)


def softmax_fp64(logits: np.ndarray) -> np.ndarray:
    """Numerically exact FP64 softmax along the last axis."""
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=-1, keepdims=True)


def kl_divergence_from_logits(logits_ref: np.ndarray, logits_approx: np.ndarray) -> np.ndarray:
    """Compute exact KL(P_ref || P_approx) in nats using FP64 log-softmax."""
    z0 = np.asarray(logits_ref, dtype=np.float64)
    z1 = np.asarray(logits_approx, dtype=np.float64)
    lse0 = np.max(z0, axis=-1, keepdims=True)
    lse1 = np.max(z1, axis=-1, keepdims=True)
    log_p0 = (z0 - lse0) - np.log(np.sum(np.exp(z0 - lse0), axis=-1, keepdims=True))
    log_p1 = (z1 - lse1) - np.log(np.sum(np.exp(z1 - lse1), axis=-1, keepdims=True))
    p0 = np.exp(log_p0)
    kl = np.sum(p0 * (log_p0 - log_p1), axis=-1)
    return np.maximum(kl, 0.0)


def theorem1_flip_kl_bound(logits: np.ndarray) -> dict[str, float]:
    """Compute Theorem 1 (arXiv:2612.40897v1) exact single-sample flip KL lower bounds.

    For P_0 = softmax(logits) with top-2 probabilities p1 >= p2, s = p1 + p2,
    r = p1 / s = sigmoid(Delta), delta_p = p1 - p2:
        KL(P_0 || P_q) >= s * [ln 2 - H_2(r)]
                       >= (p1 - p2)^2 / (2 * (p1 + p2))
                       >= delta_p^2 / 2
    """
    z = np.asarray(logits, dtype=np.float64).ravel()
    if z.size < 2:
        raise ValueError("logits must contain at least 2 entries")
    top2_idx = np.argpartition(z, -2)[-2:]
    if z[top2_idx[1]] > z[top2_idx[0]]:
        a, b = int(top2_idx[1]), int(top2_idx[0])
    else:
        a, b = int(top2_idx[0]), int(top2_idx[1])
    delta_nats = float(z[a] - z[b])

    probs = softmax_fp64(z)
    p1 = float(probs[a])
    p2 = float(probs[b])
    s = p1 + p2
    r = p1 / s if s > 0.0 else 0.5
    # Binary entropy H_2(r) in nats
    h2 = 0.0
    if 0.0 < r < 1.0:
        h2 = -(r * math.log(r) + (1.0 - r) * math.log(1.0 - r))
    kl_exact = max(0.0, s * (math.log(2.0) - h2))
    delta_p = p1 - p2
    kl_quad = (delta_p * delta_p) / (2.0 * s) if s > 0.0 else 0.0
    kl_delta_p = 0.5 * delta_p * delta_p

    return {
        "top1_id": float(a),
        "top2_id": float(b),
        "delta_nats": delta_nats,
        "p1": p1,
        "p2": p2,
        "delta_p": delta_p,
        "kl_min_exact": kl_exact,
        "kl_min_quad": kl_quad,
        "kl_min_delta_p": kl_delta_p,
    }


def rmsnorm_fp64(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact FP64 RMSNorm."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    return xf * (1.0 / np.sqrt(var + eps)) * wf


def rmsnorm_lowp(
    x: np.ndarray,
    weight: np.ndarray,
    dtype_name: str = "fp16",
    eps: float = 1e-6,
) -> np.ndarray:
    """Low-precision (FP16 or BF16) RMSNorm matching non-fused low-bit float execution."""
    if dtype_name == "fp16":
        xf = np.asarray(x, dtype=np.float16)
        wf = np.asarray(weight, dtype=np.float16)
        # Naive FP16 RMSNorm (accumulating mean-square in FP16)
        sq = (xf * xf).astype(np.float16)
        var = np.mean(sq, axis=-1, keepdims=True, dtype=np.float16)
        inv = np.float16(1.0) / np.sqrt((var + np.float16(eps)).astype(np.float16))
        return (xf * inv * wf).astype(np.float64)
    if dtype_name == "bf16":
        from arithseal.probe import _cast_bf16_as_fp64

        xf = _cast_bf16_as_fp64(x)
        wf = _cast_bf16_as_fp64(weight)
        sq = _cast_bf16_as_fp64(xf * xf)
        var = _cast_bf16_as_fp64(np.mean(sq, axis=-1, keepdims=True))
        inv = _cast_bf16_as_fp64(1.0 / np.sqrt(var + eps))
        return _cast_bf16_as_fp64(_cast_bf16_as_fp64(xf * inv) * wf)
    raise ValueError(f"Unsupported lowp dtype: {dtype_name}")


def associative_exact_step_logits(
    hidden_pre_norm: np.ndarray,
    norm_weight: np.ndarray,
    qw_head: Radix16QuantizedTensor,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run exact associative escalation path: FP64 RMSNorm + Q32 int64 associative LM head."""
    h_norm = rmsnorm_fp64(hidden_pre_norm, norm_weight, eps=eps)
    qx = quantize_radix16(h_norm, slices=2, rotate=True)
    logits, meta = q32_linear(qx, qw_head)
    return logits, meta


def evaluate_single_step_margin_gate(
    logits_ref: np.ndarray,
    logits_fast: np.ndarray,
    logits_escalated: np.ndarray,
    *,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    fast_step_ms: float | None = None,
    escalate_step_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate single-step margin-gated escalation across tau_grid.

    At each sample i:
      - Inspect fast logits_fast[i], compute top-2 margin Delta_i and Theorem 1 bound.
      - If Delta_i < tau, escalate to logits_escalated[i] (associative Q32 + FP64 norm).
      - Measure exact flip elimination, escalation rate, and wall-clock overhead ratio.
    """
    z_ref = np.asarray(logits_ref, dtype=np.float64)
    z_fast = np.asarray(logits_fast, dtype=np.float64)
    z_esc = np.asarray(logits_escalated, dtype=np.float64)
    n = z_ref.shape[0]

    y_ref = np.argmax(z_ref, axis=-1)
    y_fast = np.argmax(z_fast, axis=-1)
    y_esc = np.argmax(z_esc, axis=-1)

    bounds = [theorem1_flip_kl_bound(z_fast[i]) for i in range(n)]
    margins = np.array([b["delta_nats"] for b in bounds], dtype=np.float64)
    kl_mins = np.array([b["kl_min_delta_p"] for b in bounds], dtype=np.float64)

    raw_flips = y_fast != y_ref
    n_raw_flips = int(np.sum(raw_flips))
    raw_flip_rate = float(n_raw_flips / n)
    esc_floor_flips = int(np.sum(y_esc != y_ref))
    esc_floor_rate = float(esc_floor_flips / n)

    mean_kl_fast = float(np.mean(kl_divergence_from_logits(z_ref, z_fast)))
    mean_kl_esc = float(np.mean(kl_divergence_from_logits(z_ref, z_esc)))

    sweep: dict[str, Any] = {}
    for tau in tau_grid:
        escalate_mask = margins < float(tau)
        n_esc = int(np.sum(escalate_mask))
        esc_rate = float(n_esc / n)

        y_gated = np.where(escalate_mask, y_esc, y_fast)
        residual_flips = int(np.sum(y_gated != y_ref))
        residual_flip_rate = float(residual_flips / n)
        if n_raw_flips > 0:
            flip_elim = float(1.0 - (residual_flips / n_raw_flips))
        else:
            flip_elim = 1.0

        overhead_ratio = None
        if fast_step_ms is not None and escalate_step_ms is not None and fast_step_ms > 0.0:
            overhead_ratio = float(1.0 + esc_rate * (escalate_step_ms / fast_step_ms))

        sweep[f"tau={tau:.2f}"] = {
            "tau_nats": float(tau),
            "escalated_count": n_esc,
            "escalation_rate": esc_rate,
            "raw_flips": n_raw_flips,
            "residual_flips": residual_flips,
            "residual_flip_rate": residual_flip_rate,
            "flip_elimination_rate": flip_elim,
            "mean_kl_min_delta_p_escalated": (
                float(np.mean(kl_mins[escalate_mask])) if n_esc > 0 else 0.0
            ),
            "mean_kl_min_delta_p_kept": (
                float(np.mean(kl_mins[~escalate_mask])) if n_esc < n else 0.0
            ),
            "wall_clock_overhead_ratio": overhead_ratio,
        }

    # Share of raw flips occurring at Delta < 0.1 and < 0.25 nats
    flip_margins = margins[raw_flips]
    return {
        "n_samples": n,
        "raw_flips": n_raw_flips,
        "raw_flip_rate": raw_flip_rate,
        "always_escalated_flips": esc_floor_flips,
        "always_escalated_flip_rate": esc_floor_rate,
        "mean_kl_fast_vs_ref": mean_kl_fast,
        "mean_kl_escalated_vs_ref": mean_kl_esc,
        "share_raw_flips_below_0_1_nats": (
            float(np.mean(flip_margins < 0.10)) if flip_margins.size > 0 else 0.0
        ),
        "share_raw_flips_below_0_25_nats": (
            float(np.mean(flip_margins < 0.25)) if flip_margins.size > 0 else 0.0
        ),
        "median_margin_all_nats": float(np.median(margins)),
        "median_margin_flipped_nats": (
            float(np.median(flip_margins)) if flip_margins.size > 0 else None
        ),
        "tau_sweep": sweep,
    }


def run_dual_call_canary(
    eval_fn: Callable[[], np.ndarray],
    *,
    num_pairs: int = 3,
) -> dict[str, Any]:
    """NDGuard-style dual-call race canary checking same-chip repeatability."""
    pair_results = []
    any_mismatch = False
    t0 = time.perf_counter()
    for pair_idx in range(num_pairs):
        out_a = np.asarray(eval_fn(), dtype=np.float64)
        out_b = np.asarray(eval_fn(), dtype=np.float64)
        max_diff = float(np.max(np.abs(out_a - out_b)))
        bit_exact = bool(np.array_equal(out_a, out_b))
        top1_match = bool(int(np.argmax(out_a)) == int(np.argmax(out_b)))
        if not bit_exact:
            any_mismatch = True
        pair_results.append(
            {
                "pair": pair_idx,
                "bit_identical": bit_exact,
                "top1_match": top1_match,
                "max_abs_diff": max_diff,
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "num_pairs": num_pairs,
        "status": "RACE_DETECTED" if any_mismatch else "PASS_SAME_CHIP_REPEATABLE",
        "bit_identical_all_pairs": not any_mismatch,
        "elapsed_ms": round(elapsed_ms, 3),
        "pairs": pair_results,
    }


def evaluate_kill_criteria(
    *,
    k1_native_classification_flip_rate: float,
    k1_native_trajectory_div_rate: float,
    k2_single_step_sweep: dict[str, Any],
    k2_trajectory_sweep: dict[str, Any] | None,
    k3_linear_q32_lowp_norm_flips: int,
    k3_linear_q32_fp64_norm_flips: int,
    k3_baseline_total_flips: int,
    k4_best_overhead_ratio: float,
    k4_best_flip_elimination_rate: float,
) -> dict[str, Any]:
    """Evaluate all 4 pre-committed falsification Kill Criteria (K1-K4) verbatim."""
    # K1: Native M1 Pro Cross-Backend Drift (< 1.0% on BOTH single-step AND multi-step)
    k1_triggered = (k1_native_classification_flip_rate < 0.01) and (
        k1_native_trajectory_div_rate < 0.01
    )
    k1 = {
        "criterion": "K1_native_m1_pro_cross_backend_drift",
        "threshold": "TRIGGERED if native classification flips < 1.0% AND native 64-token trajectory divergence < 1.0%",
        "measured_native_classification_flip_rate": k1_native_classification_flip_rate,
        "measured_native_trajectory_divergence_rate": k1_native_trajectory_div_rate,
        "verdict": "TRIGGERED" if k1_triggered else "PASS",
        "note": (
            "Native M1 Pro FP16/BF16 cross-backend drift stays below 1.0% on both tests "
            "(consistent with Apple Metal stability); gate evaluated on verified flip-inducing regimes."
            if k1_triggered
            else "Native M1 Pro cross-backend execution produces >= 1.0% real decision or trajectory drift."
        ),
    }

    # K2: Margin Gate Coverage vs Escalation Cost
    # PASS if at any tau in {0.05, 0.10, 0.25, 0.50}:
    #   (single-step elim >= 0.90 and esc <= 0.20) OR (trajectory elim >= 0.80 and esc <= 0.25)
    k2_single_pass_taus = []
    for key, row in k2_single_step_sweep.items():
        if row["flip_elimination_rate"] >= 0.90 and row["escalation_rate"] <= 0.20:
            k2_single_pass_taus.append(key)

    k2_traj_pass_taus = []
    if k2_trajectory_sweep:
        for key, row in k2_trajectory_sweep.items():
            elim = row.get("trajectory_divergence_elimination_rate", row.get("flip_elimination_rate", 0.0))
            if elim >= 0.80 and row["escalation_rate"] <= 0.25:
                k2_traj_pass_taus.append(key)

    k2_pass = bool(k2_single_pass_taus or k2_traj_pass_taus)
    k2 = {
        "criterion": "K2_margin_gate_coverage_vs_cost",
        "threshold": (
            "PASS if (>= 90% single-step flip elim at <= 20% escalation) "
            "OR (>= 80% 64-token trajectory elim at <= 25% escalation)"
        ),
        "single_step_passing_taus": k2_single_pass_taus,
        "trajectory_passing_taus": k2_traj_pass_taus,
        "verdict": "PASS" if k2_pass else "TRIGGERED/FALSIFIED",
        "note": (
            "Margin-gated associative escalation satisfies Pareto coverage-cost gate."
            if k2_pass
            else "Eliminating >= 90% of flips / >= 80% of trajectory splits requires exceeding escalation budget."
        ),
    }

    # K3: Linear-Only Q32 Swamped by Non-Linear Float Drift
    # Threshold: If > 50% of cross-backend/baseline flips survive when linear matmuls are Q32
    # while RMSNorm/Softmax remain FP16/BF16 (compared against Q32 + FP64 norm).
    surviving_share = (
        float(k3_linear_q32_lowp_norm_flips / k3_baseline_total_flips)
        if k3_baseline_total_flips > 0
        else 0.0
    )
    nonlinear_only_excess = max(0, k3_linear_q32_lowp_norm_flips - k3_linear_q32_fp64_norm_flips)
    nonlinear_share_of_q32_residual = (
        float(nonlinear_only_excess / k3_linear_q32_lowp_norm_flips)
        if k3_linear_q32_lowp_norm_flips > 0
        else 0.0
    )
    k3_triggered = surviving_share > 0.50
    k3 = {
        "criterion": "K3_linear_q32_vs_nonlinear_float_drift",
        "threshold": "TRIGGERED if > 50% of flips survive under Q32-linear + FP16/BF16-norm/softmax",
        "baseline_total_flips": k3_baseline_total_flips,
        "q32_linear_lowp_norm_flips": k3_linear_q32_lowp_norm_flips,
        "q32_linear_fp64_norm_flips": k3_linear_q32_fp64_norm_flips,
        "surviving_flip_share_under_q32_lowp_norm": surviving_share,
        "nonlinear_attributable_share_of_q32_residual": nonlinear_share_of_q32_residual,
        "verdict": "TRIGGERED" if k3_triggered else "PASS",
        "note": (
            "Linear-only Q32 leaves > 50% of flips alive when RMSNorm/Softmax remain in low precision; "
            "deterministic serving requires pairing Q32 linear with FP64/fixed-point non-linearities."
            if k3_triggered
            else "Q32 linear accumulation eliminates >= 50% of flips; pairing with FP64 norm closes residual drift."
        ),
    }

    # K4: Wall-Clock Latency Overhead Ceiling
    # TRIGGERED if overhead > 1.35x OR flip elimination < 0.90 at <= 1.35x
    k4_pass = (k4_best_overhead_ratio <= 1.35) and (k4_best_flip_elimination_rate >= 0.90)
    # Compute exact kernel-fusion speedup factor needed if triggered
    fusion_speedup_needed = (
        max(1.0, (k4_best_overhead_ratio - 1.0) / 0.35) if not k4_pass else 1.0
    )
    k4 = {
        "criterion": "K4_latency_overhead_ceiling",
        "threshold": "PASS if end-to-end overhead <= 1.35x AND flip elimination >= 90%",
        "measured_overhead_ratio": k4_best_overhead_ratio,
        "measured_flip_elimination_rate": k4_best_flip_elimination_rate,
        "kernel_fusion_speedup_needed_for_1_35x": round(fusion_speedup_needed, 3),
        "verdict": "PASS" if k4_pass else "TRIGGERED",
        "note": (
            "End-to-end margin-gated escalation stays within 1.35x latency with >= 90% flip elimination."
            if k4_pass
            else (
                "Reference Python/NumPy v0.1 escalation exceeds 1.35x latency ceiling or misses 90% "
                "flip elimination; label v0.1 as reference audit/verification prototype pending Metal/Triton Q32 fusion."
            )
        ),
    }

    return {"K1": k1, "K2": k2, "K3": k3, "K4": k4}
