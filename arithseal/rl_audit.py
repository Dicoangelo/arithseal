"""Production RLVR / GRPO Rollout-vs-Trainer Numerical Drift Auditor (`arithseal rl-audit`).

Quantifies numerical log-probability mismatch between fast rollout inference engines
(e.g., BF16/FP16 or small-batch decode) and trainer evaluation engines (e.g., FP32 or
large-batch teacher-forced forward) on IDENTICAL model weights:
  - Per-token logprob drift |log pi_train - log pi_rollout| (mean, P95, P99, max).
  - Exact token importance-sampling (IS) ratio r_t = exp(log pi_train - log pi_rollout)
    and sequence-level product R_seq = prod_t r_t, plus log-space Kish ESS / N.
  - PPO / GRPO clipping distortion rate at eps in {0.1, 0.2} purely from numeric drift.
  - Near-tie concentration of extreme IS spikes on Delta_t < 0.1 nats vs wide margins.
  - Margin-gated selective rollout recalibration across tau in {0.05, 0.10, 0.25, 0.50} nats.
  - Cryptographic sealing via `arithseal.receipts` (RFC 8785 JCS + RFC 6962 Merkle + Ed25519).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from arithseal.receipts import seal_artifact, write_sealed_receipt

DEFAULT_TAU_GRID: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50)
DEFAULT_CLIP_EPSILONS: tuple[float, ...] = (0.1, 0.2)
DEFAULT_HORIZON_GRID: tuple[int, ...] = (64, 128, 256, 512, 1024)
NEAR_TIE_MARGIN_THRESHOLD_NATS: float = 0.10
IS_SPIKE_RATIO_THRESHOLD: float = 0.05
LOGPROB_SPIKE_THRESHOLD: float = 0.02


@dataclass(frozen=True)
class RolloutTrainerSequence:
    """Single paired trajectory of rollout vs trainer token logprobs and optional top-2 margins."""

    prompt_id: str
    rollout_logprobs: tuple[float, ...]
    trainer_logprobs: tuple[float, ...]
    top2_margins: tuple[float, ...] | None = None
    token_ids: tuple[int, ...] | None = None
    recalibrated_logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        n_roll = len(self.rollout_logprobs)
        n_train = len(self.trainer_logprobs)
        if n_roll != n_train:
            raise ValueError(
                f"Sequence {self.prompt_id!r} length mismatch: "
                f"rollout={n_roll} vs trainer={n_train}"
            )
        if n_roll == 0:
            raise ValueError(f"Sequence {self.prompt_id!r} must contain at least 1 token")
        if self.top2_margins is not None and len(self.top2_margins) != n_roll:
            raise ValueError(
                f"Sequence {self.prompt_id!r} top2_margins length mismatch: "
                f"{len(self.top2_margins)} vs {n_roll}"
            )
        if self.token_ids is not None and len(self.token_ids) != n_roll:
            raise ValueError(
                f"Sequence {self.prompt_id!r} token_ids length mismatch: "
                f"{len(self.token_ids)} vs {n_roll}"
            )
        if self.recalibrated_logprobs is not None and len(self.recalibrated_logprobs) != n_roll:
            raise ValueError(
                f"Sequence {self.prompt_id!r} recalibrated_logprobs length mismatch: "
                f"{len(self.recalibrated_logprobs)} vs {n_roll}"
            )


# ---------------------------------------------------------------------------
# Numerical Helpers
# ---------------------------------------------------------------------------


def _safe_float_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values encountered in {name}")
    return arr


def _summary_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _logsumexp(arr: np.ndarray) -> float:
    if arr.size == 0:
        return float("-inf")
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(arr - m))))


def compute_kish_ess_from_log_weights(log_weights: np.ndarray) -> dict[str, float]:
    """Compute exact Kish effective sample size ESS = (sum w_i)^2 / sum(w_i^2) in log-space.

    Operating in log-space guarantees stability even if cumulative log-IS ratios are large.
    """
    n = int(log_weights.size)
    if n == 0:
        return {"n": 0, "ess": 0.0, "ess_over_n": 1.0}
    lse1 = _logsumexp(log_weights)
    lse2 = _logsumexp(2.0 * log_weights)
    log_ess = 2.0 * lse1 - lse2
    ess = float(math.exp(min(log_ess, math.log(float(n)) + 1e-12)))
    ess = min(max(ess, 1.0), float(n))
    return {
        "n": n,
        "ess": ess,
        "ess_over_n": float(ess / float(n)),
    }


def _safe_exp(log_ratios: np.ndarray, max_exp_arg: float = 500.0) -> tuple[np.ndarray, int]:
    """Exponentiate log ratios while counting any extreme overflow-clipped entries."""
    clipped_hi = int(np.sum(log_ratios > max_exp_arg))
    clipped_lo = int(np.sum(log_ratios < -max_exp_arg))
    ratios = np.exp(np.clip(log_ratios, -max_exp_arg, max_exp_arg))
    return ratios, clipped_hi + clipped_lo


def _log_softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    shifted = z - z_max
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _top2_margins_from_logits(logits: np.ndarray) -> np.ndarray:
    """Compute exact top-2 logit margin Delta = z_(1) - z_(2) along the last axis."""
    z = np.asarray(logits, dtype=np.float64)
    if z.shape[-1] < 2:
        raise ValueError("Vocabulary dimension must be >= 2 to compute top-2 margin")
    top2 = np.partition(z, -2, axis=-1)[..., -2:]
    return np.abs(top2[..., 1] - top2[..., 0])


# ---------------------------------------------------------------------------
# Core RLVR / GRPO Drift Audit Engine
# ---------------------------------------------------------------------------


def audit_rollout_trainer_drift(
    sequences: Sequence[RolloutTrainerSequence],
    *,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    clip_epsilons: Sequence[float] = DEFAULT_CLIP_EPSILONS,
    near_tie_margin_nats: float = NEAR_TIE_MARGIN_THRESHOLD_NATS,
    is_spike_threshold: float = IS_SPIKE_RATIO_THRESHOLD,
    logprob_spike_threshold: float = LOGPROB_SPIKE_THRESHOLD,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact RLVR / GRPO rollout-vs-trainer numerical drift and recalibration metrics."""
    if len(sequences) == 0:
        raise ValueError("At least one paired sequence is required for RL drift audit")

    token_delta_signed_list: list[np.ndarray] = []
    token_margins_list: list[np.ndarray] = []
    token_recal_delta_list: list[np.ndarray] = []
    seq_log_ratios: list[float] = []
    seq_lengths: list[int] = []
    per_sequence_summaries: list[dict[str, Any]] = []

    all_have_margins = all(seq.top2_margins is not None for seq in sequences)
    any_have_recal = any(seq.recalibrated_logprobs is not None for seq in sequences)

    for seq in sequences:
        lp_r = _safe_float_array(seq.rollout_logprobs, f"{seq.prompt_id}.rollout_logprobs")
        lp_t = _safe_float_array(seq.trainer_logprobs, f"{seq.prompt_id}.trainer_logprobs")
        delta = lp_t - lp_r  # log pi_train(a_t) - log pi_rollout(a_t)
        abs_delta = np.abs(delta)
        r_tok, _ = _safe_exp(delta)
        abs_r_dev = np.abs(r_tok - 1.0)
        seq_log_r = float(np.sum(delta))
        seq_r = float(math.exp(max(min(seq_log_r, 500.0), -500.0)))

        token_delta_signed_list.append(delta)
        seq_log_ratios.append(seq_log_r)
        seq_lengths.append(int(lp_r.size))

        if all_have_margins and seq.top2_margins is not None:
            margins = _safe_float_array(seq.top2_margins, f"{seq.prompt_id}.top2_margins")
            token_margins_list.append(margins)

        if any_have_recal:
            if seq.recalibrated_logprobs is not None:
                lp_rec = _safe_float_array(
                    seq.recalibrated_logprobs, f"{seq.prompt_id}.recalibrated_logprobs"
                )
                token_recal_delta_list.append(lp_t - lp_rec)
            else:
                token_recal_delta_list.append(np.zeros_like(delta))

        per_sequence_summaries.append(
            {
                "prompt_id": seq.prompt_id,
                "n_tokens": int(lp_r.size),
                "mean_abs_logprob_drift": float(np.mean(abs_delta)),
                "max_abs_logprob_drift": float(np.max(abs_delta)),
                "seq_log_is_ratio": seq_log_r,
                "seq_is_ratio": seq_r,
                "clip_count_eps_0_1": int(np.sum(abs_r_dev > 0.1)),
                "clip_count_eps_0_2": int(np.sum(abs_r_dev > 0.2)),
            }
        )

    all_delta_signed = np.concatenate(token_delta_signed_list)
    all_delta_abs = np.abs(all_delta_signed)
    all_r_tok, tok_overflow_cnt = _safe_exp(all_delta_signed)
    all_r_dev = np.abs(all_r_tok - 1.0)

    seq_log_r_arr = np.asarray(seq_log_ratios, dtype=np.float64)
    seq_r_arr, seq_overflow_cnt = _safe_exp(seq_log_r_arr)
    seq_r_dev = np.abs(seq_r_arr - 1.0)

    n_tokens = int(all_delta_signed.size)
    n_sequences = int(len(sequences))

    # 1. Per-token logprob drift
    logprob_drift = {
        "abs_drift": _summary_stats(all_delta_abs),
        "signed_drift": {
            "mean": float(np.mean(all_delta_signed)),
            "median": float(np.percentile(all_delta_signed, 50)),
            "std": float(np.std(all_delta_signed)),
            "min": float(np.min(all_delta_signed)),
            "max": float(np.max(all_delta_signed)),
        },
    }

    # 2. Exact token & sequence importance-sampling ratios + ESS / N
    seq_ess = compute_kish_ess_from_log_weights(seq_log_r_arr)
    tok_ess = compute_kish_ess_from_log_weights(all_delta_signed)
    importance_sampling = {
        "token_ratio_r_t": _summary_stats(all_r_tok),
        "token_abs_deviation_from_1": _summary_stats(all_r_dev),
        "token_exp_clamped_count": tok_overflow_cnt,
        "token_ess": tok_ess,
        "sequence_log_ratio": _summary_stats(seq_log_r_arr),
        "sequence_ratio_R_seq": _summary_stats(seq_r_arr),
        "sequence_abs_deviation_from_1": _summary_stats(seq_r_dev),
        "sequence_exp_clamped_count": seq_overflow_cnt,
        "sequence_ess": seq_ess,
    }

    # 3. PPO / GRPO clipping distortion rates (identical weights, pure numerical mismatch)
    clipping_distortion: dict[str, Any] = {}
    for eps in clip_epsilons:
        eps_f = float(eps)
        key = f"eps_{eps_f:g}"
        tok_hi = all_r_tok > (1.0 + eps_f)
        tok_lo = all_r_tok < (1.0 - eps_f)
        tok_clip = all_r_dev > eps_f
        seq_clip = seq_r_dev > eps_f
        clipping_distortion[key] = {
            "epsilon": eps_f,
            "token_clipped_count": int(np.sum(tok_clip)),
            "token_clip_rate": float(np.mean(tok_clip)),
            "token_clipped_above_count": int(np.sum(tok_hi)),
            "token_clipped_below_count": int(np.sum(tok_lo)),
            "sequence_clipped_count": int(np.sum(seq_clip)),
            "sequence_clip_rate": float(np.mean(seq_clip)),
        }

    # 4. Near-tie concentration & 5. Margin-gated selective rollout recalibration
    if all_have_margins:
        all_margins = np.concatenate(token_margins_list)
        near_tie_mask = all_margins < float(near_tie_margin_nats)
        wide_mask = ~near_tie_mask
        n_near = int(np.sum(near_tie_mask))
        n_wide = int(np.sum(wide_mask))

        spike_is = all_r_dev > float(is_spike_threshold)
        spike_lp = all_delta_abs > float(logprob_spike_threshold)
        spike_any = spike_is | spike_lp

        def _concentration_block(spike_mask: np.ndarray, desc: str) -> dict[str, Any]:
            tot_spikes = int(np.sum(spike_mask))
            near_spikes = int(np.sum(spike_mask & near_tie_mask))
            wide_spikes = int(np.sum(spike_mask & wide_mask))
            rate_near = float(near_spikes / n_near) if n_near > 0 else 0.0
            rate_wide = float(wide_spikes / n_wide) if n_wide > 0 else 0.0
            lift: float | None
            if rate_wide > 0.0:
                lift = float(rate_near / rate_wide)
            elif rate_near > 0.0:
                lift = None
            else:
                lift = 1.0
            return {
                "definition": desc,
                "total_spikes": tot_spikes,
                "spike_rate_overall": float(tot_spikes / n_tokens),
                "spikes_in_near_tie": near_spikes,
                "spikes_in_wide_margin": wide_spikes,
                "share_of_spikes_in_near_tie": (
                    float(near_spikes / tot_spikes) if tot_spikes > 0 else 0.0
                ),
                "share_of_spikes_in_wide_margin": (
                    float(wide_spikes / tot_spikes) if tot_spikes > 0 else 0.0
                ),
                "spike_rate_given_near_tie": rate_near,
                "spike_rate_given_wide_margin": rate_wide,
                "near_tie_enrichment_ratio": lift,
            }

        near_tie_concentration: dict[str, Any] = {
            "available": True,
            "near_tie_margin_threshold_nats": float(near_tie_margin_nats),
            "near_tie_token_count": n_near,
            "near_tie_token_fraction": float(n_near / n_tokens),
            "wide_margin_token_count": n_wide,
            "wide_margin_token_fraction": float(n_wide / n_tokens),
            "median_margin_all_nats": float(np.median(all_margins)),
            "is_ratio_spikes": _concentration_block(
                spike_is, f"|r_t - 1| > {is_spike_threshold:g}"
            ),
            "logprob_drift_spikes": _concentration_block(
                spike_lp, f"|delta_logp| > {logprob_spike_threshold:g}"
            ),
            "combined_extreme_spikes": _concentration_block(
                spike_any,
                f"|r_t - 1| > {is_spike_threshold:g} OR |delta_logp| > {logprob_spike_threshold:g}",
            ),
        }

        # Margin-gated selective rollout recalibration simulator / evaluator
        p99_is_before = float(np.percentile(all_r_dev, 99))
        p99_lp_before = float(np.percentile(all_delta_abs, 99))
        seq_p99_is_before = float(np.percentile(seq_r_dev, 99))
        clip_01_before = float(np.mean(all_r_dev > 0.1))
        clip_02_before = float(np.mean(all_r_dev > 0.2))
        ess_before = seq_ess["ess_over_n"]

        recal_sweep: dict[str, Any] = {}
        for tau in tau_grid:
            tau_f = float(tau)
            rec_deltas_per_seq: list[np.ndarray] = []
            rec_seq_log_r: list[float] = []
            recomputed_count = 0

            for idx, (delta_seq, margin_seq) in enumerate(
                zip(token_delta_signed_list, token_margins_list)
            ):
                gate_mask = margin_seq < tau_f
                recomputed_count += int(np.sum(gate_mask))
                if any_have_recal:
                    exact_delta = token_recal_delta_list[idx]
                else:
                    exact_delta = np.zeros_like(delta_seq)
                new_delta = np.where(gate_mask, exact_delta, delta_seq)
                rec_deltas_per_seq.append(new_delta)
                rec_seq_log_r.append(float(np.sum(new_delta)))

            rec_all_delta = np.concatenate(rec_deltas_per_seq)
            rec_all_abs_delta = np.abs(rec_all_delta)
            rec_r_tok, _ = _safe_exp(rec_all_delta)
            rec_r_dev = np.abs(rec_r_tok - 1.0)

            rec_seq_log_arr = np.asarray(rec_seq_log_r, dtype=np.float64)
            rec_seq_r, _ = _safe_exp(rec_seq_log_arr)
            rec_seq_r_dev = np.abs(rec_seq_r - 1.0)
            rec_ess = compute_kish_ess_from_log_weights(rec_seq_log_arr)["ess_over_n"]

            p99_is_after = float(np.percentile(rec_r_dev, 99))
            p99_lp_after = float(np.percentile(rec_all_abs_delta, 99))
            seq_p99_is_after = float(np.percentile(rec_seq_r_dev, 99))
            clip_01_after = float(np.mean(rec_r_dev > 0.1))
            clip_02_after = float(np.mean(rec_r_dev > 0.2))

            p99_is_red = (
                float(1.0 - (p99_is_after / p99_is_before)) if p99_is_before > 0.0 else 1.0
            )
            p99_lp_red = (
                float(1.0 - (p99_lp_after / p99_lp_before)) if p99_lp_before > 0.0 else 1.0
            )
            clip_01_red = (
                float(1.0 - (clip_01_after / clip_01_before)) if clip_01_before > 0.0 else 1.0
            )
            clip_02_red = (
                float(1.0 - (clip_02_after / clip_02_before)) if clip_02_before > 0.0 else 1.0
            )
            ess_gap = 1.0 - ess_before
            ess_recovery = (
                float((rec_ess - ess_before) / ess_gap) if ess_gap > 1e-12 else 1.0
            )

            recal_sweep[f"tau={tau_f:.2f}"] = {
                "tau_nats": tau_f,
                "recomputed_tokens": recomputed_count,
                "total_tokens": n_tokens,
                "recomputed_fraction": float(recomputed_count / n_tokens),
                "recomputed_percent": round(100.0 * recomputed_count / n_tokens, 4),
                "p99_is_drift_before": p99_is_before,
                "p99_is_drift_after": p99_is_after,
                "p99_is_drift_reduction_fraction": p99_is_red,
                "p99_logprob_drift_before": p99_lp_before,
                "p99_logprob_drift_after": p99_lp_after,
                "p99_logprob_drift_reduction_fraction": p99_lp_red,
                "seq_p99_is_drift_before": seq_p99_is_before,
                "seq_p99_is_drift_after": seq_p99_is_after,
                "clip_rate_eps_0_1_before": clip_01_before,
                "clip_rate_eps_0_1_after": clip_01_after,
                "clip_reduction_eps_0_1": clip_01_red,
                "clip_rate_eps_0_2_before": clip_02_before,
                "clip_rate_eps_0_2_after": clip_02_after,
                "clip_reduction_eps_0_2": clip_02_red,
                "ess_over_n_before": ess_before,
                "ess_over_n_after": rec_ess,
                "ess_gap_recovered_fraction": ess_recovery,
            }

        margin_gated_recalibration: dict[str, Any] = {
            "available": True,
            "recalibration_mode": (
                "supplied_exact_recalibrated_logprobs"
                if any_have_recal
                else "exact_trainer_path_r_eq_1"
            ),
            "tau_grid_nats": [float(t) for t in tau_grid],
            "sweep": recal_sweep,
        }
    else:
        near_tie_concentration = {
            "available": False,
            "reason": "top2_margins not provided for all sequences",
        }
        margin_gated_recalibration = {
            "available": False,
            "reason": "top2_margins not provided for all sequences",
        }

    return {
        "audit_type": "rlvr_grpo_rollout_vs_trainer_drift",
        "metadata": metadata or {},
        "num_sequences": n_sequences,
        "total_tokens": n_tokens,
        "sequence_length_stats": _summary_stats(np.asarray(seq_lengths, dtype=np.float64)),
        "logprob_drift": logprob_drift,
        "importance_sampling": importance_sampling,
        "clipping_distortion": clipping_distortion,
        "near_tie_concentration": near_tie_concentration,
        "margin_gated_recalibration": margin_gated_recalibration,
        "per_sequence_summary": per_sequence_summaries,
    }


# ---------------------------------------------------------------------------
# Live Logits / PyTorch / MLX Adapters
# ---------------------------------------------------------------------------


def sequences_from_logit_arrays(
    rollout_logits: np.ndarray,
    trainer_logits: np.ndarray,
    *,
    action_token_ids: np.ndarray | None = None,
    prompt_ids: Sequence[str] | None = None,
    recalibrated_logits: np.ndarray | None = None,
) -> list[RolloutTrainerSequence]:
    """Build paired RolloutTrainerSequence records from 3D (N, T, V) or 2D (T, V) logit arrays.

    If `action_token_ids` is omitted, selects greedy rollout tokens argmax(rollout_logits).
    """
    r_z = np.asarray(rollout_logits, dtype=np.float64)
    t_z = np.asarray(trainer_logits, dtype=np.float64)
    if r_z.ndim == 2:
        r_z = r_z[None, :, :]
        t_z = t_z[None, :, :]
    if r_z.shape != t_z.shape or r_z.ndim != 3:
        raise ValueError(
            f"Expected matching (N, T, V) logit arrays, got {r_z.shape} vs {t_z.shape}"
        )

    n_seq, t_len, _ = r_z.shape
    if action_token_ids is None:
        acts = np.argmax(r_z, axis=-1)
    else:
        acts = np.asarray(action_token_ids, dtype=np.int64)
        if acts.ndim == 1:
            acts = acts[None, :]
        if acts.shape != (n_seq, t_len):
            raise ValueError(f"action_token_ids shape {acts.shape} != {(n_seq, t_len)}")

    r_lsm = _log_softmax_last_axis(r_z)
    t_lsm = _log_softmax_last_axis(t_z)
    margins = _top2_margins_from_logits(r_z)

    rec_lsm = None
    if recalibrated_logits is not None:
        rec_z = np.asarray(recalibrated_logits, dtype=np.float64)
        if rec_z.ndim == 2:
            rec_z = rec_z[None, :, :]
        if rec_z.shape != r_z.shape:
            raise ValueError(f"recalibrated_logits shape {rec_z.shape} != {r_z.shape}")
        rec_lsm = _log_softmax_last_axis(rec_z)

    seq_idx = np.arange(n_seq)[:, None]
    tok_idx = np.arange(t_len)[None, :]
    r_lp = r_lsm[seq_idx, tok_idx, acts]
    t_lp = t_lsm[seq_idx, tok_idx, acts]
    rec_lp = rec_lsm[seq_idx, tok_idx, acts] if rec_lsm is not None else None

    out: list[RolloutTrainerSequence] = []
    for i in range(n_seq):
        pid = prompt_ids[i] if prompt_ids is not None else f"seq_{i:04d}"
        out.append(
            RolloutTrainerSequence(
                prompt_id=pid,
                rollout_logprobs=tuple(float(v) for v in r_lp[i]),
                trainer_logprobs=tuple(float(v) for v in t_lp[i]),
                top2_margins=tuple(float(v) for v in margins[i]),
                token_ids=tuple(int(v) for v in acts[i]),
                recalibrated_logprobs=(
                    tuple(float(v) for v in rec_lp[i]) if rec_lp is not None else None
                ),
            )
        )
    return out


def audit_live_logits_pair(
    rollout_logits: np.ndarray,
    trainer_logits: np.ndarray,
    *,
    action_token_ids: np.ndarray | None = None,
    prompt_ids: Sequence[str] | None = None,
    recalibrated_logits: np.ndarray | None = None,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run RLVR/GRPO drift audit directly on live PyTorch/MLX/NumPy logit arrays."""
    seqs = sequences_from_logit_arrays(
        rollout_logits,
        trainer_logits,
        action_token_ids=action_token_ids,
        prompt_ids=prompt_ids,
        recalibrated_logits=recalibrated_logits,
    )
    return audit_rollout_trainer_drift(seqs, tau_grid=tau_grid, metadata=metadata)


def audit_live_callable_pair(
    prompt_token_sequences: Sequence[Sequence[int]],
    rollout_logits_fn: Callable[[Sequence[int]], np.ndarray],
    trainer_logits_fn: Callable[[Sequence[int]], np.ndarray],
    *,
    prompt_ids: Sequence[str] | None = None,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Teacher-forced live rollout-vs-trainer audit over arbitrary PyTorch/MLX forward callables.

    Each callable takes a token-id sequence of length L and returns (L, V) next-token logits.
    Logprobs are scored on the realized trajectory tokens seq[1:] (teacher-forced targets).
    """
    paired: list[RolloutTrainerSequence] = []
    for i, tok_seq in enumerate(prompt_token_sequences):
        if len(tok_seq) < 2:
            raise ValueError(f"Sequence {i} must have length >= 2 for teacher-forced scoring")
        r_logits = np.asarray(rollout_logits_fn(tok_seq), dtype=np.float64)[:-1]
        t_logits = np.asarray(trainer_logits_fn(tok_seq), dtype=np.float64)[:-1]
        targets = np.asarray(tok_seq[1:], dtype=np.int64)
        pid = prompt_ids[i] if prompt_ids is not None else f"live_{i:04d}"
        seq_obj = sequences_from_logit_arrays(
            r_logits, t_logits, action_token_ids=targets, prompt_ids=[pid]
        )[0]
        paired.append(seq_obj)
    return audit_rollout_trainer_drift(paired, tau_grid=tau_grid, metadata=metadata)


# ---------------------------------------------------------------------------
# Snapshot & JSONL Loaders (Paired Files OR Two Separate Silicon Snapshots)
# ---------------------------------------------------------------------------


def _record_to_sequence(rec: dict[str, Any], idx: int) -> RolloutTrainerSequence:
    pid = str(rec.get("prompt_id", f"seq_{idx:04d}"))
    r_lp = rec.get("rollout_logprobs")
    t_lp = rec.get("trainer_logprobs")
    if r_lp is None or t_lp is None:
        raise ValueError(
            f"Record {pid!r} missing 'rollout_logprobs' or 'trainer_logprobs'"
        )
    margins = rec.get("top2_margins")
    if margins is None:
        margins = rec.get("rollout_margins", rec.get("margins_nats"))
    tok_ids = rec.get("token_ids", rec.get("rollout_token_ids"))
    rec_lp = rec.get("recalibrated_logprobs")
    return RolloutTrainerSequence(
        prompt_id=pid,
        rollout_logprobs=tuple(float(v) for v in r_lp),
        trainer_logprobs=tuple(float(v) for v in t_lp),
        top2_margins=tuple(float(v) for v in margins) if margins is not None else None,
        token_ids=tuple(int(v) for v in tok_ids) if tok_ids is not None else None,
        recalibrated_logprobs=tuple(float(v) for v in rec_lp) if rec_lp is not None else None,
    )


def load_paired_sequences(
    path: str | Path,
    *,
    pair_key: str | None = None,
) -> tuple[list[RolloutTrainerSequence], dict[str, Any]]:
    """Load paired rollout-vs-trainer sequences from JSON or JSONL (including Colab snapshots)."""
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Empty input file: {p}")

    # Support JSONL (one JSON object per line)
    if p.suffix.lower() == ".jsonl" or ("\n" in raw_text and not raw_text.startswith(("{", "["))):
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        seqs = [_record_to_sequence(r, i) for i, r in enumerate(records)]
        return seqs, {"source_path": str(p), "format": "jsonl"}

    data = json.loads(raw_text)
    if isinstance(data, list):
        seqs = [_record_to_sequence(r, i) for i, r in enumerate(data)]
        return seqs, {"source_path": str(p), "format": "json_list"}

    if not isinstance(data, dict):
        raise ValueError(f"Unsupported JSON root type in {p}: {type(data).__name__}")

    # Unwrap sealed ArithSeal receipt if passed
    if "schema" in data and "payload" in data and isinstance(data["payload"], dict):
        data = data["payload"]

    meta: dict[str, Any] = {
        "source_path": str(p),
        "model_id": data.get("model_id"),
        "hardware": data.get("hardware"),
    }

    # Check Colab / multi-pair snapshot schema: data["rl_rollout_pairs"][pair_key]
    if "rl_rollout_pairs" in data and isinstance(data["rl_rollout_pairs"], dict):
        pairs_map = data["rl_rollout_pairs"]
        if pair_key is None:
            if len(pairs_map) == 1:
                pair_key = next(iter(pairs_map.keys()))
            else:
                avail = sorted(pairs_map.keys())
                raise ValueError(
                    f"Multiple rl_rollout_pairs found in {p}; pass --pair-key from {avail}"
                )
        if pair_key not in pairs_map:
            raise KeyError(
                f"pair_key {pair_key!r} not in {sorted(pairs_map.keys())}"
            )
        block = pairs_map[pair_key]
        recs = block["sequences"] if isinstance(block, dict) and "sequences" in block else block
        meta["pair_key"] = pair_key
        if isinstance(block, dict):
            meta["rollout_arm"] = block.get("rollout_arm")
            meta["trainer_arm"] = block.get("trainer_arm")
        seqs = [_record_to_sequence(r, i) for i, r in enumerate(recs)]
        return seqs, meta

    for key in ("sequences", "records", "rl_pairs"):
        if key in data and isinstance(data[key], list):
            seqs = [_record_to_sequence(r, i) for i, r in enumerate(data[key])]
            return seqs, meta

    raise ValueError(
        f"Could not locate paired RL sequences in {p}; expected keys "
        "'sequences', 'records', 'rl_pairs', or 'rl_rollout_pairs'."
    )


def _extract_greedy_records_from_snapshot(
    data: dict[str, Any], arm: str | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract greedy chain records from a single-arm or multi-arm snapshot JSON."""
    if "schema" in data and "payload" in data and isinstance(data["payload"], dict):
        data = data["payload"]

    meta = {
        "model_id": data.get("model_id"),
        "hardware": data.get("hardware", data.get("host")),
        "arm": arm,
    }
    # Support arm-first layout: {"arms": {arm_name: {"greedy_chains": [...]}}}
    for group_key in ("arms", "backends"):
        group_map = data.get(group_key)
        if isinstance(group_map, dict) and group_map:
            chosen = arm
            if chosen is None:
                if len(group_map) == 1:
                    chosen = next(iter(group_map.keys()))
                else:
                    raise ValueError(
                        f"Multi-arm snapshot requires arm selector; available: "
                        f"{sorted(group_map.keys())}"
                    )
            if chosen not in group_map:
                raise KeyError(f"Arm {chosen!r} not found in {group_key}: {sorted(group_map.keys())}")
            sub = group_map[chosen]
            if isinstance(sub, dict):
                meta["arm"] = chosen
                gc = sub.get("greedy_chains", sub.get("greedy_records"))
                if isinstance(gc, list):
                    return gc, meta

    chains = data.get("greedy_chains")
    if isinstance(chains, list):
        return chains, meta
    if isinstance(chains, dict):
        if arm is None:
            if len(chains) == 1:
                arm = next(iter(chains.keys()))
            else:
                raise ValueError(
                    f"Multi-arm snapshot requires arm selector; available: {sorted(chains.keys())}"
                )
        if arm not in chains:
            raise KeyError(f"Arm {arm!r} not found in greedy_chains: {sorted(chains.keys())}")
        meta["arm"] = arm
        entry = chains[arm]
        if isinstance(entry, dict) and "sequences" in entry:
            return entry["sequences"], meta
        if isinstance(entry, list):
            return entry, meta

    if "greedy_records" in data and isinstance(data["greedy_records"], list):
        return data["greedy_records"], meta

    raise ValueError("Snapshot does not contain 'greedy_chains' or 'greedy_records'")


def load_paired_from_two_snapshots(
    rollout_path: str | Path,
    trainer_path: str | Path,
    *,
    rollout_arm: str | None = None,
    trainer_arm: str | None = None,
    matched_prefix_only: bool = True,
) -> tuple[list[RolloutTrainerSequence], dict[str, Any]]:
    """Pair token logprobs from two separate silicon/precision snapshot files.

    When comparing two independent greedy trajectories, `matched_prefix_only=True`
    restricts each sequence to the shared prefix where identical tokens were scored
    (including the first divergence step t_div when the previous context matched),
    preventing invalid logprob comparisons across diverged token histories.
    """
    data_r = json.loads(Path(rollout_path).read_text(encoding="utf-8"))
    data_t = json.loads(Path(trainer_path).read_text(encoding="utf-8"))
    recs_r, meta_r = _extract_greedy_records_from_snapshot(data_r, rollout_arm)
    recs_t, meta_t = _extract_greedy_records_from_snapshot(data_t, trainer_arm)

    map_t = {str(r["prompt_id"]): r for r in recs_t}
    paired: list[RolloutTrainerSequence] = []
    skipped_suffix_tokens = 0
    total_aligned_tokens = 0

    for rec_r in recs_r:
        pid = str(rec_r["prompt_id"])
        if pid not in map_t:
            continue
        rec_t = map_t[pid]
        lp_r = list(rec_r["token_logprobs"])
        lp_t = list(rec_t["token_logprobs"])
        ids_r = rec_r.get("token_ids")
        ids_t = rec_t.get("token_ids")
        margins_r = rec_r.get("top2_margins", rec_r.get("margins_nats"))
        n_common = min(len(lp_r), len(lp_t))

        if matched_prefix_only and ids_r is not None and ids_t is not None:
            # Keep only steps where the generated token is identical so both sides
            # scored the exact same action a_t given the exact same context prefix.
            keep_len = 0
            for t in range(n_common):
                if int(ids_r[t]) != int(ids_t[t]):
                    break
                keep_len += 1
            skipped_suffix_tokens += n_common - keep_len
            n_use = keep_len
        else:
            n_use = n_common

        if n_use == 0:
            continue
        total_aligned_tokens += n_use
        paired.append(
            RolloutTrainerSequence(
                prompt_id=pid,
                rollout_logprobs=tuple(float(v) for v in lp_r[:n_use]),
                trainer_logprobs=tuple(float(v) for v in lp_t[:n_use]),
                top2_margins=(
                    tuple(float(v) for v in margins_r[:n_use])
                    if margins_r is not None
                    else None
                ),
                token_ids=(
                    tuple(int(v) for v in ids_r[:n_use]) if ids_r is not None else None
                ),
            )
        )

    if not paired:
        raise ValueError(
            "No aligned token prefixes found between rollout and trainer snapshots."
        )

    meta = {
        "rollout_path": str(rollout_path),
        "trainer_path": str(trainer_path),
        "rollout_meta": meta_r,
        "trainer_meta": meta_t,
        "matched_prefix_only": matched_prefix_only,
        "total_aligned_tokens": total_aligned_tokens,
        "diverged_suffix_tokens_skipped": skipped_suffix_tokens,
    }
    return paired, meta


# ---------------------------------------------------------------------------
# Synthetic Benchmark Generator (CI / Smoke Test)
# ---------------------------------------------------------------------------


def build_synthetic_rl_audit_sequences(
    *,
    n_sequences: int = 64,
    seq_len: int = 64,
    seed: int = 2026,
) -> list[RolloutTrainerSequence]:
    """Generate realistic synthetic RLVR rollout-vs-trainer pairs where drift spikes on near-ties."""
    rng = np.random.default_rng(seed)
    out: list[RolloutTrainerSequence] = []
    for i in range(n_sequences):
        # 8% near-tie tokens (< 0.1 nats), 92% comfortable margin tokens
        is_near = rng.random(seq_len) < 0.08
        margins = np.where(
            is_near,
            rng.uniform(0.002, 0.095, size=seq_len),
            rng.uniform(0.15, 4.50, size=seq_len),
        )
        # Base rollout logprobs derived from realistic softmax probabilities
        p_top = 1.0 / (1.0 + np.exp(-margins))
        rollout_lp = np.log(np.clip(p_top, 1e-6, 1.0))
        # Numerical drift concentrates sharply on near-tie tokens
        drift = np.where(
            is_near,
            rng.normal(0.0, 0.14, size=seq_len),
            rng.normal(0.0, 0.0025, size=seq_len),
        )
        trainer_lp = np.minimum(rollout_lp + drift, -1e-7)
        out.append(
            RolloutTrainerSequence(
                prompt_id=f"synth_rl_{i:03d}",
                rollout_logprobs=tuple(float(v) for v in rollout_lp),
                trainer_logprobs=tuple(float(v) for v in trainer_lp),
                top2_margins=tuple(float(v) for v in margins),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Receipt Sealing & CLI Integration (`arithseal rl-audit`)
# ---------------------------------------------------------------------------


def seal_rl_audit_report(
    report: dict[str, Any],
    *,
    seed32: bytes | None = None,
) -> dict[str, Any]:
    """Seal an RL audit report with Ed25519 + RFC 6962 Merkle over per-sequence leaves."""
    leaves: list[dict[str, Any]] = [
        {
            "kind": "summary",
            "num_sequences": report["num_sequences"],
            "total_tokens": report["total_tokens"],
            "p99_logprob_drift": report["logprob_drift"]["abs_drift"]["p99"],
            "ess_over_n": report["importance_sampling"]["sequence_ess"]["ess_over_n"],
            "clip_rate_eps_0_1": report["clipping_distortion"]["eps_0.1"]["token_clip_rate"],
            "clip_rate_eps_0_2": report["clipping_distortion"]["eps_0.2"]["token_clip_rate"],
        }
    ]
    for item in report.get("per_sequence_summary", []):
        leaves.append(item)
    return seal_artifact(
        report,
        artifact_kind="rl_rollout_drift_audit",
        leaf_records=leaves,
        seed32=seed32,
    )


def _cmd_rl_audit(args: argparse.Namespace) -> int:
    tau_grid = tuple(float(x) for x in args.tau_grid.split(",") if x.strip())

    if args.synthetic:
        seqs = build_synthetic_rl_audit_sequences(
            n_sequences=args.synthetic_n,
            seq_len=args.synthetic_len,
            seed=args.seed,
        )
        meta: dict[str, Any] = {"mode": "synthetic_rl_audit", "seed": args.seed}
    elif args.paired:
        seqs, meta = load_paired_sequences(args.paired, pair_key=args.pair_key)
    elif args.rollout and args.trainer:
        seqs, meta = load_paired_from_two_snapshots(
            args.rollout,
            args.trainer,
            rollout_arm=args.rollout_arm,
            trainer_arm=args.trainer_arm,
            matched_prefix_only=not args.allow_diverged_suffix,
        )
    else:
        print(
            "ERROR: Specify --paired <file>, (--rollout <file> --trainer <file>), or --synthetic",
            file=sys.stderr,
        )
        return 2

    report = audit_rollout_trainer_drift(seqs, tau_grid=tau_grid, metadata=meta)

    # Optional gate enforcement if threshold flags are passed
    gate_failures: list[str] = []
    if args.max_is_clip_rate is not None:
        clip_obs = report["clipping_distortion"]["eps_0.1"]["token_clip_rate"]
        if clip_obs > args.max_is_clip_rate:
            gate_failures.append(
                f"clip_rate_eps_0.1={clip_obs:.6f} > {args.max_is_clip_rate:.6f}"
            )
    if args.min_ess_ratio is not None:
        ess_obs = report["importance_sampling"]["sequence_ess"]["ess_over_n"]
        if ess_obs < args.min_ess_ratio:
            gate_failures.append(f"ess_over_n={ess_obs:.6f} < {args.min_ess_ratio:.6f}")
    if args.max_p99_logprob_drift is not None:
        lp_obs = report["logprob_drift"]["abs_drift"]["p99"]
        if lp_obs > args.max_p99_logprob_drift:
            gate_failures.append(
                f"p99_logprob_drift={lp_obs:.6f} > {args.max_p99_logprob_drift:.6f}"
            )

    if (
        args.max_is_clip_rate is not None
        or args.min_ess_ratio is not None
        or args.max_p99_logprob_drift is not None
    ):
        report["gate_verdict"] = "QUARANTINED" if gate_failures else "PASS"
        report["gate_failures"] = gate_failures

    out_obj: dict[str, Any] = seal_rl_audit_report(report) if args.seal else report

    if args.output:
        out_path = write_sealed_receipt(args.output, out_obj)
        tag = "Sealed RL audit receipt" if args.seal else "RL audit report"
        extra = f" (merkle_root={out_obj['merkle_root_sha256']})" if args.seal else ""
        print(f"{tag} written to {out_path}{extra}")
    else:
        print(json.dumps(out_obj, indent=2))

    return 1 if gate_failures else 0


def register_rl_audit_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register `rl-audit` subcommand onto an existing ArithSeal CLI subparsers group."""
    p = subparsers.add_parser(
        "rl-audit",
        help="Audit RLVR/GRPO rollout-vs-trainer logprob drift, IS ratio collapse, and recalibration",
    )
    p.add_argument(
        "--paired",
        help="Path to paired JSON or JSONL file (or Colab snapshot with rl_rollout_pairs)",
    )
    p.add_argument(
        "--pair-key",
        help="Pair selector when --paired JSON contains multiple rl_rollout_pairs entries",
    )
    p.add_argument("--rollout", help="Path to rollout snapshot JSON (used with --trainer)")
    p.add_argument("--trainer", help="Path to trainer snapshot JSON (used with --rollout)")
    p.add_argument("--rollout-arm", help="Arm name inside multi-arm rollout snapshot")
    p.add_argument("--trainer-arm", help="Arm name inside multi-arm trainer snapshot")
    p.add_argument(
        "--allow-diverged-suffix",
        action="store_true",
        help="Do not truncate separate greedy snapshots at first token divergence",
    )
    p.add_argument(
        "--tau-grid",
        default="0.05,0.10,0.25,0.50",
        help="Comma-separated margin thresholds in nats for selective recalibration",
    )
    p.add_argument("--synthetic", action="store_true", help="Run fast synthetic RL drift audit")
    p.add_argument("--synthetic-n", type=int, default=64)
    p.add_argument("--synthetic-len", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-is-clip-rate", type=float, default=None)
    p.add_argument("--min-ess-ratio", type=float, default=None)
    p.add_argument("--max-p99-logprob-drift", type=float, default=None)
    p.add_argument(
        "--seal",
        action="store_true",
        help="Seal JSON output with Ed25519 + RFC 6962 Merkle receipt",
    )
    p.add_argument("-o", "--output", help="Path to write output JSON report or receipt")
    p.set_defaults(func=_cmd_rl_audit)
    return p


def audit_rl_horizon_sweep(
    sequences: Sequence[RolloutTrainerSequence],
    *,
    horizons: Sequence[int] = DEFAULT_HORIZON_GRID,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    clip_epsilons: Sequence[float] = DEFAULT_CLIP_EPSILONS,
) -> dict[str, Any]:
    """Measure RLVR / GRPO Kish ESS/N(L), IS ratio P99, and clip rates across rollout horizons L.

    Truncates each paired sequence at prefix length L (for every horizon L <= min sequence length)
    so the exact decay of effective sample size with reasoning length L is quantified directly.
    """
    if len(sequences) == 0:
        raise ValueError("At least one paired sequence is required for horizon sweep")
    min_len = min(len(s.rollout_logprobs) for s in sequences)
    valid_horizons = sorted({int(h) for h in horizons if 1 <= int(h) <= min_len})
    if not valid_horizons:
        valid_horizons = [min_len]

    by_horizon: dict[str, Any] = {}
    h_vals: list[float] = []
    ess_vals: list[float] = []

    for h in valid_horizons:
        sub_seqs = [
            RolloutTrainerSequence(
                prompt_id=s.prompt_id,
                rollout_logprobs=s.rollout_logprobs[:h],
                trainer_logprobs=s.trainer_logprobs[:h],
                top2_margins=s.top2_margins[:h] if s.top2_margins is not None else None,
                token_ids=s.token_ids[:h] if s.token_ids is not None else None,
                recalibrated_logprobs=(
                    s.recalibrated_logprobs[:h] if s.recalibrated_logprobs is not None else None
                ),
            )
            for s in sequences
        ]
        rep = audit_rollout_trainer_drift(
            sub_seqs,
            tau_grid=tau_grid,
            clip_epsilons=clip_epsilons,
        )
        ess_ratio = float(rep["importance_sampling"]["sequence_ess"]["ess_over_n"])
        by_horizon[str(h)] = {
            "horizon_tokens": h,
            "n_sequences": len(sub_seqs),
            "sequence_ess_over_n": ess_ratio,
            "token_ess_over_n": float(rep["importance_sampling"]["token_ess"]["ess_over_n"]),
            "p99_abs_logprob_drift": float(rep["logprob_drift"]["abs_drift"]["p99"]),
            "p99_seq_is_deviation": float(
                rep["importance_sampling"]["sequence_abs_deviation_from_1"]["p99"]
            ),
            "clip_rate_eps_0_1_seq": float(
                rep["clipping_distortion"]["eps_0.1"]["sequence_clip_rate"]
            ),
            "clip_rate_eps_0_2_seq": float(
                rep["clipping_distortion"]["eps_0.2"]["sequence_clip_rate"]
            ),
            "clip_rate_eps_0_2_tok": float(
                rep["clipping_distortion"]["eps_0.2"]["token_clip_rate"]
            ),
        }
        h_vals.append(float(h))
        ess_vals.append(max(ess_ratio, 1e-12))

    # Fit log(ESS/N) = slope * (L / 1000) + intercept to report decay rate per 1,000 rollout tokens
    ess_log_decay_per_1k: float | None = None
    if len(h_vals) >= 2:
        x_k = np.asarray(h_vals, dtype=np.float64) / 1000.0
        y_log = np.log(np.asarray(ess_vals, dtype=np.float64))
        slope, _ = np.polyfit(x_k, y_log, 1)
        ess_log_decay_per_1k = float(slope)

    return {
        "n_sequences": len(sequences),
        "min_sequence_length": min_len,
        "horizons_evaluated": valid_horizons,
        "ess_log_decay_per_1k_tokens": ess_log_decay_per_1k,
        "by_horizon": by_horizon,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arithseal-rl-audit",
        description="ArithSeal RLVR / GRPO Rollout-vs-Trainer Numerical Drift Auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_rl_audit_subparser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] not in ("rl-audit", "-h", "--help"):
        args_list = ["rl-audit", *args_list]
    parser = build_parser()
    args = parser.parse_args(args_list)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
