"""Tests for Theorem 1 KL bounds, margin-gated escalation, canary checks, and Kill Criteria K1-K4."""

from __future__ import annotations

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


def test_theorem1_flip_kl_lower_bound_inequality_chain() -> None:
    """Verify KL(P0 || Pq) >= s*(ln 2 - H2(r)) >= (p1-p2)^2/(2*(p1+p2)) >= delta_p^2/2."""
    rng = np.random.default_rng(2026)
    for _ in range(100):
        z0 = rng.standard_normal(16) * 2.0
        b = theorem1_flip_kl_bound(z0)
        assert b["kl_min_exact"] >= b["kl_min_quad"] - 1e-12
        assert b["kl_min_quad"] >= b["kl_min_delta_p"] - 1e-12
        assert b["delta_nats"] >= 0.0

        # Construct a flipped distribution P_q that swaps top-1 and top-2 logits slightly
        top1 = int(b["top1_id"])
        top2 = int(b["top2_id"])
        zq = z0.copy()
        mid = 0.5 * (zq[top1] + zq[top2])
        zq[top1] = mid - 1e-4
        zq[top2] = mid + 1e-4
        kl_actual = float(kl_divergence_from_logits(z0[None, :], zq[None, :])[0])
        assert kl_actual >= b["kl_min_exact"] - 1e-9
        assert kl_actual >= b["kl_min_delta_p"] - 1e-9


def test_margin_gate_eliminates_near_tie_flips_at_low_escalation_rate() -> None:
    rng = np.random.default_rng(17)
    n, vocab = 500, 32
    # Realistic LLM logit spectrum: most prompts have wide margin, ~10% have near ties
    z_ref = rng.standard_normal((n, vocab)) * 2.5
    # Perturbation of sigma=0.05 nats flips near-tie prompts
    z_fast = z_ref + rng.standard_normal((n, vocab)) * 0.05
    z_esc = z_ref.copy()

    res = evaluate_single_step_margin_gate(
        z_ref,
        z_fast,
        z_esc,
        tau_grid=DEFAULT_TAU_GRID,
        fast_step_ms=10.0,
        escalate_step_ms=25.0,
    )
    assert res["raw_flips"] > 0
    # At tau=0.25, nearly all flips should be eliminated while escalating only a small fraction
    row_25 = res["tau_sweep"]["tau=0.25"]
    assert row_25["flip_elimination_rate"] >= 0.90
    assert row_25["escalation_rate"] <= 0.25
    assert row_25["wall_clock_overhead_ratio"] is not None
    assert row_25["wall_clock_overhead_ratio"] >= 1.0


def test_dual_call_canary_detects_nondeterministic_race() -> None:
    # Deterministic backend passes canary
    c_pass = run_dual_call_canary(lambda: np.array([1.0, 2.0, 0.5]), num_pairs=3)
    assert c_pass["status"] == "PASS_SAME_CHIP_REPEATABLE"
    assert c_pass["bit_identical_all_pairs"] is True

    # Racing backend fails canary immediately
    counter = {"n": 0}

    def _racy() -> np.ndarray:
        counter["n"] += 1
        return np.array([1.0, 2.0 + 1e-3 * counter["n"], 0.5])

    c_fail = run_dual_call_canary(_racy, num_pairs=2)
    assert c_fail["status"] == "RACE_DETECTED"
    assert c_fail["bit_identical_all_pairs"] is False


def test_rmsnorm_fp64_vs_lowp_and_softmax() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4, 128))
    w = np.ones(128, dtype=np.float64)
    y64 = rmsnorm_fp64(x, w)
    y16 = rmsnorm_lowp(x, w, dtype_name="fp16")
    ybf = rmsnorm_lowp(x, w, dtype_name="bf16")
    assert np.max(np.abs(y64 - y16)) < 1e-2
    assert np.max(np.abs(y64 - ybf)) < 5e-2
    p = softmax_fp64(y64)
    assert np.allclose(np.sum(p, axis=-1), 1.0, atol=1e-12)


def test_kill_criteria_evaluator_honest_verdicts() -> None:
    # Case where K1 triggers, K2 passes, K3 triggers, K4 triggers
    sweep = {
        "tau=0.05": {"escalation_rate": 0.04, "flip_elimination_rate": 0.70},
        "tau=0.10": {"escalation_rate": 0.08, "flip_elimination_rate": 0.92},
        "tau=0.25": {"escalation_rate": 0.16, "flip_elimination_rate": 0.98},
        "tau=0.50": {"escalation_rate": 0.30, "flip_elimination_rate": 1.00},
    }
    kc = evaluate_kill_criteria(
        k1_native_classification_flip_rate=0.002,
        k1_native_trajectory_div_rate=0.005,
        k2_single_step_sweep=sweep,
        k2_trajectory_sweep=None,
        k3_linear_q32_lowp_norm_flips=12,
        k3_linear_q32_fp64_norm_flips=2,
        k3_baseline_total_flips=20,
        k4_best_overhead_ratio=1.80,
        k4_best_flip_elimination_rate=0.92,
    )
    assert kc["K1"]["verdict"] == "TRIGGERED"
    assert kc["K2"]["verdict"] == "PASS"
    assert kc["K3"]["verdict"] == "TRIGGERED"
    assert kc["K4"]["verdict"] == "TRIGGERED"
    assert kc["K4"]["kernel_fusion_speedup_needed_for_1_35x"] > 2.0
