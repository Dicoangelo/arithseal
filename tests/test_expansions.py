"""Comprehensive unit tests for ArithSeal production expansions.

Covers:
  1. `rl_audit.py`: exact IS ratio math, PPO/GRPO clip distortion, Kish ESS collapse,
     near-tie concentration, margin-gated selective recalibration, snapshot/JSONL/live
     adapters, CLI, and Ed25519/Merkle receipt sealing + tamper rejection.
  2. `diff_gate.py`: Wilson 95% CI, green-benchmark illusion trap detection, symmetric
     cancellation ratio, P99 logprob drift, multi-step t_div, kappa_corr, live stdlib
     HTTP OpenAI-compatible endpoints (/v1/chat/completions and /v1/completions),
     CI pass (rc=0) / fail (rc=1), and Ed25519/Merkle receipt tamper rejection.
  3. `notebooks/arithseal_nvidia_vs_apple_colab.ipynb`: JSON schema validation,
     `ast.parse` on every Python code cell, exact 1-to-1 prompt suite identity with
     `arithseal.prompts`, and strict repository hygiene checks.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "arithseal_nvidia_vs_apple_colab.ipynb"

from arithseal import diff_gate, rl_audit  # noqa: E402
from arithseal.prompts import build_autoregressive_prompts, build_mc_prompts  # noqa: E402
from arithseal.receipts import load_and_verify_receipt, verify_receipt  # noqa: E402


# ---------------------------------------------------------------------------
# 1. RLVR / GRPO Rollout-vs-Trainer Numerical Drift Auditor (`rl_audit.py`)
# ---------------------------------------------------------------------------


def test_rl_audit_exact_is_ratio_clip_and_ess_math() -> None:
    # Construct two deterministic sequences with hand-verifiable logprob deltas:
    # Seq 0 deltas: [0.0, +0.25, -0.30] -> sum = -0.05
    #   r_t = [1.0, exp(0.25)=1.2840254..., exp(-0.30)=0.7408182...]
    #   |r_t - 1| = [0.0, 0.2840..., 0.2591...] -> 2 of 3 exceed eps=0.1 AND eps=0.2
    # Seq 1 deltas: [0.0, +0.12, +0.02] -> sum = +0.14
    #   r_t = [1.0, exp(0.12)=1.1274968..., exp(0.02)=1.0202013...]
    #   |r_t - 1| = [0.0, 0.1274..., 0.0202...] -> 1 of 3 exceeds eps=0.1, 0 exceed eps=0.2
    seq0 = rl_audit.RolloutTrainerSequence(
        prompt_id="p0",
        rollout_logprobs=(-1.0, -1.0, -1.0),
        trainer_logprobs=(-1.0, -0.75, -1.30),
        top2_margins=(2.0, 0.04, 0.08),
    )
    seq1 = rl_audit.RolloutTrainerSequence(
        prompt_id="p1",
        rollout_logprobs=(-0.5, -0.5, -0.5),
        trainer_logprobs=(-0.5, -0.38, -0.48),
        top2_margins=(1.5, 0.09, 1.2),
    )
    rep = rl_audit.audit_rollout_trainer_drift([seq0, seq1])

    assert rep["num_sequences"] == 2
    assert rep["total_tokens"] == 6

    # Check exact sequence products R_seq
    r_seq0 = math.exp(-0.05)
    r_seq1 = math.exp(0.14)
    assert math.isclose(rep["per_sequence_summary"][0]["seq_is_ratio"], r_seq0, rel_tol=1e-12)
    assert math.isclose(rep["per_sequence_summary"][1]["seq_is_ratio"], r_seq1, rel_tol=1e-12)

    # Check exact Kish ESS / N
    expected_ess = ((r_seq0 + r_seq1) ** 2) / (r_seq0**2 + r_seq1**2)
    assert math.isclose(
        rep["importance_sampling"]["sequence_ess"]["ess"], expected_ess, rel_tol=1e-12
    )
    assert math.isclose(
        rep["importance_sampling"]["sequence_ess"]["ess_over_n"], expected_ess / 2.0, rel_tol=1e-12
    )

    # Check exact PPO/GRPO clipping rates
    c01 = rep["clipping_distortion"]["eps_0.1"]
    c02 = rep["clipping_distortion"]["eps_0.2"]
    assert c01["token_clipped_count"] == 3
    assert math.isclose(c01["token_clip_rate"], 3.0 / 6.0, rel_tol=1e-12)
    assert c01["token_clipped_above_count"] == 2
    assert c01["token_clipped_below_count"] == 1
    assert c02["token_clipped_count"] == 2
    assert math.isclose(c02["token_clip_rate"], 2.0 / 6.0, rel_tol=1e-12)

    # Check near-tie concentration: all 3 extreme IS spikes (|r-1|>0.05) sit on Delta < 0.1 nats!
    nt = rep["near_tie_concentration"]
    assert nt["available"] is True
    assert nt["near_tie_token_count"] == 3
    assert nt["is_ratio_spikes"]["total_spikes"] == 3
    assert nt["is_ratio_spikes"]["spikes_in_near_tie"] == 3
    assert math.isclose(nt["is_ratio_spikes"]["share_of_spikes_in_near_tie"], 1.0, rel_tol=1e-12)

    # Check margin-gated recalibration recovery at tau=0.10: recomputing 3/6 tokens kills ALL clips!
    rec_010 = rep["margin_gated_recalibration"]["sweep"]["tau=0.10"]
    assert rec_010["recomputed_tokens"] == 3
    assert math.isclose(rec_010["recomputed_fraction"], 0.5, rel_tol=1e-12)
    assert rec_010["clip_rate_eps_0_1_after"] == 0.0
    assert rec_010["clip_rate_eps_0_2_after"] == 0.0
    assert math.isclose(rec_010["clip_reduction_eps_0_1"], 1.0, rel_tol=1e-12)
    assert rec_010["ess_over_n_after"] > rec_010["ess_over_n_before"]


def test_rl_audit_ess_collapse_and_recalibration_recovery() -> None:
    seqs = rl_audit.build_synthetic_rl_audit_sequences(n_sequences=64, seq_len=64, seed=2026)
    rep = rl_audit.audit_rollout_trainer_drift(seqs)

    # Near-tie tokens (<0.1 nats) are ~8% of tokens but hold almost all extreme IS spikes
    nt = rep["near_tie_concentration"]
    assert nt["near_tie_token_fraction"] < 0.15
    assert nt["is_ratio_spikes"]["share_of_spikes_in_near_tie"] > 0.90
    assert rep["importance_sampling"]["sequence_ess"]["ess_over_n"] < 0.95

    # Recalibration at tau=0.10 recomputes ~8% of tokens and eliminates >95% of clips & ESS loss
    s005 = rep["margin_gated_recalibration"]["sweep"]["tau=0.05"]
    s010 = rep["margin_gated_recalibration"]["sweep"]["tau=0.10"]
    s050 = rep["margin_gated_recalibration"]["sweep"]["tau=0.50"]
    assert s005["recomputed_fraction"] <= s010["recomputed_fraction"] <= s050["recomputed_fraction"]
    assert s010["recomputed_fraction"] < 0.15
    assert s010["clip_rate_eps_0_1_after"] == 0.0
    assert s010["clip_rate_eps_0_2_after"] == 0.0
    assert s010["p99_is_drift_reduction_fraction"] > 0.90
    assert s010["ess_over_n_after"] > 0.99
    assert s010["ess_gap_recovered_fraction"] > 0.95


def test_rl_audit_edge_cases_and_logspace_stability() -> None:
    # 1. Identical logprobs -> zero drift, ESS/N == 1.0, zero clipping
    zero_seq = rl_audit.RolloutTrainerSequence(
        prompt_id="exact_0",
        rollout_logprobs=(-0.2, -0.4, -0.1),
        trainer_logprobs=(-0.2, -0.4, -0.1),
    )
    rep_zero = rl_audit.audit_rollout_trainer_drift([zero_seq])
    assert rep_zero["logprob_drift"]["abs_drift"]["max"] == 0.0
    assert rep_zero["clipping_distortion"]["eps_0.1"]["token_clip_rate"] == 0.0
    assert math.isclose(rep_zero["importance_sampling"]["sequence_ess"]["ess_over_n"], 1.0)
    assert rep_zero["near_tie_concentration"]["available"] is False
    assert rep_zero["margin_gated_recalibration"]["available"] is False

    # 2. Extreme cumulative log-IS ratio (log R_seq = 1200) must NOT overflow Kish ESS
    big_seq_a = rl_audit.RolloutTrainerSequence(
        prompt_id="huge_a",
        rollout_logprobs=tuple([-15.0] * 100),
        trainer_logprobs=tuple([-3.0] * 100),
        top2_margins=tuple([0.05] * 100),
    )
    big_seq_b = rl_audit.RolloutTrainerSequence(
        prompt_id="huge_b",
        rollout_logprobs=tuple([-15.0] * 100),
        trainer_logprobs=tuple([-15.0] * 100),
        top2_margins=tuple([2.0] * 100),
    )
    rep_big = rl_audit.audit_rollout_trainer_drift([big_seq_a, big_seq_b])
    ess_val = rep_big["importance_sampling"]["sequence_ess"]["ess"]
    assert math.isfinite(ess_val)
    assert math.isclose(ess_val, 1.0, rel_tol=1e-9)

    # 3. Validation errors on mismatched lengths / empty sequences
    with pytest.raises(ValueError):
        rl_audit.RolloutTrainerSequence("bad", (-1.0,), (-1.0, -2.0))
    with pytest.raises(ValueError):
        rl_audit.audit_rollout_trainer_drift([])


def test_rl_audit_live_adapters_jsonl_colab_snapshot_and_cli_sealing(tmp_path: Path) -> None:
    # Live logit array adapter
    rng = np.random.default_rng(7)
    r_logits = rng.standard_normal((4, 16, 32)) * 2.0
    t_logits = r_logits + rng.normal(0.0, 0.05, size=r_logits.shape)
    live_rep = rl_audit.audit_live_logits_pair(r_logits, t_logits)
    assert live_rep["num_sequences"] == 4
    assert live_rep["total_tokens"] == 64
    assert live_rep["near_tie_concentration"]["available"] is True

    # Live callable pair adapter
    def _fn_r(toks):
        return np.tile(np.linspace(-2.0, 2.0, 16), (len(toks), 1))

    def _fn_t(toks):
        return _fn_r(toks) + 0.02

    cb_rep = rl_audit.audit_live_callable_pair([[1, 2, 3, 4], [5, 6, 7, 8]], _fn_r, _fn_t)
    assert cb_rep["num_sequences"] == 2
    assert cb_rep["total_tokens"] == 6

    # JSONL input file
    jsonl_path = tmp_path / "pairs.jsonl"
    jsonl_lines = [
        json.dumps(
            {
                "prompt_id": f"j_{i}",
                "rollout_logprobs": [-0.3, -0.5, -0.2],
                "trainer_logprobs": [-0.3, -0.7, -0.2],
                "top2_margins": [1.2, 0.04, 1.8],
            }
        )
        for i in range(4)
    ]
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    # CLI with --paired JSONL + --seal -> verify Ed25519 + RFC 6962 Merkle receipt & tamper reject
    sealed_path = tmp_path / "rl_sealed.json"
    rc = rl_audit.main(["rl-audit", "--paired", str(jsonl_path), "--seal", "-o", str(sealed_path)])
    assert rc == 0
    ver = load_and_verify_receipt(sealed_path)
    assert ver.valid is True
    assert ver.artifact_kind == "rl_rollout_drift_audit"
    assert ver.leaf_count == 5  # 1 summary leaf + 4 per-sequence leaves
    assert ver.verify_ms < 10.0

    # 1-byte tamper rejection
    raw_receipt = json.loads(sealed_path.read_text(encoding="utf-8"))
    tampered = copy.deepcopy(raw_receipt)
    tampered["payload"]["total_tokens"] += 1
    assert verify_receipt(tampered).valid is False

    # Threshold failure exit code 1
    rc_fail = rl_audit.main(
        [
            "rl-audit",
            "--paired",
            str(jsonl_path),
            "--max-is-clip-rate",
            "0.01",
            "-o",
            str(tmp_path / "rl_fail.json"),
        ]
    )
    assert rc_fail == 1

    # Two-snapshot alignment truncates diverged suffix cleanly
    snap_r = tmp_path / "snap_r.json"
    snap_t = tmp_path / "snap_t.json"
    snap_r.write_text(
        json.dumps(
            {
                "greedy_chains": {
                    "bf16": [
                        {
                            "prompt_id": "gen_000",
                            "token_ids": [10, 20, 30, 40],
                            "token_logprobs": [-0.1, -0.2, -0.5, -0.6],
                            "top2_margins": [2.0, 1.5, 0.05, 1.0],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    snap_t.write_text(
        json.dumps(
            {
                "greedy_chains": {
                    "fp32": [
                        {
                            "prompt_id": "gen_000",
                            "token_ids": [10, 20, 99, 40],
                            "token_logprobs": [-0.11, -0.21, -0.4, -0.1],
                            "top2_margins": [2.0, 1.5, 0.06, 1.0],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    paired_two, meta_two = rl_audit.load_paired_from_two_snapshots(
        snap_r, snap_t, rollout_arm="bf16", trainer_arm="fp32"
    )
    assert len(paired_two) == 1
    assert len(paired_two[0].rollout_logprobs) == 2  # truncated before token index 2 (30 != 99)
    assert meta_two["diverged_suffix_tokens_skipped"] == 2


# ---------------------------------------------------------------------------
# 2. Cross-Endpoint / Cross-Silicon / CI Migration Gate (`diff_gate.py`)
# ---------------------------------------------------------------------------


def test_wilson_ci_95_properties() -> None:
    # Zero flips out of 256 has non-zero upper bound z^2 / (n + z^2)
    w0 = diff_gate.wilson_ci_95(0, 256)
    z2 = diff_gate.WILSON_Z_95**2
    assert w0["rate"] == 0.0
    assert w0["ci_low"] == 0.0
    assert math.isclose(w0["ci_high"], z2 / (256.0 + z2), rel_tol=1e-12)

    # All flips
    wall = diff_gate.wilson_ci_95(50, 50)
    assert wall["rate"] == 1.0
    assert wall["ci_high"] == 1.0
    assert 0.90 < wall["ci_low"] < 1.0

    # Intermediate rate
    wmid = diff_gate.wilson_ci_95(10, 100)
    assert math.isclose(wmid["rate"], 0.10)
    assert 0.05 < wmid["ci_low"] < 0.10 < wmid["ci_high"] < 0.18


def test_diff_gate_green_benchmark_illusion_and_multistep_tdiv(tmp_path: Path) -> None:
    # Build 100 prompts where 10 flip 1->0 and 10 flip 0->1:
    # Headline |Delta Acc| == 0.0000, while F_corr == 0.2000 (100% symmetric cancellation!)
    ss_a = []
    ss_b = []
    for i in range(100):
        # Prompts 0..59: A is correct ("A"), Prompts 60..99: A is wrong ("B", truth "A")
        ans = "A"
        pred_a = "A" if i < 60 else "B"
        if i < 10:
            # 10 flips 1 -> 0 on near-tie margins
            pred_b = "B"
            margin_a = 0.03
            lp_a, lp_b = -0.70, -0.78
            c_a = {"A": -0.68, "B": -0.71, "C": -5.0, "D": -5.0}
            c_b = {"A": -0.72, "B": -0.67, "C": -5.0, "D": -5.0}
        elif 60 <= i < 70:
            # 10 flips 0 -> 1 on near-tie margins
            pred_b = "A"
            margin_a = 0.04
            lp_a, lp_b = -0.69, -0.75
            c_a = {"A": -0.72, "B": -0.68, "C": -5.0, "D": -5.0}
            c_b = {"A": -0.67, "B": -0.73, "C": -5.0, "D": -5.0}
        else:
            pred_b = pred_a
            margin_a = 2.5
            lp_a, lp_b = -0.05, -0.052
            c_a = {"A": -0.05, "B": -2.55, "C": -5.0, "D": -5.0} if pred_a == "A" else {"A": -2.55, "B": -0.05, "C": -5.0, "D": -5.0}
            c_b = dict(c_a)

        ss_a.append(
            {
                "prompt_id": f"curated_{i:03d}",
                "top_token_id": 362 if pred_a == "A" else 425,
                "top2_margin": margin_a,
                "top_logprob": lp_a,
                "choice_logprobs": c_a,
                "predicted_letter": pred_a,
                "answer_letter": ans,
                "correct": pred_a == ans,
            }
        )
        ss_b.append(
            {
                "prompt_id": f"curated_{i:03d}",
                "top_token_id": 362 if pred_b == "A" else 425,
                "top2_margin": margin_a,
                "top_logprob": lp_b,
                "choice_logprobs": c_b,
                "predicted_letter": pred_b,
                "answer_letter": ans,
                "correct": pred_b == ans,
            }
        )

    # Multi-step greedy chains: 4 sequences, 2 diverge at steps 2 and 10
    gc_a = [
        {"prompt_id": "gen_000", "token_ids": [1, 2, 3, 4, 5], "token_logprobs": [-0.1] * 5, "top2_margins": [2.0, 2.0, 0.04, 2.0, 2.0]},
        {"prompt_id": "gen_001", "token_ids": [1, 2, 3, 4, 5], "token_logprobs": [-0.1] * 5, "top2_margins": [2.0] * 5},
        {"prompt_id": "gen_002", "token_ids": list(range(12)), "token_logprobs": [-0.1] * 12, "top2_margins": [2.0] * 10 + [0.07, 2.0]},
        {"prompt_id": "gen_003", "token_ids": [7, 8, 9], "token_logprobs": [-0.1] * 3, "top2_margins": [3.0] * 3},
    ]
    gc_b = [
        {"prompt_id": "gen_000", "token_ids": [1, 2, 99, 4, 5], "token_logprobs": [-0.105] * 5, "top2_margins": [2.0] * 5},
        {"prompt_id": "gen_001", "token_ids": [1, 2, 3, 4, 5], "token_logprobs": [-0.102] * 5, "top2_margins": [2.0] * 5},
        {"prompt_id": "gen_002", "token_ids": list(range(10)) + [999, 11], "token_logprobs": [-0.103] * 12, "top2_margins": [2.0] * 12},
        {"prompt_id": "gen_003", "token_ids": [7, 8, 9], "token_logprobs": [-0.101] * 3, "top2_margins": [3.0] * 3},
    ]

    # Save Snapshot A in Colab multi-arm layout and Snapshot B in arm-first layout
    path_a = tmp_path / "nvidia.json"
    path_b = tmp_path / "apple.json"
    path_a.write_text(
        json.dumps({"model_id": "Qwen/Qwen2.5-1.5B", "single_step": {"cuda_fp32": ss_a}, "greedy_chains": {"cuda_fp32": gc_a}}),
        encoding="utf-8",
    )
    path_b.write_text(
        json.dumps({"model_id": "Qwen/Qwen2.5-1.5B", "arms": {"mlx_bf16": {"single_step": ss_b, "greedy_chains": gc_b}}}),
        encoding="utf-8",
    )

    view_a = diff_gate.load_snapshot(path_a, arm="cuda_fp32")
    view_b = diff_gate.load_snapshot(path_b, arm="mlx_bf16")
    rep = diff_gate.diff_snapshots(view_a, view_b)

    ss = rep["single_step"]
    acc = ss["accuracy_and_illusion"]
    assert ss["n_aligned_prompts"] == 100
    assert math.isclose(ss["f_corr"], 0.20, rel_tol=1e-12)
    assert math.isclose(acc["acc_a"], 0.60, rel_tol=1e-12)
    assert math.isclose(acc["acc_b"], 0.60, rel_tol=1e-12)
    assert math.isclose(acc["abs_delta_acc"], 0.0, abs_tol=1e-12)
    assert acc["flip_1_to_0"] == 10
    assert acc["flip_0_to_1"] == 10
    assert math.isclose(acc["symmetric_cancellation_ratio"], 1.0, rel_tol=1e-12)
    assert math.isclose(acc["cancelled_flip_fraction"], 1.0, rel_tol=1e-12)
    assert math.isclose(acc["illusion_gap_f_corr_minus_abs_delta_acc"], 0.20, rel_tol=1e-12)
    assert acc["green_benchmark_trap_detected"] is True

    # Near-tie concentration & kappa_corr
    assert math.isclose(ss["near_tie_margin_analysis"]["share_flips_below_0_1_nats"], 1.0)
    assert ss["kl_summary"]["mean_kl_nats"] > 0.0
    assert ss["kl_summary"]["kappa_corr"] is not None and ss["kl_summary"]["kappa_corr"] > 0.0

    # Multi-step t_div stats
    ms = rep["multistep_greedy"]
    assert ms["available"] is True
    assert ms["diverged_sequences"] == 2
    assert math.isclose(ms["trajectory_divergence_rate"], 0.5)
    assert ms["t_div_distribution"]["min"] == 2
    assert ms["t_div_distribution"]["max"] == 10
    assert ms["t_div_distribution"]["buckets"]["steps_1_7"] == 1
    assert ms["t_div_distribution"]["buckets"]["steps_8_15"] == 1
    assert math.isclose(ms["share_splits_below_0_1_nats"], 1.0)

    # CI gate CLI: fail (rc=1) under tight thresholds, pass (rc=0) under permissive thresholds + seal
    fail_out = tmp_path / "ci_fail.json"
    rc_fail = diff_gate.main(
        [
            "ci-gate",
            "--snapshot-a",
            str(path_a),
            "--arm-a",
            "cuda_fp32",
            "--snapshot-b",
            str(path_b),
            "--arm-b",
            "mlx_bf16",
            "--max-flip-rate",
            "0.05",
            "--max-p99-logprob-drift",
            "0.05",
            "--max-is-clip-rate",
            "0.05",
            "--seal",
            "-o",
            str(fail_out),
        ]
    )
    assert rc_fail == 1
    ver_fail = load_and_verify_receipt(fail_out)
    assert ver_fail.valid is True
    receipt_data = json.loads(fail_out.read_text(encoding="utf-8"))
    assert receipt_data["payload"]["ci_gate"]["verdict"] == "QUARANTINED"
    assert "single_step_f_corr" in receipt_data["payload"]["ci_gate"]["failed_checks"]

    # Tamper 1 byte in sealed CI receipt -> MUST reject!
    tampered = copy.deepcopy(receipt_data)
    tampered["payload"]["ci_gate"]["verdict"] = "PASS"
    assert verify_receipt(tampered).valid is False

    # Passing CI gate (rc=0)
    pass_out = tmp_path / "ci_pass.json"
    rc_pass = diff_gate.main(
        [
            "ci-gate",
            "--snapshot-a",
            str(path_a),
            "--arm-a",
            "cuda_fp32",
            "--snapshot-b",
            str(path_b),
            "--arm-b",
            "mlx_bf16",
            "--max-flip-rate",
            "0.25",
            "--max-p99-logprob-drift",
            "0.10",
            "--max-is-clip-rate",
            "0.10",
            "--seal",
            "-o",
            str(pass_out),
        ]
    )
    assert rc_pass == 0
    assert load_and_verify_receipt(pass_out).valid is True
    assert json.loads(pass_out.read_text(encoding="utf-8"))["payload"]["ci_gate"]["verdict"] == "PASS"


def _start_mock_openai_server(
    *,
    drift_mode: str,
    expected_api_key: str | None = None,
) -> tuple[ThreadingHTTPServer, str, threading.Thread]:
    """Spin up a lightweight local OpenAI-compatible mock HTTP server (chat + completions)."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if expected_api_key is not None:
                auth = self.headers.get("Authorization")
                if auth != f"Bearer {expected_api_key}":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"error":"unauthorized"}')
                    return

            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            max_toks = int(req.get("max_tokens", 1))
            if self.path.endswith("/chat/completions"):
                prompt_text = req["messages"][-1]["content"]
                is_chat = True
            else:
                prompt_text = req["prompt"]
                is_chat = False

            # Deterministic response driven by prompt text hash
            h = sum(ord(c) for c in prompt_text) % 4
            letters = (" A", " B", " C", " D")
            base_top = letters[h]
            alt_top = letters[(h + 1) % 4]

            if drift_mode == "ref":
                tok = base_top
                lp1, lp2 = -0.15, -2.00
                lp_drift = 0.0
            elif drift_mode == "tiny_pass":
                tok = base_top
                lp1, lp2 = -0.155, -2.00
                lp_drift = -0.005
            elif drift_mode == "heavy_fail":
                # Flip every 2nd single-step prompt and inject large logprob drift
                if max_toks == 1 and h % 2 == 0:
                    tok = alt_top
                    lp1, lp2 = -0.65, -0.72
                else:
                    tok = base_top
                    lp1, lp2 = -0.40, -1.80
                lp_drift = -0.25
            else:
                raise ValueError(drift_mode)

            if is_chat:
                content_steps = []
                for step_i in range(max_toks):
                    st_tok = tok if step_i == 0 else f" t{step_i}"
                    if drift_mode == "heavy_fail" and step_i == 2:
                        st_tok = " div"
                    st_lp = lp1 if step_i == 0 else (-0.10 + lp_drift)
                    content_steps.append(
                        {
                            "token": st_tok,
                            "logprob": st_lp,
                            "top_logprobs": [
                                {"token": st_tok, "logprob": st_lp},
                                {"token": alt_top, "logprob": lp2},
                                {"token": " X", "logprob": -5.0},
                                {"token": " Y", "logprob": -6.0},
                                {"token": " Z", "logprob": -7.0},
                            ],
                        }
                    )
                resp_obj = {
                    "id": "mock-chat",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(s["token"] for s in content_steps)},
                            "logprobs": {"content": content_steps},
                        }
                    ],
                }
            else:
                tokens = [tok if s == 0 else f" t{s}" for s in range(max_toks)]
                token_lps = [lp1 if s == 0 else (-0.10 + lp_drift) for s in range(max_toks)]
                top_lps = [{t: lp_v, alt_top: lp2, " X": -5.0} for t, lp_v in zip(tokens, token_lps)]
                resp_obj = {
                    "id": "mock-comp",
                    "object": "text_completion",
                    "choices": [
                        {
                            "index": 0,
                            "text": "".join(tokens),
                            "logprobs": {
                                "tokens": tokens,
                                "token_logprobs": token_lps,
                                "top_logprobs": top_lps,
                            },
                        }
                    ],
                }

            raw = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", thread


def test_diff_gate_live_openai_http_chat_and_completions_endpoints(tmp_path: Path) -> None:
    srv_a, url_a, _ = _start_mock_openai_server(drift_mode="ref", expected_api_key="key-a")
    srv_pass, url_pass, _ = _start_mock_openai_server(drift_mode="tiny_pass", expected_api_key="key-b")
    srv_fail, url_fail, _ = _start_mock_openai_server(drift_mode="heavy_fail", expected_api_key="key-c")
    try:
        # 1. Passing live /v1/chat/completions CI gate + saved snapshots + sealed receipt
        pass_receipt = tmp_path / "http_pass.json"
        snap_a_out = tmp_path / "saved_a.json"
        snap_b_out = tmp_path / "saved_b.json"
        rc_pass = diff_gate.main(
            [
                "ci-gate",
                "--endpoint-a",
                url_a,
                "--endpoint-b",
                url_pass,
                "--api-key-a",
                "key-a",
                "--api-key-b",
                "key-b",
                "--model-a",
                "qwen-ref",
                "--model-b",
                "qwen-cand",
                "--n-mc",
                "8",
                "--n-gen",
                "2",
                "--gen-tokens",
                "4",
                "--max-flip-rate",
                "0.01",
                "--max-p99-logprob-drift",
                "0.02",
                "--max-is-clip-rate",
                "0.01",
                "--save-snapshot-a",
                str(snap_a_out),
                "--save-snapshot-b",
                str(snap_b_out),
                "--seal",
                "-o",
                str(pass_receipt),
            ]
        )
        assert rc_pass == 0
        assert snap_a_out.exists() and snap_b_out.exists()
        ver = load_and_verify_receipt(pass_receipt)
        assert ver.valid is True
        assert ver.artifact_kind == "ci_migration_gate"

        # 2. Failing live /v1/chat/completions CI gate (flips + logprob drift + IS clip)
        fail_receipt = tmp_path / "http_fail.json"
        rc_fail = diff_gate.main(
            [
                "ci-gate",
                "--endpoint-a",
                f"{url_a}/chat/completions",
                "--endpoint-b",
                f"{url_fail}/chat/completions",
                "--api-key-a",
                "key-a",
                "--api-key-b",
                "key-c",
                "--model-a",
                "qwen-ref",
                "--model-b",
                "qwen-drifted",
                "--n-mc",
                "8",
                "--n-gen",
                "2",
                "--gen-tokens",
                "4",
                "--max-flip-rate",
                "0.05",
                "--max-p99-logprob-drift",
                "0.05",
                "--max-is-clip-rate",
                "0.05",
                "--seal",
                "-o",
                str(fail_receipt),
            ]
        )
        assert rc_fail == 1
        fail_data = json.loads(fail_receipt.read_text(encoding="utf-8"))
        assert fail_data["payload"]["ci_gate"]["verdict"] == "QUARANTINED"
        assert fail_data["payload"]["multistep_greedy"]["diverged_sequences"] == 2
        assert fail_data["payload"]["multistep_greedy"]["t_div_distribution"]["min"] == 2

        # 3. Live /v1/completions legacy API style
        comp_out = tmp_path / "http_comp_diff.json"
        rc_comp = diff_gate.main(
            [
                "diff",
                "--endpoint-a",
                f"{url_a}/completions",
                "--endpoint-b",
                f"{url_pass}/completions",
                "--api-key-a",
                "key-a",
                "--api-key-b",
                "key-b",
                "--model-a",
                "qwen-ref",
                "--model-b",
                "qwen-cand",
                "--n-mc",
                "6",
                "-o",
                str(comp_out),
            ]
        )
        assert rc_comp == 0
        comp_data = json.loads(comp_out.read_text(encoding="utf-8"))
        assert comp_data["single_step"]["n_aligned_prompts"] == 6
        assert comp_data["single_step"]["f_corr"] == 0.0
    finally:
        srv_a.shutdown()
        srv_pass.shutdown()
        srv_fail.shutdown()
        srv_a.server_close()
        srv_pass.server_close()
        srv_fail.server_close()


# ---------------------------------------------------------------------------
# 3. Google Colab Notebook JSON, AST, Prompt Identity & Hygiene Tests
# ---------------------------------------------------------------------------


def test_colab_notebook_json_ast_and_prompt_identity() -> None:
    assert NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 6

    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        assert src.strip(), f"Code cell {idx} is empty"
        # Every code cell must be pure valid Python (zero IPython magic SyntaxErrors)
        ast.parse(src, filename=f"colab_cell_{idx}.py")

    # Execute Cell 3 in an isolated namespace and verify 1-to-1 prompt match with arithseal.prompts
    cell3_src = "".join(code_cells[2]["source"])
    ns: dict[str, Any] = {}
    exec(compile(cell3_src, "colab_cell_3.py", "exec"), ns)

    ref_mc = build_mc_prompts(256)
    nb_mc = ns["MC_PROMPTS"]
    assert len(nb_mc) == len(ref_mc) == 256
    for a, b in zip(ref_mc, nb_mc):
        assert (a.prompt_id, a.category, a.prompt, a.answer_letter) == (
            b.prompt_id,
            b.category,
            b.prompt,
            b.answer_letter,
        )

    ref_gen = build_autoregressive_prompts(64)
    nb_gen = ns["GEN_PROMPTS"]
    assert len(nb_gen) == len(ref_gen) == 64
    for a, b in zip(ref_gen, nb_gen):
        assert a == b

    # Verify key symbols & schema sections exist across notebook cells
    full_code = "\n".join("".join(c["source"]) for c in code_cells)
    for required_token in (
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-7B",
        "ogita_rump_oishi_dot2",
        "probe_horner_vs_estrin_cuda",
        "score_teacher_forced_logprobs",
        "nvidia_cuda_arithseal_snapshot.json",
        "rl_rollout_pairs",
        "single_step",
        "greedy_chains",
    ):
        assert required_token in full_code, f"Missing {required_token!r} in Colab notebook"


def test_colab_snapshot_schema_end_to_end_with_diff_gate_and_rl_audit(tmp_path: Path) -> None:
    """Verify Cell 6's exact snapshot JSON schema ingests cleanly into diff_gate and rl_audit."""
    colab_snap = {
        "schema": "arithseal.cross_silicon_snapshot.v1",
        "created_utc": "2026-12-26T00:00:00Z",
        "model_id": "Qwen/Qwen2.5-1.5B",
        "hardware": {"vendor": "nvidia_cuda", "gpu_name": "NVIDIA L4"},
        "single_step": {
            "cuda_fp32": [
                {
                    "prompt_id": "curated_000",
                    "top_token_id": 356,
                    "top2_margin": 1.8,
                    "top_logprob": -0.12,
                    "choice_logprobs": {"A": -4.0, "B": -2.0, "C": -0.12, "D": -5.0},
                    "predicted_letter": "C",
                    "answer_letter": "C",
                    "correct": True,
                },
                {
                    "prompt_id": "curated_001",
                    "top_token_id": 425,
                    "top2_margin": 0.04,
                    "top_logprob": -0.68,
                    "choice_logprobs": {"A": -0.72, "B": -0.68, "C": -4.0, "D": -5.0},
                    "predicted_letter": "B",
                    "answer_letter": "B",
                    "correct": True,
                },
            ],
            "cuda_bf16": [
                {
                    "prompt_id": "curated_000",
                    "top_token_id": 356,
                    "top2_margin": 1.79,
                    "top_logprob": -0.125,
                    "choice_logprobs": {"A": -4.0, "B": -2.0, "C": -0.125, "D": -5.0},
                    "predicted_letter": "C",
                    "answer_letter": "C",
                    "correct": True,
                },
                {
                    "prompt_id": "curated_001",
                    "top_token_id": 362,
                    "top2_margin": 0.03,
                    "top_logprob": -0.67,
                    "choice_logprobs": {"A": -0.67, "B": -0.70, "C": -4.0, "D": -5.0},
                    "predicted_letter": "A",
                    "answer_letter": "B",
                    "correct": False,
                },
            ],
        },
        "greedy_chains": {
            "cuda_fp32": [
                {
                    "prompt_id": "gen_000",
                    "token_ids": [10, 20, 30, 40],
                    "token_logprobs": [-0.10, -0.20, -0.65, -0.15],
                    "top2_margins": [2.2, 1.5, 0.03, 1.9],
                }
            ],
            "cuda_bf16": [
                {
                    "prompt_id": "gen_000",
                    "token_ids": [10, 20, 31, 55],
                    "token_logprobs": [-0.105, -0.205, -0.66, -0.30],
                    "top2_margins": [2.2, 1.5, 0.02, 1.2],
                }
            ],
        },
        "rl_rollout_pairs": {
            "cuda_bf16_rollout_vs_cuda_fp32_trainer": {
                "rollout_arm": "cuda_bf16",
                "trainer_arm": "cuda_fp32",
                "sequences": [
                    {
                        "prompt_id": "gen_000",
                        "token_ids": [10, 20, 31, 55],
                        "rollout_logprobs": [-0.105, -0.205, -0.66, -0.30],
                        "trainer_logprobs": [-0.10, -0.20, -0.92, -0.305],
                        "top2_margins": [2.2, 1.5, 0.02, 1.2],
                    }
                ],
            }
        },
    }
    snap_path = tmp_path / "nvidia_cuda_arithseal_snapshot.json"
    snap_path.write_text(json.dumps(colab_snap), encoding="utf-8")

    # 1. Diff cuda_fp32 vs cuda_bf16 from the same Colab snapshot
    diff_out = tmp_path / "colab_diff_sealed.json"
    rc_d = diff_gate.main(
        [
            "diff",
            "--snapshot-a",
            str(snap_path),
            "--arm-a",
            "cuda_fp32",
            "--snapshot-b",
            str(snap_path),
            "--arm-b",
            "cuda_bf16",
            "--seal",
            "-o",
            str(diff_out),
        ]
    )
    assert rc_d == 0
    assert load_and_verify_receipt(diff_out).valid is True
    diff_payload = json.loads(diff_out.read_text(encoding="utf-8"))["payload"]
    assert math.isclose(diff_payload["single_step"]["f_corr"], 0.5)
    assert diff_payload["multistep_greedy"]["t_div_distribution"]["min"] == 2

    # 2. RL audit directly from Colab snapshot's rl_rollout_pairs
    rl_out = tmp_path / "colab_rl_sealed.json"
    rc_r = rl_audit.main(
        [
            "rl-audit",
            "--paired",
            str(snap_path),
            "--pair-key",
            "cuda_bf16_rollout_vs_cuda_fp32_trainer",
            "--seal",
            "-o",
            str(rl_out),
        ]
    )
    assert rc_r == 0
    assert load_and_verify_receipt(rl_out).valid is True
    rl_payload = json.loads(rl_out.read_text(encoding="utf-8"))["payload"]
    assert rl_payload["clipping_distortion"]["eps_0.2"]["token_clipped_count"] == 1
    assert rl_payload["margin_gated_recalibration"]["sweep"]["tau=0.05"]["clip_rate_eps_0_2_after"] == 0.0


def test_strict_hygiene_across_all_expansion_files() -> None:
    forbidden = [
        chr(0x2014),
        chr(0x2013),
        "EZ" + "RA",
        "Ad" + "ecco",
    ]
    files = [
        REPO_ROOT / "arithseal" / "rl_audit.py",
        REPO_ROOT / "arithseal" / "diff_gate.py",
        REPO_ROOT / "tests" / "test_expansions.py",
        NOTEBOOK_PATH,
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Forbidden token {bad!r} found in {path}"
