"""Tests for standalone tiny Transformer audit, CLI subcommands, and optional cached Qwen2.5-1.5B."""

from __future__ import annotations

import json

import pytest

from arithseal.audit import run_tiny_transformer_audit
from arithseal.cli import main as cli_main
from arithseal.mlx_qwen2 import find_local_qwen_snapshot
from arithseal.prompts import build_autoregressive_prompts, build_mc_prompts
from arithseal.receipts import load_and_verify_receipt


def test_prompt_suites_have_required_scale_and_uniqueness() -> None:
    mc = build_mc_prompts(256)
    assert len(mc) == 256
    assert len({p.prompt for p in mc}) == 256
    assert all(p.answer_letter in {"A", "B", "C", "D"} for p in mc)

    gen = build_autoregressive_prompts(64)
    assert len(gen) == 64
    assert len({g["prompt"] for g in gen}) == 64


def test_tiny_transformer_end_to_end_audit_and_flip_law() -> None:
    res = run_tiny_transformer_audit(n_prompts=1000, n_traj=24, traj_len=24, seed=2026)
    assert res["q32_invariance"]["zero_byte_associativity_verified"] is True
    assert res["fp4_pigeonhole"]["fp4_e2m1_2slice_pigeonhole_upper_bound"] == 225
    fit = res["theorem2_flip_law_vocab"]
    assert fit["num_points"] >= 4
    # Empirical exponent should lie close to Theorem 2's 0.50
    assert 0.38 <= fit["empirical_exponent_alpha"] <= 0.62
    assert fit["r2_log"] >= 0.95
    assert res["q32_vs_nonlinear_attribution"]["q32_int64_non_overflow_verified"] is True


def test_cli_probe_audit_gate_and_verify_receipt(tmp_path) -> None:
    probe_out = tmp_path / "probe.json"
    audit_out = tmp_path / "audit.json"
    gate_out = tmp_path / "gate.json"

    assert (
        cli_main(
            [
                "probe",
                "--k-values",
                "100,1000",
                "--no-datacenter",
                "-o",
                str(probe_out),
            ]
        )
        == 0
    )
    assert cli_main(["audit", "--synthetic", "-o", str(audit_out)]) == 0
    assert cli_main(["gate", "--synthetic", "-o", str(gate_out)]) == 0

    for p in (probe_out, audit_out, gate_out):
        assert cli_main(["verify-receipt", str(p)]) == 0
        runs = [load_and_verify_receipt(p) for _ in range(5)]
        assert runs[0].valid is True
        assert sorted(r.verify_ms for r in runs)[2] < 5.0

    # Mutate 1 byte in probe_out and verify CLI returns exit code 1
    data = json.loads(probe_out.read_text(encoding="utf-8"))
    data["payload"]["host"]["python_version"] += "x"
    tampered = tmp_path / "probe_tampered.json"
    tampered.write_text(json.dumps(data), encoding="utf-8")
    assert cli_main(["verify-receipt", str(tampered)]) == 1


@pytest.mark.skipif(
    find_local_qwen_snapshot("Qwen/Qwen2.5-1.5B") is None,
    reason="Local cached Qwen/Qwen2.5-1.5B not present (skipped on CI)",
)
def test_qwen25_cached_smoke_single_prompt() -> None:
    try:
        import mlx.core as _  # noqa: F401
        from tokenizers import Tokenizer
    except Exception:
        pytest.skip("mlx or tokenizers not available on this host")

    import numpy as np

    from arithseal.mlx_qwen2 import MLXQwen2Runner

    snap = find_local_qwen_snapshot("Qwen/Qwen2.5-1.5B")
    assert snap is not None
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    mc = build_mc_prompts(1)[0]
    ids = tok.encode(mc.prompt).ids
    runner = MLXQwen2Runner(snap, dtype="fp16")
    try:
        out = runner.forward_batch_last_token([ids], batch_size=1)["logits"]
        assert out.shape == (1, 151936)
        assert np.isfinite(out).all()
        # Capital of France is C) Paris -> token " C"
        c_id = tok.encode(" C").ids[-1]
        assert int(np.argmax(out[0])) == c_id
    finally:
        runner.close()
