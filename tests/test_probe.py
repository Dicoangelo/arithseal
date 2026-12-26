"""Tests for silicon fingerprinter, datacenter simulators, and Horner vs Estrin divergence."""

from __future__ import annotations

import numpy as np

from arithseal.probe import (
    fsum_dot,
    horner_vs_estrin_cubic_audit,
    ogita_rump_oishi_dot2,
    run_datacenter_simulators,
    run_silicon_probe,
)


def test_compensated_fp64_dot2_matches_fsum() -> None:
    rng = np.random.default_rng(11)
    x = rng.uniform(0.0, 1.0, size=5000).astype(np.float16).astype(np.float64)
    y = rng.uniform(0.0, 1.0, size=5000).astype(np.float16).astype(np.float64)
    d2 = ogita_rump_oishi_dot2(x, y)
    df = fsum_dot(x, y)
    assert abs(d2 - df) < 1e-12


def test_horner_vs_estrin_fp32_cubic_0_vs_4() -> None:
    res = horner_vs_estrin_cubic_audit()
    c1 = res["case1_catastrophic_cancellation"]
    assert c1["horner_fp32"] == 0.0
    assert c1["estrin_fp32"] == 4.0
    assert c1["exact_fp64"] == 4.0
    assert c1["reproduces_0_vs_4"] is True
    assert res["case2_ulp_boundary"]["k=2"]["horner_fp32"] == 4.0
    assert res["case2_ulp_boundary"]["k=2"]["estrin_fp32"] == 2.0
    assert res["case2_ulp_boundary"]["k=4"]["horner_fp32"] == 4.0
    assert res["case2_ulp_boundary"]["k=4"]["estrin_fp32"] == 4.0


def test_datacenter_matrix_core_bias_hierarchy() -> None:
    # Fast k=100,000 verification in unit test (full 10^6 runs in benchmark CLI)
    res = run_datacenter_simulators(k_values=(1000, 100000), input_fmt="fp16", seed=2026)
    e_b200 = res["k_sweep"]["100000"]["nvidia_b200"]["abs_rel_err"]
    e_xmx = res["k_sweep"]["100000"]["intel_pvc_xmx"]["abs_rel_err"]
    e_mi300 = res["k_sweep"]["100000"]["amd_mi300x"]["abs_rel_err"]
    # Systematic downward bias hierarchy: B200 >> Intel PVC XMX >> AMD MI300X
    assert e_b200 > e_xmx > e_mi300
    assert res["k_sweep"]["100000"]["nvidia_b200"]["signed_rel_err"] < 0.0
    assert res["k_sweep"]["100000"]["intel_pvc_xmx"]["signed_rel_err"] < 0.0
    assert e_b200 / e_mi300 > 50.0


def test_local_silicon_probe_smoke() -> None:
    # Works on Ubuntu CI (NumPy only) as well as Apple Silicon (NumPy + MPS + MLX)
    report = run_silicon_probe(
        k_values=(100, 1000),
        batch_k_values=(256,),
        include_datacenter_sims=False,
        seed=42,
    )
    assert "numpy_amx_fp32" in report["local_backends"]
    assert "numpy_amx_fp64" in report["local_backends"]
    assert report["horner_vs_estrin_fp32"]["case1_catastrophic_cancellation"]["reproduces_0_vs_4"]
