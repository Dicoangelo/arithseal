"""Tests for hole-free Radix-16 INT4, H_128 FWHT, associative Q32, and FP4_E2M1 contrast."""

from __future__ import annotations

import numpy as np

from arithseal.quant import (
    fp4_e2m1_pigeonhole_audit,
    fwht_128,
    q32_linear,
    quantize_radix16,
    verify_q32_invariance,
)


def test_fwht_128_orthogonality_and_inner_product_preservation() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 256))
    y = rng.standard_normal((8, 256))
    hx = fwht_128(x)
    hy = fwht_128(y)

    # H_128 is involutive: H(H(x)) == x
    assert np.allclose(fwht_128(hx), x, atol=1e-12)
    # Inner product preservation: (Hx)^T (Hy) == x^T y
    orig_dots = np.sum(x * y, axis=-1)
    rot_dots = np.sum(hx * hy, axis=-1)
    assert np.allclose(orig_dots, rot_dots, atol=1e-11)


def test_radix16_bijection_and_zero_copy_slice_drop() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((4, 512))
    q_s2 = quantize_radix16(x, slices=2, rotate=True)
    assert q_s2.q0.min() >= -8 and q_s2.q0.max() <= 7
    assert q_s2.q1 is not None and q_s2.q1.min() >= 0 and q_s2.q1.max() <= 15

    # O(1) zero-copy slice drop shares q0 array buffer
    q_s1_drop = q_s2.drop_to_s1()
    assert q_s1_drop.q0 is q_s2.q0
    assert q_s1_drop.slices == 1
    assert q_s1_drop.midpoint_offset is True

    # S=2 reconstruction should be far sharper than S=1
    err_s2 = float(np.mean((x - q_s2.dequantize()) ** 2))
    err_s1 = float(np.mean((x - q_s1_drop.dequantize()) ** 2))
    assert err_s2 < err_s1 * 0.05


def test_q32_zero_byte_batch_tile_and_tp_invariance() -> None:
    res = verify_q32_invariance(k=1536, out_features=128, seed=123)
    assert res["int64_non_overflow_verified"] is True
    assert res["zero_byte_associativity_verified"] is True
    for key, val in res["checks"].items():
        assert val == 0 or val == 0.0, f"{key} was non-zero: {val}"


def test_q32_matches_python_exact_int_summation() -> None:
    """Verify BLAS FP64 per-block integer dot matches pure Python exact int bit-for-bit."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal((2, 256))
    w = rng.standard_normal((16, 256)) * 0.1
    qx = quantize_radix16(x, slices=2, rotate=True)
    qw = quantize_radix16(w, slices=2, rotate=True)

    y_q32, meta = q32_linear(qx, qw)
    assert meta["int64_non_overflow_verified"] is True

    # Pure Python arbitrary-precision integer reference
    xi, xe = qx.integer_planes_and_exponents()
    wi, we = qw.integer_planes_and_exponents()
    for b in range(2):
        for o in range(16):
            acc = 0
            for g in range(2):
                dot_g = sum(int(xi[b, g, i]) * int(wi[o, g, i]) for i in range(128))
                shift = int(xe[b, g]) + int(we[o, g]) + 32
                if shift >= 0:
                    acc += dot_g << shift
                else:
                    rs = -shift
                    if rs < 63:
                        acc += (dot_g >> rs) if dot_g >= 0 else -((-dot_g) >> rs)
            expected = float(acc) * (2.0**-32)
            assert y_q32[b, o] == expected


def test_fp4_e2m1_pigeonhole_obstruction_and_s2_advantage() -> None:
    audit = fp4_e2m1_pigeonhole_audit(seed=2026)
    assert audit["fp4_e2m1_1slice_unique_levels"] == 15
    assert audit["radix16_int4_1slice_unique_levels"] == 16
    assert audit["fp4_e2m1_2slice_pigeonhole_upper_bound"] == 225
    assert audit["fp4_e2m1_global_minimum_omitted_levels"] == 31
    assert audit["radix16_int4_2slice_bijective_256"] is True
    assert audit["fp4_e2m1_missing_int8_integers_under_radix16"] >= 77
    # At S=2, hole-free Radix-16 beats FP4_E2M1 cleanly on both Gaussian and channel outliers
    assert audit["sqnr_db_k4096_g128"]["gaussian"]["s2_radix16_advantage_db"] > 5.0
    assert audit["sqnr_db_k4096_g128"]["channel_outliers"]["s2_radix16_advantage_db"] > 5.0
