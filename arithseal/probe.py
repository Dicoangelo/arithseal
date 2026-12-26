"""Cross-silicon numerical fingerprinter and bit-accurate datacenter matrix-core simulators.

Covers:
1. Compensated FP64 reference (math.fsum + Ogita-Rump-Oishi Dot2).
2. Live local backends: Apple Accelerate AMX (NumPy FP32/FP64 GEMM),
   PyTorch Metal MPS (FP32, FP16, BF16), and Apple MLX Metal (FP32, FP16, BF16).
3. Bit-accurate datacenter matrix-core models (arXiv:2612.37941v1 Table II):
   NVIDIA B200 (k=16, n_eab=2, RZ), Intel PVC Max 1550 XMX (k=16, 2 interleaved chains,
   n_eab=4, RD), AMD MI300X (k=8, 31-bit RD then RNE).
4. Horner vs Estrin FP32 cubic divergence (arXiv:2612.38482v1 Section 2.1).
"""

from __future__ import annotations

import math
import platform
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Compensated FP64 Reference Arithmetic (Ogita-Rump-Oishi 2005 + math.fsum)
# ---------------------------------------------------------------------------


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Knuth error-free transformation: a + b = s + e in exact arithmetic."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_prod(a: float, b: float) -> tuple[float, float]:
    """Dekker/Veltkamp error-free product using IEEE-754 FMA when available."""
    p = a * b
    # math.fma is exact in Python 3.13+; fallback to Veltkamp splitting if absent
    if hasattr(math, "fma"):
        e = math.fma(a, b, -p)
        return p, e
    factor = float((1 << 27) + 1)
    ca = factor * a
    ah = ca - (ca - a)
    al = a - ah
    cb = factor * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def ogita_rump_oishi_dot2(x: np.ndarray, y: np.ndarray) -> float:
    """Compensated FP64 dot product (Ogita-Rump-Oishi Dot2) cross-checked with math.fsum.

    Uses vectorized TwoProd splitting plus compensated summation for speed on k <= 10^6.
    """
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    if xf.shape != yf.shape:
        raise ValueError(f"Vector shapes must match: {xf.shape} vs {yf.shape}")
    # Vectorized Veltkamp TwoProd gives exact product p + e for every element
    p = xf * yf
    factor = float((1 << 27) + 1)
    ca = factor * xf
    ah = ca - (ca - xf)
    al = xf - ah
    cb = factor * yf
    bh = cb - (cb - yf)
    bl = yf - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    # math.fsum uses exact Shewchuk adaptive floating-point expansion
    s_main = math.fsum(p.tolist())
    s_err = math.fsum(e.tolist())
    return s_main + s_err


def fsum_dot(x: np.ndarray, y: np.ndarray) -> float:
    """Exact math.fsum over FP64 elementwise products (exact when inputs are fp16/bf16)."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    return math.fsum((xf * yf).tolist())


# ---------------------------------------------------------------------------
# Bit-Accurate Datacenter Matrix-Core Simulators (arXiv:2612.37941v1 Table II)
# ---------------------------------------------------------------------------


def _cast_bf16_as_fp64(arr: np.ndarray) -> np.ndarray:
    """Round float32/float64 array to exact BF16 (RNE) and return exact float64 values."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # IEEE RNE rounding to top 16 bits of float32
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf_u32.view(np.float32).astype(np.float64)


def _round_fp32_rz(val: float) -> float:
    """Round a finite float64 scalar to FP32 with round-toward-zero (RZ)."""
    if val == 0.0:
        return 0.0
    sign = -1.0 if val < 0.0 else 1.0
    a = abs(val)
    _, exp = math.frexp(a)
    # Normal FP32 unbiased exponent is exp - 1; 23 fractional bits -> quantum 2**(exp - 24)
    shift = exp - 24
    if shift < -149:
        return 0.0
    q = math.ldexp(1.0, max(shift, -149))
    trunc = math.floor(a / q) * q
    return sign * float(np.float32(trunc))


def _round_fp32_rd(val: float, flush_subnormal: bool = False) -> float:
    """Round a finite float64 scalar to FP32 with round-toward-negative-infinity (RD)."""
    if val == 0.0:
        return 0.0
    a = abs(val)
    if flush_subnormal and a < float(2.0**-126):
        return 0.0 if val > 0.0 else -float(2.0**-126)
    _, exp = math.frexp(a)
    shift = max(exp - 24, -149)
    q = math.ldexp(1.0, shift)
    if val > 0.0:
        out = math.floor(val / q) * q
    else:
        out = -math.ceil((-val) / q) * q
    if flush_subnormal and abs(out) < float(2.0**-126):
        return 0.0
    return float(np.float32(out))


def simulate_nvidia_b200_dot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    input_fmt: str = "fp16",
    n_eab: int = 2,
    k_block: int = 16,
) -> float:
    """Bit-accurate NVIDIA B200 Tensor Core dot product (arXiv:2612.37941v1 Table II).

    Architecture: k=16 multi-term addition with early accumulator c, aligned to e_max
    with n_eab=2 extra alignment bits (25 fractional bits below 2**e_max), truncated
    toward zero (RZ), subnormals preserved.
    """
    if input_fmt == "fp16":
        xf = np.asarray(x, dtype=np.float16).astype(np.float64).ravel()
        yf = np.asarray(y, dtype=np.float16).astype(np.float64).ravel()
    elif input_fmt == "bf16":
        xf = _cast_bf16_as_fp64(x).ravel()
        yf = _cast_bf16_as_fp64(y).ravel()
    else:
        raise ValueError(f"Unsupported input_fmt: {input_fmt}")

    n = xf.size
    rem = n % k_block
    if rem:
        pad = k_block - rem
        xf = np.pad(xf, (0, pad))
        yf = np.pad(yf, (0, pad))

    # Products of fp16*fp16 (<=22 mantissa bits) or bf16*bf16 (<=16 bits) are exact in fp64
    prods = (xf * yf).reshape(-1, k_block)
    block_max_abs = np.max(np.abs(prods), axis=1).tolist()
    prods_list = prods.tolist()

    frac_bits = 23 + n_eab  # 25 bits below 2**e_max
    c = 0.0
    frexp = math.frexp
    ldexp = math.ldexp
    trunc = math.trunc

    for blk, bmax in zip(prods_list, block_max_abs):
        m = abs(c)
        if bmax > m:
            m = bmax
        if m == 0.0:
            continue
        _, exp = frexp(m)
        e_max = exp - 1
        # Fixed-point alignment quantum q = 2**(e_max - frac_bits)
        inv_q = ldexp(1.0, frac_bits - e_max)
        acc_i = trunc(c * inv_q)
        for p in blk:
            acc_i += trunc(p * inv_q)
        # Convert aligned sum back and round to fp32 via RZ
        c = _round_fp32_rz(ldexp(float(acc_i), e_max - frac_bits))

    return float(c)


def simulate_intel_pvc_xmx_dot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    input_fmt: str = "fp16",
    n_eab: int = 4,
    k_block: int = 16,
) -> float:
    """Bit-accurate Intel PVC Max 1550 XMX (dpas.8x8) dot product (arXiv:2612.37941v1 Table II).

    Architecture: k=16 split into two interleaved chains of pairs (Chain A starts from c,
    Chain B starts from 0). Each pair step aligns with n_eab=4 extra alignment bits
    (27 fractional bits), rounds aligned terms down (RD, toward -inf) without sticky bit,
    rounds each step to fp32, and joins both chains with one correctly rounded RNE add.
    BF16 subnormals and subnormal accumulator/results are flushed to zero; FP16 inputs kept.
    """
    if input_fmt == "fp16":
        xf = np.asarray(x, dtype=np.float16).astype(np.float64).ravel()
        yf = np.asarray(y, dtype=np.float16).astype(np.float64).ravel()
        flush_in = False
    elif input_fmt == "bf16":
        xf = _cast_bf16_as_fp64(x).ravel()
        yf = _cast_bf16_as_fp64(y).ravel()
        flush_in = True
    else:
        raise ValueError(f"Unsupported input_fmt: {input_fmt}")

    if flush_in:
        min_norm_f32 = float(2.0**-126)
        xf = np.where(np.abs(xf) < min_norm_f32, 0.0, xf)
        yf = np.where(np.abs(yf) < min_norm_f32, 0.0, yf)

    n = xf.size
    rem = n % k_block
    if rem:
        pad = k_block - rem
        xf = np.pad(xf, (0, pad))
        yf = np.pad(yf, (0, pad))

    prods = (xf * yf).reshape(-1, k_block)
    prods_list = prods.tolist()
    frac_bits = 23 + n_eab  # 27 fractional bits
    c = 0.0
    frexp = math.frexp
    ldexp = math.ldexp
    floor = math.floor

    def _pair_add_rd(acc: float, p0: float, p1: float) -> float:
        m = abs(acc)
        a0 = abs(p0)
        a1 = abs(p1)
        if a0 > m:
            m = a0
        if a1 > m:
            m = a1
        if m == 0.0:
            return 0.0
        _, exp = frexp(m)
        e_max = exp - 1
        inv_q = ldexp(1.0, frac_bits - e_max)
        # Round each aligned term toward -inf (RD / floor) at 23 + n_eab = 27 frac bits,
        # then round the step result to FP32 via RNE (flushing subnormals to zero).
        s_i = floor(acc * inv_q) + floor(p0 * inv_q) + floor(p1 * inv_q)
        val = float(np.float32(ldexp(float(s_i), e_max - frac_bits)))
        return 0.0 if abs(val) < float(2.0**-126) else val

    for blk in prods_list:
        # Interleaved chains of pairs: Chain A gets pairs (0,1), (4,5), (8,9), (12,13)
        # Chain B gets pairs (2,3), (6,7), (10,11), (14,15)
        chain_a = c
        chain_b = 0.0
        chain_a = _pair_add_rd(chain_a, blk[0], blk[1])
        chain_b = _pair_add_rd(chain_b, blk[2], blk[3])
        chain_a = _pair_add_rd(chain_a, blk[4], blk[5])
        chain_b = _pair_add_rd(chain_b, blk[6], blk[7])
        chain_a = _pair_add_rd(chain_a, blk[8], blk[9])
        chain_b = _pair_add_rd(chain_b, blk[10], blk[11])
        chain_a = _pair_add_rd(chain_a, blk[12], blk[13])
        chain_b = _pair_add_rd(chain_b, blk[14], blk[15])
        # Join both chains with one correctly rounded FP32 RNE addition
        joined = float(np.float32(np.float32(chain_a) + np.float32(chain_b)))
        c = 0.0 if abs(joined) < float(2.0**-126) else joined

    return float(c)


def simulate_amd_mi300x_dot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    input_fmt: str = "fp16",
    k_block: int = 8,
) -> float:
    """Bit-accurate AMD MI300X (CDNA 3) Matrix Core dot product (arXiv:2612.37941v1 Table II).

    Architecture: Multi-term addition of k=8 products first (RZ with n_eab=1) without
    normalization, then late accumulation of c rounded down (RD) to 31 fractional bits
    (1/256 of an fp32 ulp) followed by RNE to fp32. Subnormals preserved.
    """
    if input_fmt == "fp16":
        xf = np.asarray(x, dtype=np.float16).astype(np.float64).ravel()
        yf = np.asarray(y, dtype=np.float16).astype(np.float64).ravel()
    elif input_fmt == "bf16":
        xf = _cast_bf16_as_fp64(x).ravel()
        yf = _cast_bf16_as_fp64(y).ravel()
    else:
        raise ValueError(f"Unsupported input_fmt: {input_fmt}")

    n = xf.size
    rem = n % k_block
    if rem:
        pad = k_block - rem
        xf = np.pad(xf, (0, pad))
        yf = np.pad(yf, (0, pad))

    prods = (xf * yf).reshape(-1, k_block)
    block_max_abs = np.max(np.abs(prods), axis=1).tolist()
    prods_list = prods.tolist()

    c = 0.0
    frexp = math.frexp
    ldexp = math.ldexp
    trunc = math.trunc
    floor = math.floor

    for blk, bmax in zip(prods_list, block_max_abs):
        # Stage 1: k=8 multi-term sum aligned to local bmax with n_eab=1 (24 frac bits), RZ
        if bmax == 0.0:
            s_local = 0.0
        else:
            _, exp_l = frexp(bmax)
            e_l = exp_l - 1
            inv_ql = ldexp(1.0, 24 - e_l)
            acc_l = 0
            for p in blk:
                acc_l += trunc(p * inv_ql)
            s_local = ldexp(float(acc_l), e_l - 24)

        # Stage 2: Late accumulation of c aligned to max(|c|, |s_local|) with 31 frac bits RD, then RNE
        m = abs(c)
        as_l = abs(s_local)
        if as_l > m:
            m = as_l
        if m == 0.0:
            continue
        _, exp_c = frexp(m)
        e_c = exp_c - 1
        inv_qc = ldexp(1.0, 31 - e_c)
        tot_i = floor(c * inv_qc) + floor(s_local * inv_qc)
        c = float(np.float32(ldexp(float(tot_i), e_c - 31)))

    return float(c)


def horner_vs_estrin_cubic_audit() -> dict[str, Any]:
    """Reproduce exact FP32 cubic divergence from ENIGMA (arXiv:2612.38482v1 Section 2.1)."""
    # Case 1: (a, b, c, d) = (-2e8, 1e8, -1, 1) at x = 2
    a = np.float32(-2e8)
    b = np.float32(1e8)
    c = np.float32(-1.0)
    d = np.float32(1.0)
    x = np.float32(2.0)

    horner_1 = float(np.float32(np.float32(np.float32(d * x + c) * x + b) * x + a))
    estrin_1 = float(np.float32(np.float32(a + b * x) + np.float32(c + d * x) * np.float32(x * x)))
    exact_1 = float(-2e8 + 1e8 * 2.0 + (-1.0) * 4.0 + 1.0 * 8.0)

    # Case 2: M = 2**24 + 4, x = 1, (a, b, c, d) = (-M, 1, M, k) for k in {2, 4}
    m_val = np.float32(float((1 << 24) + 4))
    case2 = {}
    for k_int in (2, 4):
        a2 = np.float32(-m_val)
        b2 = np.float32(1.0)
        c2 = np.float32(m_val)
        d2 = np.float32(float(k_int))
        x2 = np.float32(1.0)
        h2 = float(np.float32(np.float32(np.float32(d2 * x2 + c2) * x2 + b2) * x2 + a2))
        e2 = float(
            np.float32(np.float32(a2 + b2 * x2) + np.float32(c2 + d2 * x2) * np.float32(x2 * x2))
        )
        ex2 = float(-(2**24 + 4) + 1 + (2**24 + 4) + k_int)
        case2[f"k={k_int}"] = {"horner_fp32": h2, "estrin_fp32": e2, "exact_fp64": ex2}

    return {
        "case1_catastrophic_cancellation": {
            "coeffs": [-2e8, 1e8, -1.0, 1.0],
            "x": 2.0,
            "horner_fp32": horner_1,
            "estrin_fp32": estrin_1,
            "exact_fp64": exact_1,
            "reproduces_0_vs_4": (horner_1 == 0.0 and estrin_1 == 4.0 and exact_1 == 4.0),
        },
        "case2_ulp_boundary": case2,
    }


def run_datacenter_simulators(
    k_values: tuple[int, ...] = (100, 1000, 10000, 100000, 1000000),
    input_fmt: str = "fp16",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run bit-accurate B200, Intel PVC XMX, and AMD MI300X simulators across k."""
    rng = np.random.default_rng(seed)
    max_k = max(k_values)
    raw_x = rng.uniform(0.0, 1.0, size=max_k)
    raw_y = rng.uniform(0.0, 1.0, size=max_k)

    if input_fmt == "fp16":
        x_q = raw_x.astype(np.float16).astype(np.float64)
        y_q = raw_y.astype(np.float16).astype(np.float64)
    else:
        x_q = _cast_bf16_as_fp64(raw_x)
        y_q = _cast_bf16_as_fp64(raw_y)

    results: dict[str, Any] = {
        "input_fmt": input_fmt,
        "seed": seed,
        "k_sweep": {},
    }
    for k in k_values:
        xk = x_q[:k]
        yk = y_q[:k]
        ref = ogita_rump_oishi_dot2(xk, yk)
        d_b200 = simulate_nvidia_b200_dot(xk, yk, input_fmt=input_fmt)
        d_xmx = simulate_intel_pvc_xmx_dot(xk, yk, input_fmt=input_fmt)
        d_mi300 = simulate_amd_mi300x_dot(xk, yk, input_fmt=input_fmt)

        results["k_sweep"][str(k)] = {
            "ref_compensated_fp64": ref,
            "nvidia_b200": {
                "value": d_b200,
                "signed_rel_err": (d_b200 - ref) / ref,
                "abs_rel_err": abs(d_b200 - ref) / ref,
            },
            "intel_pvc_xmx": {
                "value": d_xmx,
                "signed_rel_err": (d_xmx - ref) / ref,
                "abs_rel_err": abs(d_xmx - ref) / ref,
            },
            "amd_mi300x": {
                "value": d_mi300,
                "signed_rel_err": (d_mi300 - ref) / ref,
                "abs_rel_err": abs(d_mi300 - ref) / ref,
            },
        }

    top_k = str(max_k)
    e_b200 = results["k_sweep"][top_k]["nvidia_b200"]["abs_rel_err"]
    e_xmx = results["k_sweep"][top_k]["intel_pvc_xmx"]["abs_rel_err"]
    e_mi300 = results["k_sweep"][top_k]["amd_mi300x"]["abs_rel_err"]
    results["bias_hierarchy_at_max_k"] = {
        "max_k": max_k,
        "nvidia_b200_abs_rel_err": e_b200,
        "intel_pvc_xmx_abs_rel_err": e_xmx,
        "amd_mi300x_abs_rel_err": e_mi300,
        "b200_over_mi300x_ratio": (e_b200 / e_mi300) if e_mi300 > 0 else float("inf"),
        "b200_over_xmx_ratio": (e_b200 / e_xmx) if e_xmx > 0 else float("inf"),
        "hierarchy_verified": bool(e_b200 > e_xmx > e_mi300 and e_b200 > 1e-3 and e_mi300 < 5e-5),
    }
    return results


# ---------------------------------------------------------------------------
# Live Local Backend Adapters (Accelerate AMX, PyTorch MPS, Apple MLX)
# ---------------------------------------------------------------------------


def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


def _try_import_mlx():
    try:
        import mlx.core as mx  # type: ignore

        return mx
    except Exception:
        return None


def _backend_matmul(
    backend: str,
    dtype_name: str,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Execute matrix multiply A @ B on the requested backend/dtype, returning float64."""
    if backend == "numpy_amx":
        dt = np.float32 if dtype_name == "fp32" else np.float64
        out = np.asarray(a, dtype=dt) @ np.asarray(b, dtype=dt)
        return np.asarray(out, dtype=np.float64)

    if backend in ("torch_cpu", "torch_mps"):
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("torch not installed")
        dev = "mps" if backend == "torch_mps" else "cpu"
        dt_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        dt = dt_map[dtype_name]
        ta = torch.tensor(a, dtype=dt, device=dev)
        tb = torch.tensor(b, dtype=dt, device=dev)
        tc = torch.matmul(ta, tb)
        if dev == "mps":
            torch.mps.synchronize()
        return tc.detach().cpu().to(torch.float64).numpy()

    if backend == "mlx_metal":
        mx = _try_import_mlx()
        if mx is None:
            raise RuntimeError("mlx not installed")
        dt_map = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}
        dt = dt_map[dtype_name]
        ma = mx.array(a.astype(np.float32)).astype(dt)
        mb = mx.array(b.astype(np.float32)).astype(dt)
        mc = mx.matmul(ma, mb)
        mx.eval(mc)
        return np.asarray(mc.astype(mx.float32), dtype=np.float64)

    raise ValueError(f"Unknown backend: {backend}")


def _cast_to_backend_input_fp64(backend: str, dtype_name: str, arr: np.ndarray) -> np.ndarray:
    """Return exact FP64 values after casting arr to backend's input precision."""
    if dtype_name == "fp64":
        return np.asarray(arr, dtype=np.float64)
    if dtype_name == "fp32":
        return np.asarray(arr, dtype=np.float32).astype(np.float64)
    if dtype_name == "fp16":
        return np.asarray(arr, dtype=np.float16).astype(np.float64)
    if dtype_name == "bf16":
        return _cast_bf16_as_fp64(arr)
    raise ValueError(f"Unknown dtype_name: {dtype_name}")


def _probe_rounding_and_eab(backend: str, dtype_name: str) -> dict[str, Any]:
    """Probe effective accumulator width, rounding direction (RZ/RD/RNE), and n_eab.

    Uses targeted dot products x^T y = 1.0 + sum_{i=1}^m eps_i where m terms of
    magnitude 2**-(p + j) test whether extra alignment bits beyond p fractional bits
    carry into the final rounded output.
    """
    # Determine effective accumulator precision (FP32 = 23 frac bits, FP16 = 10, BF16 = 7)
    # Test: 1.0 + 2**-11 + 2**-11 == 1.0 + 2**-10 (in FP32/FP16 accum) vs 1.0 + 2**-15
    def _dot(vals_x: list[float], vals_y: list[float]) -> float:
        xa = np.array([vals_x], dtype=np.float64)
        ya = np.array(vals_y, dtype=np.float64).reshape(-1, 1)
        return float(_backend_matmul(backend, dtype_name, xa, ya)[0, 0])

    # Check if accumulator keeps FP32 precision (tests adding 2**-23 to 1.0 via 2**-12 * 2**-11)
    # Note: 2**-11 and 2**-12 are exact in FP16, BF16, and FP32!
    # Their product is 2**-23 (exact 1 ulp of FP32 at 1.0, zero in FP16/BF16 output if output cast!).
    # Because GEMM output is returned in dtype_name, for fp16/bf16 outputs we detect
    # internal FP32 accumulation by summing 2**13 copies of 2**-23 = 2**-10 (1 ulp of FP16 at 1.0)
    # or 2**16 copies of 2**-23 = 2**-7 (1 ulp of BF16 at 1.0)!
    out_ulp_exp = {"fp64": -52, "fp32": -23, "fp16": -10, "bf16": -7}[dtype_name]
    out_ulp = math.ldexp(1.0, out_ulp_exp)

    # Probe 1: Does internal accumulator exceed output precision?
    # Construct 1.0 + N * (2**-11 * 2**-11) where N * 2**-22 = 2 * out_ulp
    # In pure FP16 accum, 1.0 + 2**-22 == 1.0 so the sum stays 1.0.
    # In FP32 accum, 1.0 + 2**-22 accumulates cleanly and reaches 1.0 + 2*out_ulp!
    if dtype_name in ("fp16", "bf16"):
        term_exp = -14 if dtype_name == "fp16" else -12
        # Product = 2**(term_exp), exact in fp16/bf16 via factors 2**(term_exp//2)
        f_a = math.ldexp(1.0, term_exp // 2)
        f_b = math.ldexp(1.0, term_exp - (term_exp // 2))
        n_small = int(round((2.0 * out_ulp) / math.ldexp(1.0, term_exp)))
        vx = [1.0] + [f_a] * n_small
        vy = [1.0] + [f_b] * n_small
        res = _dot(vx, vy)
        internal_fp32_accum = abs(res - (1.0 + 2.0 * out_ulp)) < 0.25 * out_ulp
    else:
        internal_fp32_accum = True

    # Probe 2: Rounding direction (RNE vs RZ vs RD) on a single 2-term exact dot product
    # 1.0 + 0.75 * out_ulp = 1.0 + (1.5 * 2**a) * (2**b), avoiding sequential FMA cancellation
    half_exp = out_ulp_exp - 1
    ha = math.ldexp(1.0, half_exp // 2)
    hb = math.ldexp(1.0, half_exp - (half_exp // 2))
    pos_res = _dot([1.0, 1.5 * ha], [1.0, hb])
    neg_res = _dot([-1.0, -1.5 * ha], [1.0, hb])
    pos_rounded_up = pos_res > 1.0 + 0.5 * out_ulp
    neg_rounded_away = neg_res < -(1.0 + 0.5 * out_ulp)

    if pos_rounded_up and neg_rounded_away:
        # Check half-ulp tie-to-even: 1.0 + 0.5*ulp -> 1.0 (even), (1.0+ulp) + 0.5*ulp -> 1.0+2*ulp
        tie_even = _dot([1.0, ha], [1.0, hb])
        tie_odd = _dot([1.0 + out_ulp, ha], [1.0, hb])
        if tie_even == 1.0 and abs(tie_odd - (1.0 + 2.0 * out_ulp)) < 0.25 * out_ulp:
            rounding_mode = "RNE"
        else:
            rounding_mode = "RN_NON_EVEN"
    elif (not pos_rounded_up) and (not neg_rounded_away):
        rounding_mode = "RZ"
    elif (not pos_rounded_up) and neg_rounded_away:
        rounding_mode = "RD"
    else:
        rounding_mode = "RU"

    # Probe 3: Extra alignment bits n_eab beyond 23 fractional bits in FP32 accumulation
    # Put 1.0 first, then 2**(j+1) terms of size 2**-(23 + j) (sum = 2 * 2**-23 = 2*fp32_ulp).
    # For fp16/bf16 output, use scale so the carried result crosses 1 output ULP.
    # For fp32/fp64 output, probe j = 1..6 directly on 1.0 + 2**(j+1) * 2**-(23+j).
    n_eab_measured: int | str = "N/A"
    if dtype_name == "fp32":
        max_j_carried = 0
        for j in range(1, 9):
            count = 1 << (j + 1)
            # Factor 2**-(23+j) into two exact FP32 powers of two
            e_tot = -(23 + j)
            fa = math.ldexp(1.0, e_tot // 2)
            fb = math.ldexp(1.0, e_tot - (e_tot // 2))
            vx = [1.0] + [fa] * count
            vy = [1.0] + [fb] * count
            val = _dot(vx, vy)
            if val > 1.0:
                max_j_carried = j
            else:
                break
        # Note: FMA / tree-reduction accumulates small terms together before adding to 1.0,
        # which carries even at j=8 -> indicates tree/chunked FP32 FMA rather than fixed-width RZ!
        n_eab_measured = max_j_carried if max_j_carried < 8 else ">=8 (tree/FMA)"
    elif dtype_name in ("fp16", "bf16"):
        # Check if 64 terms of 2**-(23 + j) survive into internal FP32 accum when summed to 2*out_ulp
        # Use pairwise anchor test: [1.0, eps, 1.0, eps, ...] is impractical for huge counts;
        # report internal_fp32_accum directly plus sign of long-sum bias
        n_eab_measured = "internal_fp32_accum" if internal_fp32_accum else "0 (native_narrow_accum)"

    return {
        "internal_fp32_accum": internal_fp32_accum,
        "rounding_mode_probe": rounding_mode,
        "n_eab_probe": n_eab_measured,
        "pos_075ulp_rounded_up": pos_rounded_up,
        "neg_075ulp_rounded_away": neg_rounded_away,
    }


def _probe_subnormals(backend: str, dtype_name: str) -> dict[str, Any]:
    """Probe input and output subnormal preservation vs flush-to-zero."""
    if dtype_name == "fp64":
        sub = math.ldexp(1.0, -1040)
        scale = math.ldexp(1.0, 40)
    elif dtype_name == "fp32":
        sub = math.ldexp(1.0, -140)
        scale = math.ldexp(1.0, 20)
    elif dtype_name == "fp16":
        sub = math.ldexp(1.0, -20)
        scale = math.ldexp(1.0, 10)
    elif dtype_name == "bf16":
        sub = math.ldexp(1.0, -130)
        scale = math.ldexp(1.0, 10)
    else:
        raise ValueError(dtype_name)

    # Input subnormal multiplied by scale produces a normal result iff input wasn't flushed
    in_res = float(
        _backend_matmul(
            backend, dtype_name, np.array([[sub]], dtype=np.float64), np.array([[scale]])
        )[0, 0]
    )
    # Normal * normal producing a subnormal output checks output flush-to-zero
    out_res = float(
        _backend_matmul(
            backend, dtype_name, np.array([[sub]], dtype=np.float64), np.array([[1.0]])
        )[0, 0]
    )
    return {
        "flushes_input_subnormals": bool(in_res == 0.0),
        "flushes_output_subnormals": bool(out_res == 0.0),
        "probe_subnormal_input": sub,
        "scaled_result": in_res,
        "direct_result": out_res,
    }


def _probe_batch_non_associativity(
    backend: str,
    dtype_name: str,
    k_values: tuple[int, ...] = (1536, 4096),
    batch_sizes: tuple[int, ...] = (1, 4, 16, 32),
    out_dim: int = 512,
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure exact row-0 divergence across batch sizes B in {1, 4, 16, 32}."""
    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {}
    max_b = max(batch_sizes)

    for k in k_values:
        x_full = rng.standard_normal((max_b, k))
        w = rng.standard_normal((k, out_dim)) / math.sqrt(k)
        ref_row0 = _backend_matmul(backend, dtype_name, x_full[:1], w)[0]
        k_res: dict[str, Any] = {}
        for bsz in batch_sizes:
            if bsz == 1:
                continue
            y_b = _backend_matmul(backend, dtype_name, x_full[:bsz], w)[0]
            diff = np.abs(y_b - ref_row0)
            max_abs = float(np.max(diff))
            mean_abs = float(np.mean(diff))
            frac_diff = float(np.mean(y_b != ref_row0))
            k_res[f"B=1_vs_B={bsz}"] = {
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "fraction_elements_differ": frac_diff,
                "bit_identical": bool(frac_diff == 0.0),
            }
        report[f"k={k}"] = k_res
    return report


def _probe_long_dot_error(
    backend: str,
    dtype_name: str,
    k_values: tuple[int, ...] = (100, 1000, 10000, 100000, 1000000),
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure long non-negative dot-product relative error |eps| against compensated FP64 truth.

    Computes dot product on inputs already cast to the backend's dtype so |eps| isolates
    pure accumulation error (matching arXiv:2612.37941v1 Section VII).
    Also tests negative vector (-x)^T y to distinguish RZ vs RD vs RNE statistical bias.
    """
    rng = np.random.default_rng(seed)
    max_k = max(k_values)
    raw_x = rng.uniform(0.0, 1.0, size=max_k)
    raw_y = rng.uniform(0.0, 1.0, size=max_k)

    xq_all = _cast_to_backend_input_fp64(backend, dtype_name, raw_x)
    yq_all = _cast_to_backend_input_fp64(backend, dtype_name, raw_y)

    sweep: dict[str, Any] = {}
    for k in k_values:
        # For fp16 output (max finite 65504), unscaled Uniform[0,1) dot product exceeds 65504
        # at k >= 300,000 (E[x^T y] = k/4). Use exact power-of-two scaling 2**-2 on inputs
        # (product scale 2**-4, keeping E[sum] = 15,625 < 65,504 without altering mantissa bits)
        # while explicitly recording whether unscaled [0,1) overflows fp16 output.
        raw_overflowed = False
        scale_exp = 0
        if dtype_name == "fp16" and k >= 100000:
            val_raw = float(
                _backend_matmul(backend, dtype_name, xq_all[:k][None, :], yq_all[:k][:, None])[0, 0]
            )
            raw_overflowed = not math.isfinite(val_raw)
            if raw_overflowed:
                scale_exp = -2

        if scale_exp != 0:
            sc = math.ldexp(1.0, scale_exp)
            xk = _cast_to_backend_input_fp64(backend, dtype_name, xq_all[:k] * sc)
            yk = _cast_to_backend_input_fp64(backend, dtype_name, yq_all[:k] * sc)
        else:
            xk = xq_all[:k]
            yk = yq_all[:k]

        ref = ogita_rump_oishi_dot2(xk, yk)
        # Execute via backend matmul (1, k) @ (k, 1)
        val_pos = float(_backend_matmul(backend, dtype_name, xk[None, :], yk[:, None])[0, 0])
        val_neg = float(_backend_matmul(backend, dtype_name, (-xk)[None, :], yk[:, None])[0, 0])
        finite = math.isfinite(val_pos) and math.isfinite(val_neg) and ref != 0.0
        signed_pos = ((val_pos - ref) / ref) if finite else None
        signed_neg = ((val_neg - (-ref)) / ref) if finite else None
        sweep[str(k)] = {
            "ref_compensated_fp64": ref,
            "backend_value": val_pos if math.isfinite(val_pos) else None,
            "signed_rel_err": signed_pos,
            "abs_rel_err": abs(signed_pos) if signed_pos is not None else None,
            "neg_signed_rel_err": signed_neg,
            "input_pow2_scale_exp": scale_exp,
            "unscaled_fp16_output_overflowed": raw_overflowed,
        }
    return sweep


def run_silicon_probe(
    *,
    k_values: tuple[int, ...] = (100, 1000, 10000, 100000, 1000000),
    batch_k_values: tuple[int, ...] = (1536, 4096),
    include_datacenter_sims: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run full cross-silicon fingerprint probe on all available local backends + datacenter sims."""
    torch = _try_import_torch()
    mx = _try_import_mlx()

    targets: list[tuple[str, str]] = [
        ("numpy_amx", "fp64"),
        ("numpy_amx", "fp32"),
    ]
    if torch is not None:
        targets.append(("torch_cpu", "fp32"))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            targets.extend(
                [
                    ("torch_mps", "fp32"),
                    ("torch_mps", "fp16"),
                    ("torch_mps", "bf16"),
                ]
            )
    if mx is not None:
        targets.extend(
            [
                ("mlx_metal", "fp32"),
                ("mlx_metal", "fp16"),
                ("mlx_metal", "bf16"),
            ]
        )

    backend_results: dict[str, Any] = {}
    for backend, dtype_name in targets:
        key = f"{backend}_{dtype_name}"
        rounding = _probe_rounding_and_eab(backend, dtype_name)
        subnormals = _probe_subnormals(backend, dtype_name)
        batch_na = _probe_batch_non_associativity(
            backend, dtype_name, k_values=batch_k_values, seed=seed
        )
        long_dot = _probe_long_dot_error(backend, dtype_name, k_values=k_values, seed=seed)

        max_k_str = str(max(k_values))
        eps_max_k = long_dot[max_k_str]["abs_rel_err"]
        # Worst-case batch divergence across tested k and B
        worst_batch_diff = 0.0
        any_batch_non_assoc = False
        for k_entry in batch_na.values():
            for b_entry in k_entry.values():
                if b_entry["max_abs_diff"] > worst_batch_diff:
                    worst_batch_diff = b_entry["max_abs_diff"]
                if not b_entry["bit_identical"]:
                    any_batch_non_assoc = True

        backend_results[key] = {
            "backend": backend,
            "dtype": dtype_name,
            "rounding": rounding,
            "subnormals": subnormals,
            "batch_non_associativity": batch_na,
            "any_batch_non_associativity": any_batch_non_assoc,
            "worst_batch_max_abs_diff": worst_batch_diff,
            "long_dot_error": long_dot,
            "eps_hw_max_k": eps_max_k,
        }

    # Verify compensated FP64 reference self-consistency (Dot2 vs math.fsum)
    rng = np.random.default_rng(seed)
    ref_x = rng.uniform(0.0, 1.0, size=10000).astype(np.float16).astype(np.float64)
    ref_y = rng.uniform(0.0, 1.0, size=10000).astype(np.float16).astype(np.float64)
    d_oro = ogita_rump_oishi_dot2(ref_x, ref_y)
    d_fsum = fsum_dot(ref_x, ref_y)

    payload: dict[str, Any] = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_available": torch is not None,
            "mps_available": bool(
                torch is not None
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ),
            "mlx_available": mx is not None,
        },
        "compensated_fp64_reference": {
            "method": "Ogita-Rump-Oishi Dot2 + Shewchuk math.fsum",
            "self_check_k10000_abs_diff": abs(d_oro - d_fsum),
        },
        "local_backends": backend_results,
        "horner_vs_estrin_fp32": horner_vs_estrin_cubic_audit(),
    }
    if include_datacenter_sims:
        payload["datacenter_simulators_fp16"] = run_datacenter_simulators(
            k_values=k_values, input_fmt="fp16", seed=seed
        )
        payload["datacenter_simulators_bf16"] = run_datacenter_simulators(
            k_values=k_values, input_fmt="bf16", seed=seed
        )
    return payload
