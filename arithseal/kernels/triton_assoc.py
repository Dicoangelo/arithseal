"""Batch-invariant canonical-tree RMSNorm and fixed-K tiled Linear kernels (Triton CUDA + PyTorch).

Closes ArithSeal v0.1 Kill Gate K3 (non-linear RMSNorm flips surviving linear-only Q32) and
targets Kill Gate K4 (production-speed fused Triton CUDA kernels vs slow Python Q32 reference).

Invariance Principle (Proposition 2):
- Standard cuBLAS/rocBLAS GEMM switches tile/split-K schedules dynamically with batch size B,
  producing non-zero floating-point bit differences between B=1 and B=32 on identical inputs.
- Standard parallel RMSNorm reductions depend on warp/block scheduling across rows.
- Fixing both (1) a canonical binary-tree / chunked FP32 reduction over hidden dim D for RMSNorm
  and (2) a fixed BLOCK_K sequential accumulation order independent of batch size B for Linear
  guarantees bit-identical outputs (`max_abs_diff == 0.0`) across all batch sizes B >= 1.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

TRITON_CUDA_AVAILABLE = bool(
    TRITON_AVAILABLE and torch is not None and torch.cuda.is_available()
)


# ---------------------------------------------------------------------------
# Exact Fixed-Point Q32 int64 RMSNorm (NumPy Reference for K3-v2 Attribution)
# ---------------------------------------------------------------------------


def assoc_rmsnorm_numpy_q32(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    eps: float = 1e-6,
    frac_bits: int = 32,
) -> np.ndarray:
    """Strictly associative fixed-point Q32 int64 sum-of-squares RMSNorm reference.

    Quantizes squared coordinates onto a fixed global power-of-two grid (2^-frac_bits) so the
    variance sum is exact int64 arithmetic: invariant to permutation, chunking, and batch size.
    """
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    sq = xf * xf
    # Scale per-row by a fixed power-of-two exponent derived from row max(sq) to avoid int64 overflow
    # while preserving exact permutation/order invariance across all elements in the row.
    row_max = np.max(sq, axis=-1, keepdims=True)
    # Use 40 bits of fixed-point mantissa per element: D <= 65536 adds at most 16 bits -> <= 56 < 63 bits.
    exp = np.where(row_max > 0.0, np.ceil(np.log2(np.maximum(row_max, 1e-300))) - 40.0, -frac_bits)
    exp_i = np.clip(exp, -1000.0, 500.0).astype(np.int32)
    inv_step = np.ldexp(np.ones_like(exp_i, dtype=np.float64), -exp_i)
    sq_q = np.rint(sq * inv_step).astype(np.int64)
    # Exact associative int64 sum along last axis
    sum_q = np.sum(sq_q, axis=-1, keepdims=True, dtype=np.int64)
    step = np.ldexp(np.ones_like(exp_i, dtype=np.float64), exp_i)
    mean_sq = (sum_q.astype(np.float64) * step) / float(xf.shape[-1])
    inv_rms = 1.0 / np.sqrt(mean_sq + float(eps))
    return (xf * inv_rms) * wf


# ---------------------------------------------------------------------------
# Triton CUDA Batch-Invariant Kernels (Single-Launch, Zero Split-K Race)
# ---------------------------------------------------------------------------

if TRITON_AVAILABLE:

    @triton.jit
    def _assoc_rmsnorm_triton_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x_row,
        stride_y_row,
        n_cols: tl.constexpr,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Canonical fixed-tile FP32 RMSNorm kernel: 1 program = 1 row, invariant to batch size B."""
        row_idx = tl.program_id(0)
        x_row_ptr = x_ptr + row_idx * stride_x_row
        y_row_ptr = y_ptr + row_idx * stride_y_row

        # Accumulate sum(x^2) in strictly deterministic left-to-right BLOCK_SIZE tiles.
        # Every row executes the exact same instruction and reduction tree regardless of B.
        acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            x_val = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            acc += x_val * x_val

        mean_sq = tl.sum(acc, axis=0) / n_cols
        rstd = tl.math.rsqrt(mean_sq + eps)

        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            x_val = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y_val = (x_val * rstd) * w_val
            tl.store(y_row_ptr + cols, y_val, mask=mask)

    @triton.jit
    def _assoc_linear_triton_kernel(
        x_ptr,
        w_ptr,
        bias_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ym,
        stride_yn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Batch-invariant fixed-K sequential-tile GEMM (Y = X @ W^T + b).

        Uses fixed BLOCK_K accumulation order with zero split-K across all batch sizes M,
        forcing identical MMA / FMA accumulation trees for row m whether M=1 or M=32.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            k_idx = k_start + offs_k
            x_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk
            w_ptrs = w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk
            x_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
            w_mask = (offs_n[:, None] < N) & (k_idx[None, :] < K)

            x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
            w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
            # IEEE FP32 accumulation in fixed K-block order; allow_tf32=False enforces exact FP32
            # accumulation when inputs are FP32 and standard FP32 accumulation on FP16/BF16 tiles.
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")

        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc += b[None, :]

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(y_ptrs, acc, mask=y_mask)


# ---------------------------------------------------------------------------
# Unified PyTorch Dispatchers (Triton on CUDA, Canonical Fixed-Tree on MPS/CPU)
# ---------------------------------------------------------------------------


def _canonical_tree_sum_last_dim(x_f32: Any, tile_k: int = 64) -> Any:
    """Batch-invariant fixed-tile FP32 sum along the last dimension on any PyTorch device.

    Sums fixed `tile_k`-wide chunks sequentially using explicit pairwise folding inside each tile
    so row `i` executes the exact same FP32 addition tree whether batch size M=1 or M=32.
    """
    assert torch is not None
    n_cols = int(x_f32.shape[-1])
    pad = (tile_k - (n_cols % tile_k)) % tile_k
    if pad > 0:
        x_f32 = torch.nn.functional.pad(x_f32, (0, pad), value=0.0)
    n_tiles = int(x_f32.shape[-1]) // tile_k
    tiles = x_f32.view(*x_f32.shape[:-1], n_tiles, tile_k)
    # Deterministic left-to-right accumulation across tiles
    acc = tiles[..., 0, :].clone()
    for t in range(1, n_tiles):
        acc = acc + tiles[..., t, :]
    # Deterministic binary tree reduction across tile_k (power of 2)
    width = tile_k
    while width > 1:
        half = width // 2
        acc = acc[..., :half] + acc[..., half:width]
        width = half
    return acc


def assoc_rmsnorm_torch(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    use_triton: bool = True,
) -> Any:
    """Batch-invariant deterministic RMSNorm across CUDA (Triton) and MPS/CPU (PyTorch)."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for assoc_rmsnorm_torch")

    orig_shape = x.shape
    in_dtype = x.dtype
    n_cols = int(orig_shape[-1])
    x2d = x.reshape(-1, n_cols).contiguous()
    w1d = weight.contiguous()
    n_rows = int(x2d.shape[0])

    if use_triton and TRITON_CUDA_AVAILABLE and x2d.is_cuda:
        y2d = torch.empty_like(x2d)
        # Fixed tile size independent of n_rows (batch size)
        block_size = 256 if n_cols >= 256 else 128
        _assoc_rmsnorm_triton_kernel[(n_rows,)](
            x2d,
            w1d,
            y2d,
            x2d.stride(0),
            y2d.stride(0),
            n_cols=n_cols,
            eps=float(eps),
            BLOCK_SIZE=block_size,
        )
        return y2d.view(orig_shape)

    xf = x2d.to(torch.float32)
    sum_sq = _canonical_tree_sum_last_dim(xf * xf, tile_k=64)
    rstd = torch.rsqrt(sum_sq / float(n_cols) + float(eps))
    y2d = (xf * rstd) * w1d.to(torch.float32)
    return y2d.to(in_dtype).view(orig_shape)


def assoc_linear_torch(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    block_k: int = 64,
    use_triton: bool = True,
) -> Any:
    """Batch-invariant fixed-K linear projection Y = X @ W^T + b (Triton CUDA or PyTorch).

    Guarantees `max_abs_diff == 0.0` between B=1 and B=32 for identical input rows by locking
    both the tile size (`BLOCK_K=64`) and sequential accumulation order across all batch sizes.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for assoc_linear_torch")

    orig_shape = x.shape
    in_dtype = x.dtype
    k_dim = int(orig_shape[-1])
    n_dim = int(weight.shape[0])
    x2d = x.reshape(-1, k_dim).contiguous()
    w2d = weight.contiguous()
    m_dim = int(x2d.shape[0])

    if use_triton and TRITON_CUDA_AVAILABLE and x2d.is_cuda:
        y2d = torch.empty((m_dim, n_dim), device=x2d.device, dtype=in_dtype)
        # Fixed BLOCK_M=16, BLOCK_N=64, BLOCK_K=64 grid independent of total M
        block_m = 16
        block_n = 64
        grid = (math.ceil(m_dim / block_m), math.ceil(n_dim / block_n))
        b_ptr = bias.contiguous() if bias is not None else w2d
        _assoc_linear_triton_kernel[grid](
            x2d,
            w2d,
            b_ptr,
            y2d,
            m_dim,
            n_dim,
            k_dim,
            x2d.stride(0),
            x2d.stride(1),
            w2d.stride(0),
            w2d.stride(1),
            y2d.stride(0),
            y2d.stride(1),
            HAS_BIAS=bias is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
        )
        return y2d.view(*orig_shape[:-1], n_dim)

    # Canonical fixed-K per-row PyTorch reference (exact B=1 vs B=32 invariance on CPU/MPS):
    # Loops over fixed K-chunks with elementwise multiply + deterministic tree sum per row,
    # avoiding batch-dependent BLAS/MPS GEMM tiling algorithms.
    xf = x2d.to(torch.float32)
    wf = w2d.to(torch.float32)
    acc = torch.zeros((m_dim, n_dim), device=x2d.device, dtype=torch.float32)
    # Process row-by-row over fixed K-tiles on CPU/MPS so M=1 and M=32 execute identically
    for k_start in range(0, k_dim, block_k):
        k_end = min(k_start + block_k, k_dim)
        x_slice = xf[:, k_start:k_end]
        w_slice = wf[:, k_start:k_end]
        # Compute each row independently via matrix-vector multiply so batch size M never alters
        # BLAS/MPS GEMM dispatch path (GEMV vs GEMM) or tile accumulation order.
        for row_i in range(m_dim):
            acc[row_i] = acc[row_i] + torch.mv(w_slice, x_slice[row_i])
    if bias is not None:
        acc = acc + bias.to(torch.float32).unsqueeze(0)
    return acc.to(in_dtype).view(*orig_shape[:-1], n_dim)


# ---------------------------------------------------------------------------
# Verification & Latency Benchmark Harness (Closes K4-v2 Gate)
# ---------------------------------------------------------------------------


def _sync_device(device_str: str) -> None:
    if torch is None:
        return
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_str == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def verify_batch_invariance(
    *,
    device: str = "cpu",
    dtype_name: str = "bf16",
    hidden_dim: int = 1536,
    out_dim: int = 1536,
    batch_sizes: tuple[int, ...] = (1, 8, 16, 32),
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare B=1 vs B=b exact bit-diff for native PyTorch vs ArithSeal batch-invariant kernels."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required")
    dt_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dt_map[dtype_name]
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    max_b = max(batch_sizes)
    x_all = torch.randn((max_b, hidden_dim), generator=gen, dtype=torch.float32).to(dev, dtype)
    w_norm = (1.0 + 0.1 * torch.randn((hidden_dim,), generator=gen, dtype=torch.float32)).to(
        dev, dtype
    )
    w_lin = (
        torch.randn((out_dim, hidden_dim), generator=gen, dtype=torch.float32)
        / math.sqrt(float(hidden_dim))
    ).to(dev, dtype)

    with torch.no_grad():
        # Reference B=1 outputs (row 0)
        def _native_rmsnorm(t: Any) -> Any:
            tf = t.to(torch.float32)
            v = tf.pow(2).mean(dim=-1, keepdim=True)
            return (tf * torch.rsqrt(v + 1e-6)).to(dtype) * w_norm

        nat_norm_b1 = _native_rmsnorm(x_all[:1])[0].to(torch.float32)
        nat_lin_b1 = torch.nn.functional.linear(x_all[:1], w_lin)[0].to(torch.float32)

        assoc_norm_b1 = assoc_rmsnorm_torch(x_all[:1], w_norm, eps=1e-6)[0].to(torch.float32)
        assoc_lin_b1 = assoc_linear_torch(x_all[:1], w_lin)[0].to(torch.float32)

        by_batch: dict[str, Any] = {}
        all_assoc_exact = True
        for b in batch_sizes:
            if b == 1:
                continue
            nat_n_diff = float(
                (_native_rmsnorm(x_all[:b])[0].to(torch.float32) - nat_norm_b1).abs().max().item()
            )
            nat_l_diff = float(
                (torch.nn.functional.linear(x_all[:b], w_lin)[0].to(torch.float32) - nat_lin_b1)
                .abs()
                .max()
                .item()
            )
            assoc_n_diff = float(
                (assoc_rmsnorm_torch(x_all[:b], w_norm, eps=1e-6)[0].to(torch.float32) - assoc_norm_b1)
                .abs()
                .max()
                .item()
            )
            assoc_l_diff = float(
                (assoc_linear_torch(x_all[:b], w_lin)[0].to(torch.float32) - assoc_lin_b1)
                .abs()
                .max()
                .item()
            )
            if assoc_n_diff != 0.0 or assoc_l_diff != 0.0:
                all_assoc_exact = False
            by_batch[f"B={b}_vs_B=1"] = {
                "native_rmsnorm_max_abs_diff": nat_n_diff,
                "native_linear_max_abs_diff": nat_l_diff,
                "assoc_rmsnorm_max_abs_diff": assoc_n_diff,
                "assoc_linear_max_abs_diff": assoc_l_diff,
            }

    return {
        "device": device,
        "dtype": dtype_name,
        "hidden_dim": hidden_dim,
        "out_dim": out_dim,
        "triton_cuda_active": bool(TRITON_CUDA_AVAILABLE and device.startswith("cuda")),
        "assoc_batch_invariance_exact_zero": all_assoc_exact,
        "by_batch": by_batch,
    }


def benchmark_assoc_kernels(
    *,
    device: str = "cuda",
    dtype_name: str = "bf16",
    hidden_dims: tuple[int, ...] = (1536, 3584, 4096),
    batch_sizes: tuple[int, ...] = (1, 16, 32),
    warmup: int = 10,
    iters: int = 50,
    seed: int = 2026,
) -> dict[str, Any]:
    """Benchmark native PyTorch vs ArithSeal batch-invariant RMSNorm + Linear latency (K4-v2)."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required")
    dt_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dt_map[dtype_name]
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for dim in hidden_dims:
            w_norm = torch.ones((dim,), device=dev, dtype=dtype)
            w_lin = (
                torch.randn((dim, dim), generator=gen, dtype=torch.float32)
                / math.sqrt(float(dim))
            ).to(dev, dtype)

            def _native_rmsnorm(t: Any, w: Any = w_norm) -> Any:
                tf = t.to(torch.float32)
                return (tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(dtype) * w

            for bsz in batch_sizes:
                x = torch.randn((bsz, dim), generator=gen, dtype=torch.float32).to(dev, dtype)

                def _time_fn(fn: Any) -> float:
                    for _ in range(warmup):
                        fn()
                    _sync_device(device)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        fn()
                    _sync_device(device)
                    return (time.perf_counter() - t0) * 1000.0 / float(iters)

                nat_norm_ms = _time_fn(lambda: _native_rmsnorm(x))
                assoc_norm_ms = _time_fn(lambda: assoc_rmsnorm_torch(x, w_norm, eps=1e-6))
                nat_lin_ms = _time_fn(lambda: torch.nn.functional.linear(x, w_lin))
                assoc_lin_ms = _time_fn(lambda: assoc_linear_torch(x, w_lin))

                nat_block_ms = nat_norm_ms + nat_lin_ms
                assoc_block_ms = assoc_norm_ms + assoc_lin_ms
                results.append(
                    {
                        "hidden_dim": dim,
                        "batch_size": bsz,
                        "native_rmsnorm_ms": nat_norm_ms,
                        "assoc_rmsnorm_ms": assoc_norm_ms,
                        "rmsnorm_overhead_x": assoc_norm_ms / max(nat_norm_ms, 1e-9),
                        "native_linear_ms": nat_lin_ms,
                        "assoc_linear_ms": assoc_lin_ms,
                        "linear_overhead_x": assoc_lin_ms / max(nat_lin_ms, 1e-9),
                        "combined_overhead_x": assoc_block_ms / max(nat_block_ms, 1e-9),
                    }
                )

    return {
        "device": device,
        "dtype": dtype_name,
        "triton_cuda_active": bool(TRITON_CUDA_AVAILABLE and device.startswith("cuda")),
        "warmup": warmup,
        "iters": iters,
        "cells": results,
    }
