"""Batch-invariant associative RMSNorm and tiled Linear kernels for ArithSeal v0.2."""

from arithseal.kernels.triton_assoc import (
    TRITON_CUDA_AVAILABLE,
    assoc_linear_torch,
    assoc_rmsnorm_numpy_q32,
    assoc_rmsnorm_torch,
    benchmark_assoc_kernels,
    verify_batch_invariance,
)

__all__ = [
    "TRITON_CUDA_AVAILABLE",
    "assoc_linear_torch",
    "assoc_rmsnorm_numpy_q32",
    "assoc_rmsnorm_torch",
    "benchmark_assoc_kernels",
    "verify_batch_invariance",
]
