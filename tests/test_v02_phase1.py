"""Phase 1 unit tests for ArithSeal v0.2.0: batch-invariant kernels, K3-v2 4-arm attribution, RLVR horizon sweep."""

from __future__ import annotations

import numpy as np
import pytest

from arithseal.audit import run_layer_block_q32_vs_nonlinear_attribution
from arithseal.kernels.triton_assoc import (
    assoc_linear_torch,
    assoc_rmsnorm_numpy_q32,
    assoc_rmsnorm_torch,
    benchmark_assoc_kernels,
    verify_batch_invariance,
)
from arithseal.rl_audit import RolloutTrainerSequence, audit_rl_horizon_sweep

torch = pytest.importorskip("torch")


def test_assoc_rmsnorm_numpy_q32_permutation_invariant() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 2.5, size=(8, 256)).astype(np.float64)
    w = rng.uniform(0.5, 1.5, size=(256,)).astype(np.float64)
    perm = rng.permutation(256)

    y_ref = assoc_rmsnorm_numpy_q32(x, w, eps=1e-6)
    y_perm = assoc_rmsnorm_numpy_q32(x[:, perm], w[perm], eps=1e-6)
    inv_perm = np.argsort(perm)
    # Exact bit-identical variance across arbitrary column permutations
    np.testing.assert_array_equal(y_ref, y_perm[:, inv_perm])


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_torch_batch_invariance_exact_zero(dtype_name: str) -> None:
    report = verify_batch_invariance(
        device="cpu",
        dtype_name=dtype_name,
        hidden_dim=128,
        out_dim=64,
        batch_sizes=(1, 4, 16),
        seed=2026,
    )
    assert report["assoc_batch_invariance_exact_zero"] is True
    for _k, entry in report["by_batch"].items():
        assert entry["assoc_rmsnorm_max_abs_diff"] == 0.0
        assert entry["assoc_linear_max_abs_diff"] == 0.0


def test_assoc_rmsnorm_and_linear_numerical_accuracy() -> None:
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((4, 128), generator=gen, dtype=torch.float32)
    w_n = torch.randn((128,), generator=gen, dtype=torch.float32)
    w_l = torch.randn((64, 128), generator=gen, dtype=torch.float32) / np.sqrt(128.0)
    b_l = torch.randn((64,), generator=gen, dtype=torch.float32)

    y_norm_ref = (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w_n
    y_norm_assoc = assoc_rmsnorm_torch(x, w_n, eps=1e-6, use_triton=False)
    assert torch.max(torch.abs(y_norm_ref - y_norm_assoc)).item() < 1e-5

    y_lin_ref = torch.nn.functional.linear(x, w_l, b_l)
    y_lin_assoc = assoc_linear_torch(x, w_l, b_l, use_triton=False)
    assert torch.max(torch.abs(y_lin_ref - y_lin_assoc)).item() < 1e-4


def test_k3_v2_four_arm_attribution_fields() -> None:
    rng = np.random.default_rng(123)
    b, d, inter, vocab = 16, 128, 128, 256
    res = run_layer_block_q32_vs_nonlinear_attribution(
        rng.normal(0.0, 1.5, size=(b, d)),
        w_post_ln=rng.uniform(0.8, 1.2, size=(d,)),
        w_gate=rng.normal(0.0, 0.1, size=(inter, d)),
        w_up=rng.normal(0.0, 0.1, size=(inter, d)),
        w_down=rng.normal(0.0, 0.1, size=(d, inter)),
        w_final_ln=rng.uniform(0.8, 1.2, size=(d,)),
        w_lm_head=rng.normal(0.0, 0.2, size=(vocab, d)),
    )
    assert res["q32_int64_non_overflow_verified"] is True
    for dt in ("bf16", "fp16"):
        block = res["regimes"][dt]
        assert "lowp_baseline" in block
        assert "q32_linear_plus_lowp_nonlinear" in block
        assert "lowp_linear_plus_q32_assoc_rmsnorm" in block
        assert "full_stack_q32_assoc" in block
        assert "k3_v2_full_stack_flip_reduction_share" in block
        # Associative Q32 RMSNorm must match exact FP64 RMSNorm (within 1e-5 KL)
        fp64_nl_kl = res["regimes"]["q32_linear_plus_fp64_nonlinear"]["mean_kl_vocab"]
        assert abs(block["full_stack_q32_assoc"]["mean_kl_vocab"] - fp64_nl_kl) < 1e-5
        assert block["full_stack_q32_assoc"]["mean_kl_vocab"] < 0.01


def test_benchmark_assoc_kernels_cpu_smoke() -> None:
    bench = benchmark_assoc_kernels(
        device="cpu",
        dtype_name="fp32",
        hidden_dims=(128,),
        batch_sizes=(1, 4),
        warmup=1,
        iters=2,
    )
    assert len(bench["cells"]) == 2
    assert bench["cells"][0]["combined_overhead_x"] > 0.0


def test_rl_horizon_sweep_tracks_monotonic_ess_decay() -> None:
    rng = np.random.default_rng(99)
    seqs = []
    for i in range(16):
        roll = rng.uniform(-3.0, -0.1, size=512)
        # Per-token numerical drift with small variance grows cumulatively with sequence length L
        drift = rng.normal(0.0, 0.04, size=512)
        margins = rng.exponential(0.5, size=512)
        seqs.append(
            RolloutTrainerSequence(
                prompt_id=f"p{i}",
                rollout_logprobs=tuple(float(v) for v in roll),
                trainer_logprobs=tuple(float(v) for v in (roll + drift)),
                top2_margins=tuple(float(v) for v in margins),
            )
        )

    sweep = audit_rl_horizon_sweep(seqs, horizons=(64, 128, 256, 512))
    assert sweep["horizons_evaluated"] == [64, 128, 256, 512]
    ess_64 = sweep["by_horizon"]["64"]["sequence_ess_over_n"]
    ess_512 = sweep["by_horizon"]["512"]["sequence_ess_over_n"]
    assert 0.0 < ess_512 < ess_64 <= 1.0
    assert sweep["ess_log_decay_per_1k_tokens"] is not None


def test_patch_model_end_to_end_zero_batch_diff() -> None:
    import torch.nn as nn

    from arithseal.patch import patch_model, unpatch_model

    class _MockRMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight

    class _MockMLP(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.norm = _MockRMSNorm(d)
            self.fc1 = nn.Linear(d, d)
            self.fc2 = nn.Linear(d, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    model = _MockMLP().eval()
    patched = patch_model(model, use_triton=False)
    assert patched == {"rmsnorm_patched": 1, "linear_patched": 2}
    x = torch.randn(8, 128)
    with torch.no_grad():
        y1 = model(x[:1])[0]
        y8 = model(x)[0]
    assert float((y8 - y1).abs().max().item()) == 0.0
    restored = unpatch_model(model)
    assert restored == {"rmsnorm_restored": 1, "linear_restored": 2}
