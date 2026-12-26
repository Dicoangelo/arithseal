# ArithSeal v0.1.2

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25649004-a855f7?style=for-the-badge&logo=zenodo&logoColor=white&labelColor=0d1117)](https://doi.org/10.5281/zenodo.25649004) [![PyPI](https://img.shields.io/pypi/v/arithseal?style=for-the-badge&color=22d3ee&labelColor=0d1117)](https://pypi.org/project/arithseal/)

**Cross-Silicon Matrix-Core Fingerprinting, Associative Q32 Auditing, RLVR Rollout-vs-Trainer Drift Detection, and Ed25519/Merkle CI Determinism Gate**

Author: **Dico Angelo**, Independent Researcher, Metaventions AI (ORCID: [`0009-0001-6291-7311`](https://orcid.org/0009-0001-6291-7311))  
License: [Apache-2.0](LICENSE) | Citation: [CITATION.cff](CITATION.cff) | Dispatch: [The Convergence Horizon Issue #014](https://horizon.metaventionsai.com/horizon/2026-12-25-non-associative-cliff-arithseal) | Colab GPU Companion: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dicoangelo/arithseal/blob/main/notebooks/arithseal_nvidia_vs_apple_colab.ipynb)

## Why ArithSeal Exists

Hardware matrix multipliers are not governed by IEEE 754. Across datacenter GPUs, Apple Silicon, edge NPUs, and graph compilers, floating-point non-associativity and low-bit rounding silently flip per-sample AI decisions (`O(KL^{1/2})`) while aggregate benchmark accuracy stays flat (`< 1 pp`, `O(KL)`) because `1->0` and `0->1` flips cancel out.

**ArithSeal v0.1.1** ships seven drop-in CLI tools (`probe`, `audit`, `gate`, `rl-audit`, `diff`, `ci-gate`, `verify-receipt`) backed by **real dual-vendor hardware measurements on live NVIDIA L4 (`sm_89`, CUDA 13.0) and Apple M1 Pro (`arm64`, AMX / Metal MPS / MLX)** executing identical `Qwen/Qwen2.5-1.5B` weights and prompt suites.

---

## Verified Dual-Vendor Live Results (NVIDIA L4 vs Apple M1 Pro, `Qwen/Qwen2.5-1.5B`)

All results below executed on real hardware (Google Colab **NVIDIA L4 22.03 GB, `sm_89`, CUDA 13.0, `torch 2.14.1+cu130`** and local **Apple M1 Pro, `arm64`, `torch 2.9.1` MPS, `mlx`, `numpy 2.3.5`**) with **`32/32` pytest passing**, `ruff check .` clean, and **`10/10` offline-verified RFC 8032 Ed25519 + RFC 6962 SHA-256 Merkle receipts**.

### 1. Live Hardware Matrix-Core Probes (`NVIDIA L4` & `Apple M1 Pro` + Datacenter Models)
- **Live NVIDIA L4 (`sm_89`) Batch Non-Associativity (`k = 1536`, `B = 1` vs `B = 16`):**
  - `CUDA TF32`: **`100.0%`** of outputs differed (`max_diff = 1.02e-3`).
  - `CUDA BF16`: **`42.6%`** differed (`max_diff = 1.56e-2`).
  - `CUDA FP16`: **`39.1%`** differed (`max_diff = 1.95e-3`).
  - `CUDA FP32`: **`82.8%`** differed (`max_diff = 5.96e-7`); Horner vs Estrin FP32 cubic reproduced `0.0` vs `4.0` live on CUDA.
- **Live Apple M1 Pro (`arm64`) Hardware Probes:**
  - `MPS FP32/BF16` and `MLX FP32/BF16` flush subnormals to zero; `AMX`/`MPS FP16`/`MLX FP16` preserve them.
  - Batch non-associativity measured on-chip: `MPS FP16` (`4.88e-4`), `MLX FP16` (`1.22e-4`), `MPS FP32` (`3.00e-6`), `MLX FP32` (`2.15e-6`).
- **Bit-Accurate Datacenter Simulators (`k = 10^6` vs compensated FP64):**
  - FP16: NVIDIA B200 `5.99e-3` vs Intel PVC XMX `6.36e-4` vs AMD MI300X `5.67e-6` (**`1,057x`** B200/MI300X bias ratio; **`1,574x`** in BF16).

### 2. Real Cross-Vendor `NVIDIA L4` vs `Apple M1 Pro` (`Qwen/Qwen2.5-1.5B`, `N = 256` MC + `64x64` Greedy)

| Comparison (Identical Weights & Prompts) | Single-Step `dAcc` | MC Flips | Vocab Top-1 Flips | `P99` `|dLP|` | 64-Tok Greedy Split (`T = 0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NVIDIA L4 FP32` vs `Apple CPU/MPS/MLX FP32`** | `+0.00 pp` | **`0.00%`** (`0/256`) | **`0.00%`** (`0/256`) | `0.00004` | Cross-vendor FP32 parity verified |
| **`NVIDIA L4 FP16` vs `Apple MPS FP16 (B=16)`** | **`+0.00 pp`** | `0.78%` (`2/256`) | **`1.56%`** (`4/256`) | `0.0403` | **`15.6%`** (`10/64`, median tok `21`) |
| **`NVIDIA L4 FP32` vs `Apple MPS FP16`** | `+0.39 pp` | `0.39%` (`1/256`) | `0.78%` (`2/256`) | `0.0335` | **`12.5%`** (`8/64`, median tok `19`) |
| **`NVIDIA L4 BF16` vs `Apple MLX BF16`** | `+0.39 pp` | `1.56%` (`4/256`) | **`5.47%`** (`14/256`) | `0.1070` | Cross-vendor BF16 single-step |
| **`NVIDIA L4 BF16` vs `Apple MPS BF16`** | `+1.95 pp` | **`12.89%`** (`33/256`) | **`19.53%`** (`50/256`) | `0.5315` | `ci-gate --max-flip-rate 0.02`: **`rc = 1`** |
| **Same-Chip `NVIDIA L4 BF16` vs `NVIDIA L4 FP32`** | `+1.95 pp` | `2.73%` (`7/256`) | `2.73%` (`7/256`) | `0.1793` | **`43.8%`** (`28/64`, median tok `20`) |
| **Same-Chip `NVIDIA L4 FP16` vs `NVIDIA L4 FP32`** | `+0.39 pp` | `0.39%` (`1/256`) | `0.39%` (`1/256`) | `0.0163` | **`12.5%`** (`8/64`, median tok `20`) |
| **Same-Chip `Apple Radix-16 S2` vs `CPU FP32`** | **`+0.39 pp`** | **`3.91%`** (`10/256`) | **`7.03%`** (`18/256`) | `0.0442` | 28-layer hole-free INT4 green trap |

- **Live `O(KL^{1/2})` Flip Law (`11` arms, `256` MC prompts):** Measured exponent **`alpha = 0.5045`** vs theoretical `0.5000` (`R^2_log = 0.9854`, full-vocab `R^2_log = 0.9940`); `Q32 int64` verified **`0`-byte diff** across `B = 1..32`, tile permutations, and `TP = 1..8`.

### 3. Clean RLVR / GRPO Rollout-vs-Trainer Drift (`arithseal rl-audit`, Official `Qwen2ForCausalLM`)
- **`NVIDIA L4 BF16 (B=32)` rollout vs `NVIDIA L4 BF16 (B=1)` trainer (`4,096` teacher-forced tokens, identical dtype & weights):** `P99 |dLP| = 0.0815` nats, `clip@0.1 = 0.42%`, **`ESS / N = 96.41%`** (`3.59%` effective sample loss purely from batch size).
- **`NVIDIA L4 BF16` rollout vs `NVIDIA L4 FP32` trainer (`4,096` tokens):** `P99 |dLP| = 0.0652` nats, `clip@0.1 = 0.17%`, **`ESS / N = 97.61%`**.
- **Cross-Vendor `NVIDIA L4 FP16` vs `Apple MPS FP16` (`3,717` prefix-aligned tokens across `64` chains):** `P99 |dLP| = 0.0146` nats, `0.00%` clip, **`ESS / N = 99.94%`**.

### 4. Honest Pre-Committed Kill Gates (`K1-K4`) & v0.1.1 Self-Correction Log
- **`K1` (Native Hardware Drift): PASS** (`12.50%` MPS BF16 single-step flips; `15.6%` live NVIDIA L4 FP16 vs Apple MPS FP16 and `43.8%` NVIDIA L4 BF16 vs FP32 64-tok trajectory splits).
- **`K2` (Margin Gate Pareto): PASS (single-step)** at `tau = 0.05/0.10`, while exposing that final-layer-only LM-head escalation with `S=2` `Q32` (`2.73%` quantization floor) cannot undo 28-layer multi-step drift.
- **`K3` (Linear-Only `Q32` vs Non-Linear): TRIGGERED** (`70.0%` of Layer-27 BF16 flips and `100%` of FP16 `RMSNorm` overflow flips survive linear-only `Q32`; promoting non-linearities to `FP64` fixed `251/256` FP16 overflows).
- **`K4` (Latency Ceiling `<= 1.35x`): TRIGGERED** (`3.518x` un-fused Python overhead, quantifying `7.19x` Metal/Triton fusion required for online serving).
- **v0.1.1 Cross-Vendor Self-Correction:** Running real NVIDIA L4 silicon caught two implementation bugs in v0.1.0: (1) `diff_gate.py` compared `predicted_letter` vs `predicted_choice` across snapshot schemas (fixed to check both); (2) custom batched decode in `mlx_qwen2.py` used `-1e4` instead of `-inf` masking on left-padded batches, inflating v0.1.0's `MPS-vs-MLX` multi-step divergence (`98.4%`) and `MLX BF16 vs FP32` ESS drop (`1.73%`) while single-step parity remained exact (`0/256` vs `NVIDIA L4 FP32`). All v0.1.1 multi-step and RLVR receipts above use clean official HuggingFace `Qwen2ForCausalLM` execution on both NVIDIA L4 and Apple M1 Pro, and the Colab notebook now explicitly deletes 1.5B globals before Cell 5 (`Qwen2.5-7B`).

## Quickstart

```bash
pip install -e ".[dev]"
arithseal probe -o silicon_fingerprint.json
arithseal ci-gate \
  --snapshot-a benchmarks/results/nvidia_l4_arithseal_snapshot.json --arm-a cuda_bf16 \
  --snapshot-b benchmarks/results/apple_m1pro_arithseal_snapshot.json --arm-b mps_bf16 \
  --max-flip-rate 0.02 --seal -o cross_vendor_ci_gate.json
arithseal rl-audit \
  --paired benchmarks/results/nvidia_l4_arithseal_snapshot.json \
  --pair-key cuda_bf16_b32_rollout_vs_cuda_bf16_b1_trainer --seal -o rl_audit.json
arithseal verify-receipt benchmarks/results/cross_vendor_nvidia_l4_fp16_vs_apple_mps_fp16_sealed.json
```
