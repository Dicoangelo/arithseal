# ArithSeal v0.1.0

**Cross-Silicon Matrix-Core Fingerprinting, Associative Q32 Auditing, RLVR Rollout-vs-Trainer Drift Detection, and Ed25519/Merkle CI Determinism Gate**

Author: **Dico Angelo**, Independent Researcher, Metaventions AI (ORCID: [`0009-0001-6291-7311`](https://orcid.org/0009-0001-6291-7311))  
License: [Apache-2.0](LICENSE) | Citation: [CITATION.cff](CITATION.cff) | Dispatch: [The Convergence Horizon Issue #014](https://horizon.metaventionsai.com/horizon/2026-12-25-non-associative-cliff-arithseal) | Colab GPU Companion: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dicoangelo/arithseal/blob/main/notebooks/arithseal_nvidia_vs_apple_colab.ipynb)

## Why ArithSeal Exists

Hardware matrix multipliers are not governed by IEEE 754. Across datacenter accelerators, edge NPUs, graph compilers, and GPU/NPU serving stacks, floating-point non-associativity and low-bit rounding silently flip `5%` to `15%` of per-sample AI decisions (`O(KL^{1/2})`) while aggregate benchmark accuracy stays flat (`< 1 pp`, `O(KL)`) because `1->0` and `0->1` flips cancel out. In RLVR / GRPO post-training, the same numerical mismatch between rollout and trainer engines silently collapses sequence effective sample size and triggers widespread PPO/GRPO clipping on identical weights.

**ArithSeal v0.1.0** is an offline-verifiable audit toolkit and CI determinism gate exposing seven CLI commands:

| Command | Role |
| :--- | :--- |
| `arithseal probe` | Live silicon fingerprinting (`FP64` compensated reference, Apple `AMX`, PyTorch `MPS`, Apple `MLX`) plus bit-accurate NVIDIA B200, Intel PVC XMX, and AMD MI300X simulators and Horner-vs-Estrin FP32 cubic probes |
| `arithseal audit` | Live LLM `O(KL^{1/2})` decision-flip law audit, 64-token greedy chain divergence audit, hole-free Radix-16 `Q32` `int64` associativity proof, and Layer-27 linear vs non-linear `RMSNorm`/`Softmax` drift attribution |
| `arithseal gate` | Margin-gated associative escalation across `tau in {0.05, 0.10, 0.25, 0.50}` nats, dual-call canary race detection, and honest pre-committed Kill Criteria `K1-K4` evaluation |
| `arithseal rl-audit` | Production RLVR / GRPO rollout-vs-trainer numerical drift auditor: per-token `|delta_logp|`, exact IS ratio `r_t`, sequence product `R_seq`, log-space Kish `ESS / N`, PPO clip distortion (`eps = 0.1, 0.2`), and selective margin-gated recalibration |
| `arithseal diff` | Drop-in cross-endpoint (OpenAI-compatible `/v1/chat/completions` or `/v1/completions`) and cross-silicon snapshot differ with Wilson 95% CI, green-benchmark illusion detector, `P99` logprob drift, and `t_div` distribution |
| `arithseal ci-gate` | Pass/fail CI migration gate (`exit 0 = PASS`, `exit 1 = QUARANTINED`) enforcing `--max-flip-rate`, `--max-p99-logprob-drift`, and `--max-is-clip-rate` with Ed25519 receipts |
| `arithseal verify-receipt` | Offline RFC 8785 JCS + RFC 8032 Ed25519 + RFC 6962 SHA-256 Merkle verification (`< 10 ms` typical, 1-byte tamper rejection) |

---

## Verified Live Measurements (Apple M1 Pro + Real 28-Layer `Qwen/Qwen2.5-1.5B`)

All results below executed natively on Apple M1 Pro (`arm64`, `numpy 2.3.5`, `scipy 1.17.0`, `torch 2.9.1` MPS, `mlx`, `transformers 4.57.6`, `cryptography 46.0.3`, `$0` cloud spend) with **`32/32` pytest passing**, `ruff check .` clean, and **`5/5` Ed25519 + RFC 6962 Merkle receipts verified `[VALID]` offline**.

### 1. Cross-Silicon Matrix-Core Fingerprinting (`silicon_fingerprint_sealed.json`)
- **Datacenter Bit-Accurate Models (`k = 10^6`, vs compensated FP64):**
  - **FP16:** NVIDIA B200 `5.99e-3` vs Intel PVC XMX `6.36e-4` vs AMD MI300X `5.67e-6` (**`1,057x`** B200/MI300X bias ratio; `9.42x` B200/XMX).
  - **BF16:** NVIDIA B200 `5.91e-3` vs Intel PVC XMX `6.25e-4` vs AMD MI300X `3.75e-6` (**`1,574x`** B200/MI300X bias ratio).
- **Live Apple M1 Pro Hardware Probes (`k = 10^6` & `B in {1, 4, 16, 32}`):**
  - `MPS FP32`, `MPS BF16`, `MLX FP32`, and `MLX BF16` flush input/output subnormals to zero; `AMX FP32`, `Torch CPU FP32`, `MPS FP16`, and `MLX FP16` preserve subnormals.
  - Live batch-size non-associativity measured directly on-chip: `MPS FP16` (`max_abs_diff = 4.88e-4`), `MLX FP16` (`1.22e-4`), `MPS FP32` (`3.00e-6`), `MLX FP32` (`2.15e-6`), `AMX FP64` (`8.88e-15`).
- **Horner vs Estrin FP32 Cubic (`arXiv:2612.38482v1`):** Exact reproduction of `0.0` (Horner, `100%` error) vs `4.0` (Estrin, exact).

### 2. Live `Qwen/Qwen2.5-1.5B` Flip Law & Green-Benchmark Trap (`llm_flip_audit_sealed.json`)
- **Hole-Free Radix-16 `Q32` Associativity:** `0`-byte difference across `B=1 vs B=16/32`, reverse/random tile orderings, and `TP in {1, 2, 4, 8}` (`KL_compute = 0.0`).
- **Theorem 2 Square-Root Flip Law (`11` live arms across `256` deterministic MC prompts):**
  - Empirical scaling exponent: **`alpha = 0.5045`** vs theoretical `0.5000` (abs error `0.0045`), **`R^2_log = 0.9854`** (full 151,936-vocab `R^2_log = 0.9940`).
- **Green-Benchmark Illusion Caught Live (Identical Weights):**
  - `radix16_s2_all28` vs `cpu_fp32`: aggregate accuracy shifts **`+0.39 pp`** (`51.56%` vs `51.17%`), yet **`3.91%`** of MC answers and **`7.03%`** of full-vocab top-1 tokens silently flip.
  - `mps_bf16` vs `cpu_fp32` (same M1 Pro): `dAcc = +3.91 pp` masks **`12.50%`** MC flips (`6` `1->0`, `16` `0->1`) and **`21.88%`** (`56/256`) full-vocab top-1 flips (`diff_mlx_fp32_vs_mps_bf16_sealed.json`: `5.5x` illusion ratio; `arithseal ci-gate --max-flip-rate 0.02` exits `rc = 1 QUARANTINED`).
  - `mps_fp16 B=1` vs `B=16`: `max_logit_abs_diff = 0.1875`, flipping `1/256` MC prompt purely from batch size.
- **64-Token Autoregressive Greedy Chains (`64` prompts x `64` tokens, `T = 0`):**
  - `MLX FP16` vs `MLX FP32`: **`70.3%` (`45/64`)** diverge (median first split token `16`; `46.7%` at `< 0.1` nats).
  - `MLX BF16` vs `MLX FP32`: **`93.75%` (`60/64`)** diverge (median token `8`).
  - **`MPS FP16` vs `MLX FP32` (same M1 Pro chip):** **`98.44%` (`63/64`)** diverge by median **token `2`**.
  - Calibrated B200 bias & `0.0004`-nat NPU handoff noise vs `MLX FP16`: **`100.0%`** of splits (`21/21` and `10/10`) occur strictly at `Delta < 0.1` nats (vs `8.0%` of all positions).

### 3. Live RLVR / GRPO Rollout-vs-Trainer Drift (`rl_audit_mlx_bf16_vs_fp32_sealed.json`)
Running `arithseal rl-audit` on real `Qwen/Qwen2.5-1.5B` `MLX BF16` rollout vs `MLX FP32` trainer across identical weights (`61` prefix-aligned sequences, `817` matched tokens):
- **Sequence Kish `ESS / N` collapsed to `1.73%` (`1.054 / 61`)**, with sequence IS ratio `R_seq` spanning `0.0022` to `2,868.93` (`P99 = 1,156.99`).
- **PPO / GRPO Clipping Distortion on Identical Weights:** **`26.44%`** of tokens (`63.93%` of sequences) tripped `eps = 0.1`, and **`19.46%`** of tokens (`49.18%` of sequences) tripped `eps = 0.2`.
- **`P99` per-token logprob drift:** `1.234 nats` (`mean = 0.139 nats`).

### 4. Honest Pre-Committed Kill Criteria (`K1-K4`, `margin_gate_eval_sealed.json`)

Every claim in `ArithSeal v0.1.0` was evaluated against four pre-committed falsification gates without moving goalposts:

| Gate | Threshold | Measured Live Result | Verdict |
| :--- | :--- | :--- | :--- |
| **K1 (Native M1 Pro Drift)** | Triggered if native flips `< 1%` AND 64-tok div `< 1%` | `12.50%` MC flips; `98.44%` 64-tok divergence | **PASS** |
| **K2 (Margin Gate Pareto)** | `>= 90%` single-step elim at `<= 20%` esc OR `>= 80%` traj elim at `<= 25%` esc | Single-step passes at `tau=0.05/0.10`; LM-head-only multi-step fails (`S=2` quantization floor `2.73%` proves full multi-layer escalation is required) | **PASS (single-step) / Boundary exposed (multi-step)** |
| **K3 (Linear-Only Q32 vs Non-Linear)** | Triggered if `> 50%` flips survive `Q32`-linear + low-p `RMSNorm`/`Softmax` | **`70.0%`** (`7/10`) BF16 flips survive linear-only `Q32` (and `100%` of FP16 `RMSNorm` overflow flips; FP64 norm fixes `251/256`) | **TRIGGERED** |
| **K4 (Latency Overhead Ceiling)** | Pass if end-to-end overhead `<= 1.35x` AND `>= 90%` elim | **`3.518x`** Python/NumPy escalation overhead (`7.19x` Metal/Triton fusion required) | **TRIGGERED** |

**Honest Bottom Line:** `K3` and `K4` prove empirically that deterministic online serving cannot rely on linear-only `Q32` or un-fused Python LM-head escalation: it requires fused multi-layer `Q32 + FP64-norm` kernels. Meanwhile, **`ArithSeal v0.1.0` is immediately production-ready today as an offline/CI cross-silicon fingerprinter, RLVR rollout-vs-trainer auditor, and OpenAI-compatible migration CI gate.**

---

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Fingerprint local silicon + B200/XMX/MI300X simulators
arithseal probe -o silicon_fingerprint.json

# 2. Audit any two snapshots or OpenAI-compatible endpoints in CI
arithseal ci-gate \
  --snapshot-a benchmarks/results/apple_m1pro_arithseal_snapshot.json --arm-a mlx_fp32 \
  --snapshot-b benchmarks/results/apple_m1pro_arithseal_snapshot.json --arm-b mps_bf16 \
  --max-flip-rate 0.02 --seal -o ci_gate_receipt.json

# 3. Audit RLVR / GRPO rollout-vs-trainer drift
arithseal rl-audit \
  --rollout benchmarks/results/apple_m1pro_arithseal_snapshot.json --rollout-arm mlx_bf16 \
  --trainer benchmarks/results/apple_m1pro_arithseal_snapshot.json --trainer-arm mlx_fp32 \
  --seal -o rl_audit_receipt.json

# 4. Offline cryptographic verification (< 10 ms, rejects 1-byte tamper)
arithseal verify-receipt benchmarks/results/llm_flip_audit_sealed.json
```

## Cross-Vendor NVIDIA CUDA Companion Notebook

Open [`notebooks/arithseal_nvidia_vs_apple_colab.ipynb`](notebooks/arithseal_nvidia_vs_apple_colab.ipynb) directly in Google Colab (L4 / A100 / T4) to run the identical `256` MC + `64 x 64` greedy `Qwen/Qwen2.5-1.5B` prompt suite (plus optional `Qwen/Qwen2.5-7B` on `>= 20 GB` VRAM), export `nvidia_cuda_arithseal_snapshot.json`, and run live NVIDIA CUDA vs Apple M1 Pro diffs via `arithseal diff` and `arithseal rl-audit`.

## Sealed Receipts Included

| Artifact | Kind | Merkle Root (SHA-256 Prefix) |
| :--- | :--- | :--- |
| `benchmarks/results/silicon_fingerprint_sealed.json` | `silicon_fingerprint` | `cda37ff09ccc5be0...` |
| `benchmarks/results/llm_flip_audit_sealed.json` | `llm_flip_audit` | `0771ac400678bbdb...` |
| `benchmarks/results/margin_gate_eval_sealed.json` | `margin_gate_eval` | `6fedb0951327c16a...` |
| `benchmarks/results/diff_mlx_fp32_vs_mps_bf16_sealed.json` | `cross_silicon_diff` | `d8553bc4a5f53b83...` |
| `benchmarks/results/rl_audit_mlx_bf16_vs_fp32_sealed.json` | `rl_rollout_drift_audit` | `cc0aa482bc58d9ef...` |
