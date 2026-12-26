# ArithSeal v0.2.0 Roadmap: Phase 1 (Plan & Build) -> Phase 2 (Multi-Silicon A100/L4/M1 Pro Proof & arXiv cs.LG Paper)

Created: 2026-12-26 (before quota reset; ready for immediate execution next session)
Repo: `/Users/dicoangelo/.gemini/antigravity/scratch/arithseal` (`Dicoangelo/arithseal`, PyPI `arithseal` OIDC active, Zenodo Concept DOI `10.5281/zenodo.25649004`)
Target Venue: arXiv `cs.LG` + OpenReview (ICML / NeurIPS / ICLR / TMLR systems caliber, matching the `PinForge-QuasiQuant` quality bar)

---

## Why Upgrade Before Submitting to arXiv cs.LG

`ArithSeal v0.1.2` already established real cross-vendor NVIDIA L4 vs Apple M1 Pro divergence (`+0.00 pp` exact accuracy tie hiding `15.6%` greedy splits, `43.8%` L4 BF16-vs-FP32 splits, `100%` TF32 batch non-associativity, 11-arm power law `alpha = 0.5045, R^2 = 0.9854`, and honest Kill Gate `K3` proving linear-only Q32 fails because 70%-100% of flips survive through RMSNorm/LayerNorm).

To make Paper #2 an unmistakable **flagship `cs.LG` paper** rather than a 1.5B workshop note, v0.2.0 closes the exact 4 gaps a strict reviewer would flag:
1. **Single small model (`Qwen2.5-1.5B` only)** -> expand to **2+ model families & 7B-8B scale** (`Qwen2.5-1.5B`, `Qwen2.5-7B-Instruct`, plus an ungated non-Qwen 7B-8B model such as `NousResearch/Meta-Llama-3.1-8B-Instruct` or `mistralai/Mistral-7B-Instruct-v0.3`) across a **3-chip silicon triangle** (`Apple M1 Pro MPS` <-> `NVIDIA L4 sm_89` <-> `NVIDIA A100 sm_80`).
2. **Short 64-token clean RLVR rollouts (`ESS/N = 96.4%`)** -> sweep real reasoning rollout horizons `L in {64, 256, 512, 1024}` plus **cross-engine rollout-vs-trainer mismatch** (e.g., `vLLM` or `SDPA Flash` rollout vs `PyTorch Eager/Math` trainer) to map the true `ESS/N(L)` cliff curve.
3. **`K3` only diagnosed (linear-only Q32 lets 70%-100% of norm flips survive)** -> implement **full-stack batch-invariant deterministic RMSNorm + Linear** and verify `K3-v2` closes (`0/128` intra-chip batch splits and `>= 95%` cross-GPU flip elimination).
4. **`K4` triggered at 3.52x Python reference overhead** -> write **fused batch-invariant Triton CUDA kernels** (`_assoc_rmsnorm_kernel` + `_assoc_linear_tiled_kernel`) targeting `<= 1.25x` overhead vs standard BF16/FP16 on L4 and A100 (disclosing the exact measured speed-vs-determinism Pareto frontier honestly).

---

## Phase 1: Architecture, Theory, Kernels & Local Tests (Zero GPU Spend)

### 1.1 Formal Theory (Two Propositions for Section 2)
- **Proposition 1 (Margin-Flip Square-Root Scaling Law):** Under small logit perturbations $\delta$ with variance $\sigma_\delta^2 \propto \mathrm{KL}(p\|q)$ and smooth top-1/top-2 margin density $f_M(0) > 0$ at zero margin, show $F_{\mathrm{flip}} = \Theta(f_M(0)\,\mathrm{KL}^{1/2})$, formally explaining the empirical 11-arm exponent $\alpha = 0.5045$ ($R^2 = 0.9854$).
- **Proposition 2 (Batch-Invariant Reduction Tree Condition):** Formalize why cuBLAS split-K and non-fixed warp reductions break `B=1` vs `B=32` invariance, and prove that fixed canonical tree reduction across both `RMSNorm` (`sum(x^2)`) and `Linear` (`K`-tile order) guarantees bit-identical logits for all batch sizes `B >= 1` on a given ISA.

### 1.2 Code Upgrades in `arithseal/`
- `arithseal/kernels/triton_assoc.py`:
  - Batch-invariant deterministic `_assoc_rmsnorm_kernel` (canonical tree FP32/Q32 variance reduction + deterministic `rsqrt`, independent of batch size `B`).
  - Batch-invariant `_assoc_linear_tiled_kernel` (fixed `K`-block reduction order, zero split-K atomic races, exact bit parity between `B=1` and `B=32`).
  - Graceful fallback + exact parity test suite on CPU/MPS when CUDA/Triton is absent.
- `arithseal/audit.py`:
  - 4-arm layer attribution: (a) baseline, (b) linear-only Q32 (`K3` reproduction), (c) RMSNorm-only deterministic, (d) full-stack deterministic (`Linear + RMSNorm + Softmax`).
- `arithseal/rl_audit.py`:
  - Horizon sweep `L in {64, 256, 512, 1024}` on public pinned math/reasoning prompts (`GSM8K` test slice with SHA-256).
  - Cross-engine rollout-vs-trainer ESS/N audit (`B=32` vs `B=1`, `SDPA Flash` vs `SDPA Math`, and optional `vLLM` vs `HF PyTorch` when installed in Colab).
- `notebooks/arithseal_v02_a100_l4_colab.ipynb`:
  - Clean, OOM-proof Colab notebook (explicit `del` + `gc.collect()` + `torch.cuda.empty_cache()` between models) runnable on both **L4** and **A100-40GB** to generate sealed `nvidia_l4_v02_snapshot.json` and `nvidia_a100_v02_snapshot.json`.

### 1.3 Phase 1 Acceptance Gates (Must Pass Locally Before Colab Spend)
- `pytest` 100% green (including new `test_triton_assoc_parity.py`, `test_rmsnorm_k3_fix.py`, `test_rl_horizon.py`).
- `ruff check .` clean (0 warnings).
- Local Apple M1 Pro v0.2 snapshot (`apple_m1pro_v02_snapshot.json`) sealed and verified `[VALID]` offline via `arithseal verify`.

---

## Phase 2: Multi-Silicon Live Runs, Release v0.2.0 & arXiv cs.LG Paper

### 2.1 Live Silicon Matrix (3 Real Chips x 3 Models)
| Axis | v0.1.2 (Current) | v0.2.0 (Target) |
|---|---|---|
| Chips | Apple M1 Pro + NVIDIA L4 | Apple M1 Pro + **NVIDIA L4 (`sm_89`)** + **NVIDIA A100 (`sm_80`)** |
| Models | `Qwen2.5-1.5B` (1 model) | `Qwen2.5-1.5B` + **`Qwen2.5-7B-Instruct`** + **2nd non-Qwen 7B-8B family** |
| Sample size | 256 MC / 64 greedy (64 tok) | **512 MC** (Wilson 95% CIs) / **128 greedy (256 tok)** |
| RLVR sweep | 64 tok only (`ESS/N = 96.4%`) | **`L in {64, 256, 512, 1024}` + cross-engine (`Flash` vs `Math` / `vLLM` vs `HF`)** |
| Kill Gates | K1 PASS, K2 PASS, K3 FAIL, K4 FAIL | **Reproduce K3 FAIL on linear-only, verify K3-v2 PASS on full-stack, benchmark K4-v2 Triton overhead (`<= 1.25x` target)** |

### 2.2 Release & Provenance (Zero-Token Automated Flow)
1. Commit all sealed v0.2.0 receipts (Ed25519 + RFC 6962 Merkle) to `Dicoangelo/arithseal`.
2. Tag `v0.2.0` + GitHub Release -> auto-publishes **`arithseal 0.2.0` to PyPI via OIDC Trusted Publisher** (zero tokens!) AND auto-mints **Zenodo DOI v0.2.0** under Concept DOI `10.5281/zenodo.25649004`.

### 2.3 arXiv `cs.LG` & OpenReview Manuscript
- Write `papers/arithseal_cs_lg.tex` (8-10 pages, 2-column, `\usepackage{microtype}`, 0 Overfull boxes, pure 7-bit ASCII, verbatim `<= 1,920`-char abstract, Propositions 1 & 2, 4 vector PDF figures, full Reproducibility + Compute Disclosure + Broader Impact section, honest limitations).
- Compile cleanly, visually inspect every page, build pure-ASCII source tarball, stage on arXiv `cs.LG` (`submit/8575746` or January slot), verify arXiv TeX Live 2025 PDF + HTML preview, and submit!
