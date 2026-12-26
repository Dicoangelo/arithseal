"""Drop-in Cross-Endpoint / Cross-Silicon / CI Migration Gate (`arithseal diff`, `ci-gate`).

Supports two production audit modes with zero third-party HTTP dependencies:
  1. Live OpenAI-compatible HTTP endpoints (stdlib `urllib.request`) with
     `temperature=0, logprobs=True, top_logprobs=5` over the deterministic ArithSeal suite.
  2. Saved cross-silicon / cross-precision JSON snapshots (e.g., NVIDIA CUDA Colab vs
     Apple M1 Pro, FP16 vs BF16, or B=1 vs B=16).

Computes:
  - Exact single-step Decision-Flip Rate F_corr with Wilson 95% confidence interval.
  - Exact |Delta Acc| vs F_corr illusion gap (green-benchmark trap detector) and
    symmetric cancellation ratio (1->0 vs 0->1).
  - Exact P99 top-1 logprob drift, matched-token IS clipping distortion rate,
    multi-step first-divergence token t_div distribution, and empirical near-tie
    vulnerability coefficient kappa_corr.
  - Explicit CI pass/fail gate returning exit_code=0 (PASS) or exit_code=1 (QUARANTINED),
    optionally sealed with Ed25519 + RFC 6962 Merkle receipt (`--seal`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from arithseal.prompts import (
    MultipleChoicePrompt,
    build_autoregressive_prompts,
    build_mc_prompts,
)
from arithseal.receipts import seal_artifact, write_sealed_receipt

WILSON_Z_95: float = 1.959963984540054


# ---------------------------------------------------------------------------
# Statistical Primitives (Wilson 95% CI, KL, Green-Benchmark Trap Detector)
# ---------------------------------------------------------------------------


def wilson_ci_95(successes: int, total: int, z: float = WILSON_Z_95) -> dict[str, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion k / n."""
    if total <= 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "successes": 0, "total": 0}
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must lie in [0, total ({total})]")
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    half = (z * math.sqrt((p * (1.0 - p) / float(total)) + (z2 / (4.0 * float(total) ** 2)))) / denom
    return {
        "rate": p,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
        "successes": int(successes),
        "total": int(total),
    }


def _percentiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _kl_from_logprobs_pair(lp_a: np.ndarray, lp_b: np.ndarray) -> float:
    """Exact KL(P_a || P_b) in nats over a normalized discrete distribution."""
    a = np.asarray(lp_a, dtype=np.float64)
    b = np.asarray(lp_b, dtype=np.float64)
    a = a - np.max(a)
    b = b - np.max(b)
    log_pa = a - math.log(float(np.sum(np.exp(a))))
    log_pb = b - math.log(float(np.sum(np.exp(b))))
    pa = np.exp(log_pa)
    kl = float(np.sum(pa * (log_pa - log_pb)))
    return max(0.0, kl)


def _bernoulli_kl_from_top_logprobs(lp_a: float, lp_b: float) -> float:
    """Lower-bound KL(Bern(p_a) || Bern(p_b)) from scalar top-1 log-probabilities."""
    eps = 1e-12
    pa = min(max(math.exp(min(lp_a, 0.0)), eps), 1.0 - eps)
    pb = min(max(math.exp(min(lp_b, 0.0)), eps), 1.0 - eps)
    kl = pa * math.log(pa / pb) + (1.0 - pa) * math.log((1.0 - pa) / (1.0 - pb))
    return max(0.0, kl)


def _estimate_prompt_kl(rec_a: dict[str, Any], rec_b: dict[str, Any]) -> tuple[float, str]:
    """Compute exact or lower-bound KL(P_a || P_b) in nats for one aligned prompt pair."""
    # Priority 1: exact 4-way choice logprobs or logits
    for field in ("choice_logprobs", "choice_logits"):
        va = rec_a.get(field)
        vb = rec_b.get(field)
        if va is not None and vb is not None:
            if isinstance(va, dict) and isinstance(vb, dict):
                keys = sorted(set(va.keys()) & set(vb.keys()))
                if len(keys) >= 2:
                    arr_a = np.array([float(va[k]) for k in keys], dtype=np.float64)
                    arr_b = np.array([float(vb[k]) for k in keys], dtype=np.float64)
                    return _kl_from_logprobs_pair(arr_a, arr_b), "exact_choice_dist"
            elif isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb) >= 2:
                return (
                    _kl_from_logprobs_pair(
                        np.asarray(va, dtype=np.float64), np.asarray(vb, dtype=np.float64)
                    ),
                    "exact_choice_dist",
                )

    # Priority 2: top-k logprobs dictionary (renormalized over shared support + residual tail)
    ta = rec_a.get("top_k_logprobs")
    tb = rec_b.get("top_k_logprobs")
    if isinstance(ta, dict) and isinstance(tb, dict):
        shared = sorted(set(ta.keys()) & set(tb.keys()))
        if len(shared) >= 2:
            pa_shared = np.array([math.exp(min(float(ta[k]), 0.0)) for k in shared], dtype=np.float64)
            pb_shared = np.array([math.exp(min(float(tb[k]), 0.0)) for k in shared], dtype=np.float64)
            eps = 1e-12
            tail_a = max(eps, 1.0 - float(np.sum(pa_shared)))
            tail_b = max(eps, 1.0 - float(np.sum(pb_shared)))
            pa = np.append(np.maximum(pa_shared, eps), tail_a)
            pb = np.append(np.maximum(pb_shared, eps), tail_b)
            pa = pa / float(np.sum(pa))
            pb = pb / float(np.sum(pb))
            kl = float(np.sum(pa * np.log(pa / pb)))
            return max(0.0, kl), "topk_truncated_with_tail"

    # Priority 3: top-1 Bernoulli lower bound
    if rec_a.get("top_logprob") is not None and rec_b.get("top_logprob") is not None:
        return (
            _bernoulli_kl_from_top_logprobs(
                float(rec_a["top_logprob"]), float(rec_b["top_logprob"])
            ),
            "top1_bernoulli_lower_bound",
        )
    return 0.0, "unavailable"


# ---------------------------------------------------------------------------
# Snapshot Loading & Normalization
# ---------------------------------------------------------------------------


def _extract_snapshot_arm(data: dict[str, Any], arm: str | None) -> dict[str, Any]:
    """Normalize a single-arm or multi-arm snapshot (including Colab snapshots) to one arm view."""
    if "schema" in data and "payload" in data and isinstance(data["payload"], dict):
        data = data["payload"]

    meta = {
        "model_id": data.get("model_id"),
        "hardware": data.get("hardware", data.get("host")),
        "arm_name": arm or data.get("arm_name") or data.get("label"),
    }

    # Support arm-first layout: {"arms": {arm_name: {"single_step": [...], "greedy_chains": [...]}}}
    for group_key in ("arms", "backends"):
        group_map = data.get(group_key)
        if isinstance(group_map, dict) and group_map:
            chosen = arm
            if chosen is None:
                if len(group_map) == 1:
                    chosen = next(iter(group_map.keys()))
                else:
                    raise ValueError(
                        f"Multi-arm snapshot requires --arm selector; available: "
                        f"{sorted(group_map.keys())}"
                    )
            if chosen not in group_map:
                raise KeyError(
                    f"Arm {chosen!r} not in {group_key}: {sorted(group_map.keys())}"
                )
            sub = group_map[chosen]
            if isinstance(sub, dict):
                meta["arm_name"] = chosen
                ss = sub.get("single_step", sub.get("mc_records", sub.get("prompts", [])))
                gc = sub.get("greedy_chains", sub.get("greedy_records", []))
                return {
                    "metadata": meta,
                    "single_step": list(ss) if isinstance(ss, list) else [],
                    "greedy_chains": list(gc) if isinstance(gc, list) else [],
                }

    # Resolve single-step records
    mc_raw = data.get("single_step", data.get("mc_records", data.get("prompts")))
    single_step: list[dict[str, Any]] = []
    if isinstance(mc_raw, list):
        single_step = mc_raw
    elif isinstance(mc_raw, dict):
        chosen = arm
        if chosen is None:
            if len(mc_raw) == 1:
                chosen = next(iter(mc_raw.keys()))
            else:
                raise ValueError(
                    f"Multi-arm snapshot requires --arm selector; available: {sorted(mc_raw.keys())}"
                )
        if chosen not in mc_raw:
            raise KeyError(f"Arm {chosen!r} not in single_step arms {sorted(mc_raw.keys())}")
        meta["arm_name"] = chosen
        block = mc_raw[chosen]
        single_step = block["records"] if isinstance(block, dict) and "records" in block else block

    # Resolve greedy chain records
    greedy_raw = data.get("greedy_chains", data.get("greedy_records"))
    greedy_chains: list[dict[str, Any]] = []
    if isinstance(greedy_raw, list):
        greedy_chains = greedy_raw
    elif isinstance(greedy_raw, dict):
        chosen_g = arm or meta.get("arm_name")
        if chosen_g is not None and chosen_g in greedy_raw:
            block_g = greedy_raw[chosen_g]
            greedy_chains = (
                block_g["sequences"]
                if isinstance(block_g, dict) and "sequences" in block_g
                else block_g
            )
        elif arm is None and len(greedy_raw) == 1:
            only_k = next(iter(greedy_raw.keys()))
            block_g = greedy_raw[only_k]
            greedy_chains = (
                block_g["sequences"]
                if isinstance(block_g, dict) and "sequences" in block_g
                else block_g
            )

    return {
        "metadata": meta,
        "single_step": single_step,
        "greedy_chains": greedy_chains,
    }


def load_snapshot(path: str | Path, *, arm: str | None = None) -> dict[str, Any]:
    """Load and normalize a saved cross-silicon or endpoint JSON snapshot."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Snapshot {p} must be a JSON object")
    view = _extract_snapshot_arm(data, arm=arm)
    view["metadata"]["source_path"] = str(p)
    return view


# ---------------------------------------------------------------------------
# Mode 1: Live OpenAI-Compatible HTTP Endpoint Collector (stdlib urllib only)
# ---------------------------------------------------------------------------


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed for {url}: {exc.reason}") from exc
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _resolve_endpoint_url(base_or_full_url: str, api_style: str) -> tuple[str, str]:
    """Resolve endpoint URL and effective style ('chat' or 'completions')."""
    u = base_or_full_url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u, "chat"
    if u.endswith("/completions"):
        return u, "completions"
    if api_style == "completions":
        return f"{u}/completions", "completions"
    return f"{u}/chat/completions", "chat"


def _extract_step_logprobs(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse per-token logprobs & top-5 alternatives from OpenAI chat or completions response."""
    choices = resp.get("choices")
    if not choices or not isinstance(choices, list):
        raise ValueError("OpenAI response missing 'choices'")
    choice0 = choices[0]
    lp_block = choice0.get("logprobs")
    steps: list[dict[str, Any]] = []

    # Chat completions format: choices[0].logprobs.content = [{token, logprob, top_logprobs:[...]}]
    if isinstance(lp_block, dict) and isinstance(lp_block.get("content"), list):
        for item in lp_block["content"]:
            tok = str(item.get("token", ""))
            lp = float(item.get("logprob", 0.0))
            top_map: dict[str, float] = {}
            for alt in item.get("top_logprobs") or []:
                if isinstance(alt, dict) and "token" in alt and "logprob" in alt:
                    top_map[str(alt["token"])] = float(alt["logprob"])
            if tok and tok not in top_map:
                top_map[tok] = lp
            sorted_lps = sorted(top_map.values(), reverse=True)
            margin = float(sorted_lps[0] - sorted_lps[1]) if len(sorted_lps) >= 2 else 0.0
            steps.append(
                {
                    "token": tok,
                    "token_id": item.get("token_id"),
                    "logprob": lp,
                    "top2_margin": margin,
                    "top_k_logprobs": top_map,
                }
            )
        return steps

    # Legacy completions format: choices[0].logprobs = {tokens, token_logprobs, top_logprobs}
    if isinstance(lp_block, dict) and isinstance(lp_block.get("tokens"), list):
        tokens = lp_block["tokens"]
        tok_lps = lp_block.get("token_logprobs") or [0.0] * len(tokens)
        top_list = lp_block.get("top_logprobs") or [{} for _ in tokens]
        for tok, lp_val, top_dict in zip(tokens, tok_lps, top_list):
            tok_s = str(tok)
            lp = float(lp_val) if lp_val is not None else 0.0
            top_map = {str(k): float(v) for k, v in (top_dict or {}).items() if v is not None}
            if tok_s and tok_s not in top_map:
                top_map[tok_s] = lp
            sorted_lps = sorted(top_map.values(), reverse=True)
            margin = float(sorted_lps[0] - sorted_lps[1]) if len(sorted_lps) >= 2 else 0.0
            steps.append(
                {
                    "token": tok_s,
                    "token_id": None,
                    "logprob": lp,
                    "top2_margin": margin,
                    "top_k_logprobs": top_map,
                }
            )
        return steps

    # Fallback when server returns text without logprobs
    text = ""
    if isinstance(choice0.get("message"), dict):
        text = str(choice0["message"].get("content", ""))
    elif "text" in choice0:
        text = str(choice0.get("text", ""))
    if text:
        steps.append(
            {
                "token": text,
                "token_id": None,
                "logprob": 0.0,
                "top2_margin": 0.0,
                "top_k_logprobs": {text: 0.0},
            }
        )
    return steps


def _infer_mc_letter(token_text: str, top_k_logprobs: dict[str, float]) -> tuple[str | None, dict[str, float]]:
    """Extract A/B/C/D prediction and available choice logprobs from an endpoint step."""
    choice_lps: dict[str, float] = {}
    for tok, lp in top_k_logprobs.items():
        clean = tok.strip().upper()
        if clean in ("A", "B", "C", "D"):
            if clean not in choice_lps or lp > choice_lps[clean]:
                choice_lps[clean] = lp
    clean_top = token_text.strip().upper()
    if clean_top and clean_top[0] in ("A", "B", "C", "D"):
        return clean_top[0], choice_lps
    if choice_lps:
        best = max(choice_lps.items(), key=lambda kv: kv[1])[0]
        return best, choice_lps
    return None, choice_lps


def collect_openai_endpoint_snapshot(
    endpoint_url: str,
    *,
    model: str,
    api_key: str | None = None,
    api_style: str = "chat",
    mc_prompts: Sequence[MultipleChoicePrompt] | None = None,
    gen_prompts: Sequence[dict[str, Any]] | None = None,
    gen_tokens: int = 32,
    top_logprobs: int = 5,
    timeout_s: float = 60.0,
    seed: int = 2026,
    label: str | None = None,
) -> dict[str, Any]:
    """Query an OpenAI-compatible HTTP endpoint deterministically (T=0, logprobs=True)."""
    url, style = _resolve_endpoint_url(endpoint_url, api_style)

    def _query(prompt_text: str, max_tokens: int) -> list[dict[str, Any]]:
        if style == "chat":
            req_body: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": 0,
                "max_tokens": max_tokens,
                "logprobs": True,
                "top_logprobs": top_logprobs,
                "seed": seed,
            }
        else:
            req_body = {
                "model": model,
                "prompt": prompt_text,
                "temperature": 0,
                "max_tokens": max_tokens,
                "logprobs": top_logprobs,
                "seed": seed,
            }
        resp = _post_json(url, req_body, api_key=api_key, timeout_s=timeout_s)
        return _extract_step_logprobs(resp)

    single_step: list[dict[str, Any]] = []
    for item in mc_prompts or ():
        steps = _query(item.prompt, max_tokens=1)
        if not steps:
            raise RuntimeError(f"Empty completion from {url} for prompt {item.prompt_id}")
        st = steps[0]
        pred_letter, choice_lps = _infer_mc_letter(st["token"], st["top_k_logprobs"])
        rec: dict[str, Any] = {
            "prompt_id": item.prompt_id,
            "category": item.category,
            "top_token": st["token"],
            "top_token_id": st["token_id"],
            "top_logprob": st["logprob"],
            "top2_margin": st["top2_margin"],
            "top_k_logprobs": st["top_k_logprobs"],
            "predicted_letter": pred_letter,
            "answer_letter": item.answer_letter,
            "correct": (pred_letter == item.answer_letter) if pred_letter is not None else None,
        }
        if len(choice_lps) >= 2:
            rec["choice_logprobs"] = choice_lps
        single_step.append(rec)

    greedy_chains: list[dict[str, Any]] = []
    for g_item in gen_prompts or ():
        steps = _query(str(g_item["prompt"]), max_tokens=gen_tokens)
        greedy_chains.append(
            {
                "prompt_id": str(g_item["prompt_id"]),
                "tokens": [s["token"] for s in steps],
                "token_ids": [
                    s["token_id"] if s["token_id"] is not None else s["token"] for s in steps
                ],
                "token_logprobs": [s["logprob"] for s in steps],
                "top2_margins": [s["top2_margin"] for s in steps],
            }
        )

    return {
        "metadata": {
            "source_type": "openai_http_endpoint",
            "endpoint_url": url,
            "api_style": style,
            "model_id": model,
            "arm_name": label or f"{model}@{url}",
        },
        "single_step": single_step,
        "greedy_chains": greedy_chains,
    }


# ---------------------------------------------------------------------------
# Cross-Silicon / Cross-Endpoint Diff & Green-Benchmark Trap Analysis
# ---------------------------------------------------------------------------


def _decision_key(rec: dict[str, Any]) -> Any:
    """Canonical decision label for single-step flip detection."""
    letter = rec.get("predicted_letter")
    if letter is None:
        letter = rec.get("predicted_choice")
    if letter is not None:
        return ("letter", str(letter))
    if rec.get("top_token_id") is not None:
        return ("token_id", int(rec["top_token_id"]))
    if rec.get("top_token") is not None:
        return ("token", str(rec["top_token"]))
    raise ValueError(f"Record {rec.get('prompt_id')!r} has no decision token or letter")


def _extract_correctness(rec: dict[str, Any]) -> bool | None:
    if rec.get("correct") is not None:
        return bool(rec["correct"])
    pred = rec.get("predicted_letter")
    if pred is None:
        pred = rec.get("predicted_choice")
    ans = rec.get("answer_letter")
    if pred is not None and ans is not None:
        return str(pred) == str(ans)
    return None


def diff_snapshots(
    snap_a: dict[str, Any],
    snap_b: dict[str, Any],
    *,
    clip_epsilons: Sequence[float] = (0.1, 0.2),
) -> dict[str, Any]:
    """Diff two normalized snapshot views (A = reference, B = candidate) with full statistics."""
    ss_a = snap_a.get("single_step") or []
    ss_b = snap_b.get("single_step") or []
    map_b_ss = {str(r["prompt_id"]): r for r in ss_b}

    aligned_ss = [(r, map_b_ss[str(r["prompt_id"])]) for r in ss_a if str(r["prompt_id"]) in map_b_ss]

    # Single-step metrics
    n_ss = len(aligned_ss)
    decision_flips = 0
    token_flips = 0
    corr_a_list: list[bool] = []
    corr_b_list: list[bool] = []
    flip_1_to_0 = 0
    flip_0_to_1 = 0
    lp_drifts: list[float] = []
    lp_signed_drifts: list[float] = []
    matched_is_log_ratios: list[float] = []
    margins_a: list[float] = []
    flip_flags: list[bool] = []
    kl_values: list[float] = []
    kl_sources: dict[str, int] = {}
    prompt_diff_leaves: list[dict[str, Any]] = []

    for ra, rb in aligned_ss:
        pid = str(ra["prompt_id"])
        dec_a = _decision_key(ra)
        dec_b = _decision_key(rb)
        dec_flipped = dec_a != dec_b
        if dec_flipped:
            decision_flips += 1
        flip_flags.append(dec_flipped)

        tok_a = ra.get("top_token_id", ra.get("top_token"))
        tok_b = rb.get("top_token_id", rb.get("top_token"))
        tok_flipped = (tok_a != tok_b) if (tok_a is not None and tok_b is not None) else dec_flipped
        if tok_flipped:
            token_flips += 1

        ca = _extract_correctness(ra)
        cb = _extract_correctness(rb)
        if ca is not None and cb is not None:
            corr_a_list.append(ca)
            corr_b_list.append(cb)
            if ca and (not cb):
                flip_1_to_0 += 1
            elif (not ca) and cb:
                flip_0_to_1 += 1

        lpa = ra.get("top_logprob")
        lpb = rb.get("top_logprob")
        if lpa is not None and lpb is not None:
            diff_lp = float(lpb) - float(lpa)
            lp_signed_drifts.append(diff_lp)
            lp_drifts.append(abs(diff_lp))
            if not tok_flipped:
                matched_is_log_ratios.append(diff_lp)

        ma = ra.get("top2_margin")
        if ma is not None:
            margins_a.append(float(ma))

        kl_i, kl_src = _estimate_prompt_kl(ra, rb)
        if kl_src != "unavailable":
            kl_values.append(kl_i)
        kl_sources[kl_src] = kl_sources.get(kl_src, 0) + 1

        prompt_diff_leaves.append(
            {
                "prompt_id": pid,
                "decision_flipped": dec_flipped,
                "token_flipped": tok_flipped,
                "top_logprob_abs_drift": (
                    abs(float(lpb) - float(lpa))
                    if (lpa is not None and lpb is not None)
                    else None
                ),
                "margin_a": float(ma) if ma is not None else None,
            }
        )

    f_corr_ci = wilson_ci_95(decision_flips, n_ss)
    f_vocab_ci = wilson_ci_95(token_flips, n_ss)

    # Accuracy, green-benchmark illusion gap, and symmetric cancellation ratio
    has_accuracy = len(corr_a_list) > 0 and len(corr_a_list) == len(corr_b_list)
    if has_accuracy:
        n_acc = len(corr_a_list)
        acc_a = float(sum(corr_a_list) / n_acc)
        acc_b = float(sum(corr_b_list) / n_acc)
        delta_acc = acc_b - acc_a
        abs_delta_acc = abs(delta_acc)
        tot_corr_flips = flip_1_to_0 + flip_0_to_1
        f_corr_toggle = float(tot_corr_flips / n_acc)
        f_corr_toggle_ci = wilson_ci_95(tot_corr_flips, n_acc)
        hi_dir = max(flip_1_to_0, flip_0_to_1)
        lo_dir = min(flip_1_to_0, flip_0_to_1)
        sym_cancel_ratio = float(lo_dir / hi_dir) if hi_dir > 0 else 1.0
        cancelled_flip_fraction = float(2.0 * lo_dir / tot_corr_flips) if tot_corr_flips > 0 else 0.0
        illusion_gap = f_corr_ci["rate"] - abs_delta_acc
        ratio_flip_to_dacc = (
            float(f_corr_ci["rate"] / abs_delta_acc) if abs_delta_acc > 1e-12 else None
        )
        green_trap = bool(
            f_corr_ci["rate"] > 0.0
            and (
                abs_delta_acc < 0.5 * f_corr_ci["rate"]
                or (abs_delta_acc <= 0.01 and f_corr_ci["rate"] >= 0.02)
            )
        )
        accuracy_block: dict[str, Any] = {
            "available": True,
            "n_scored": n_acc,
            "acc_a": acc_a,
            "acc_b": acc_b,
            "delta_acc": delta_acc,
            "abs_delta_acc": abs_delta_acc,
            "flip_1_to_0": flip_1_to_0,
            "flip_0_to_1": flip_0_to_1,
            "correctness_toggle_count": tot_corr_flips,
            "correctness_toggle_rate": f_corr_toggle,
            "correctness_toggle_wilson_95_ci": f_corr_toggle_ci,
            "symmetric_cancellation_ratio": sym_cancel_ratio,
            "cancelled_flip_fraction": cancelled_flip_fraction,
            "illusion_gap_f_corr_minus_abs_delta_acc": illusion_gap,
            "f_corr_over_abs_delta_acc": ratio_flip_to_dacc,
            "green_benchmark_trap_detected": green_trap,
            "green_benchmark_diagnosis": (
                f"Green-benchmark trap: |Delta Acc|={abs_delta_acc:.4f} masks "
                f"F_corr={f_corr_ci['rate']:.4f} via symmetric cancellation "
                f"({flip_1_to_0} 1->0 vs {flip_0_to_1} 0->1)."
                if green_trap
                else "No green-benchmark accuracy cancellation trap detected."
            ),
        }
    else:
        accuracy_block = {"available": False}

    # Logprob drift & empirical near-tie vulnerability kappa_corr
    lp_arr = np.asarray(lp_drifts, dtype=np.float64)
    lp_signed_arr = np.asarray(lp_signed_drifts, dtype=np.float64)
    kl_arr = np.asarray(kl_values, dtype=np.float64)
    mean_kl = float(np.mean(kl_arr)) if kl_arr.size > 0 else 0.0
    kappa_corr = (
        float(f_corr_ci["rate"] / math.sqrt(mean_kl))
        if (mean_kl > 1e-14 and n_ss > 0)
        else None
    )

    margin_analysis: dict[str, Any]
    if len(margins_a) == n_ss and n_ss > 0:
        m_arr = np.asarray(margins_a, dtype=np.float64)
        fl_arr = np.asarray(flip_flags, dtype=np.bool_)
        near_01 = m_arr < 0.10
        near_025 = m_arr < 0.25
        flip_margins = m_arr[fl_arr]
        margin_analysis = {
            "available": True,
            "median_margin_all_nats": float(np.median(m_arr)),
            "median_margin_flipped_nats": (
                float(np.median(flip_margins)) if flip_margins.size > 0 else None
            ),
            "share_prompts_below_0_1_nats": float(np.mean(near_01)),
            "share_prompts_below_0_25_nats": float(np.mean(near_025)),
            "share_flips_below_0_1_nats": (
                float(np.mean(flip_margins < 0.10)) if flip_margins.size > 0 else 0.0
            ),
            "share_flips_below_0_25_nats": (
                float(np.mean(flip_margins < 0.25)) if flip_margins.size > 0 else 0.0
            ),
            "flip_rate_given_margin_below_0_1": (
                float(np.mean(fl_arr[near_01])) if int(np.sum(near_01)) > 0 else 0.0
            ),
            "flip_rate_given_margin_ge_0_1": (
                float(np.mean(fl_arr[~near_01])) if int(np.sum(~near_01)) > 0 else 0.0
            ),
        }
    else:
        margin_analysis = {"available": False}

    # Multi-step greedy chain diff & t_div distribution
    gc_a = snap_a.get("greedy_chains") or []
    gc_b = snap_b.get("greedy_chains") or []
    map_b_gc = {str(r["prompt_id"]): r for r in gc_b}
    aligned_gc = [(r, map_b_gc[str(r["prompt_id"])]) for r in gc_a if str(r["prompt_id"]) in map_b_gc]

    prefix_is_log_ratios: list[float] = []
    prefix_lp_drifts: list[float] = []
    if aligned_gc:
        t_divs: list[int] = []
        div_margins: list[float] = []
        seq_lens: list[int] = []
        for ga, gb in aligned_gc:
            ids_a = ga.get("token_ids", ga.get("tokens")) or []
            ids_b = gb.get("token_ids", gb.get("tokens")) or []
            lps_a = ga.get("token_logprobs") or []
            lps_b = gb.get("token_logprobs") or []
            m_a = ga.get("top2_margins", ga.get("margins_nats"))
            n_tok = min(len(ids_a), len(ids_b))
            seq_lens.append(n_tok)
            first_div: int | None = None
            for t in range(n_tok):
                if ids_a[t] != ids_b[t]:
                    first_div = t
                    if m_a is not None and t < len(m_a):
                        div_margins.append(float(m_a[t]))
                    break
                if t < len(lps_a) and t < len(lps_b):
                    dl = float(lps_b[t]) - float(lps_a[t])
                    prefix_is_log_ratios.append(dl)
                    prefix_lp_drifts.append(abs(dl))
            if first_div is not None:
                t_divs.append(first_div)

        n_gc = len(aligned_gc)
        n_div = len(t_divs)
        t_div_arr = np.asarray(t_divs, dtype=np.float64)
        buckets = {
            "step_0": int(sum(1 for t in t_divs if t == 0)),
            "steps_1_7": int(sum(1 for t in t_divs if 1 <= t <= 7)),
            "steps_8_15": int(sum(1 for t in t_divs if 8 <= t <= 15)),
            "steps_16_31": int(sum(1 for t in t_divs if 16 <= t <= 31)),
            "steps_32_plus": int(sum(1 for t in t_divs if t >= 32)),
        }
        multistep_block: dict[str, Any] = {
            "available": True,
            "num_sequences": n_gc,
            "tokens_per_sequence_median": float(np.median(seq_lens)) if seq_lens else 0.0,
            "diverged_sequences": n_div,
            "trajectory_divergence_rate": float(n_div / n_gc),
            "trajectory_divergence_wilson_95_ci": wilson_ci_95(n_div, n_gc),
            "exact_match_rate": float((n_gc - n_div) / n_gc),
            "t_div_distribution": (
                {
                    "min": int(np.min(t_div_arr)),
                    "p25": float(np.percentile(t_div_arr, 25)),
                    "median": float(np.percentile(t_div_arr, 50)),
                    "mean": float(np.mean(t_div_arr)),
                    "p75": float(np.percentile(t_div_arr, 75)),
                    "p95": float(np.percentile(t_div_arr, 95)),
                    "max": int(np.max(t_div_arr)),
                    "buckets": buckets,
                }
                if n_div > 0
                else {"min": None, "median": None, "mean": None, "max": None, "buckets": buckets}
            ),
            "margin_at_div_median_nats": (
                float(np.median(div_margins)) if div_margins else None
            ),
            "share_splits_below_0_1_nats": (
                float(np.mean(np.asarray(div_margins) < 0.10)) if div_margins else 0.0
            ),
            "aligned_prefix_logprob_drift": _percentiles(
                np.asarray(prefix_lp_drifts, dtype=np.float64)
            ),
        }
    else:
        multistep_block = {"available": False}

    # Importance-sampling clip distortion across matched tokens (prefix tokens if available, else single-step)
    is_log_source = prefix_is_log_ratios if prefix_is_log_ratios else matched_is_log_ratios
    is_log_arr = np.asarray(is_log_source, dtype=np.float64)
    is_ratios = np.exp(np.clip(is_log_arr, -500.0, 500.0)) if is_log_arr.size > 0 else np.array([])
    is_dev = np.abs(is_ratios - 1.0) if is_ratios.size > 0 else np.array([])
    is_clip_rates: dict[str, Any] = {
        "source": "greedy_aligned_prefix" if prefix_is_log_ratios else "single_step_matched_top1",
        "n_matched_tokens": int(is_log_arr.size),
        "p99_abs_ratio_deviation": float(np.percentile(is_dev, 99)) if is_dev.size > 0 else 0.0,
    }
    for eps in clip_epsilons:
        eps_f = float(eps)
        clipped = int(np.sum(is_dev > eps_f)) if is_dev.size > 0 else 0
        rate = float(clipped / is_dev.size) if is_dev.size > 0 else 0.0
        is_clip_rates[f"eps_{eps_f:g}"] = {
            "epsilon": eps_f,
            "clipped_count": clipped,
            "clip_rate": rate,
        }

    return {
        "audit_type": "cross_silicon_endpoint_diff",
        "arm_a": snap_a.get("metadata", {}),
        "arm_b": snap_b.get("metadata", {}),
        "single_step": {
            "n_aligned_prompts": n_ss,
            "f_corr": f_corr_ci["rate"],
            "f_corr_wilson_95_ci": f_corr_ci,
            "f_vocab": f_vocab_ci["rate"],
            "f_vocab_wilson_95_ci": f_vocab_ci,
            "accuracy_and_illusion": accuracy_block,
            "top1_logprob_abs_drift": _percentiles(lp_arr),
            "top1_logprob_signed_mean": float(np.mean(lp_signed_arr)) if lp_signed_arr.size > 0 else 0.0,
            "kl_summary": {
                "mean_kl_nats": mean_kl,
                "p99_kl_nats": float(np.percentile(kl_arr, 99)) if kl_arr.size > 0 else 0.0,
                "sources": kl_sources,
                "kappa_corr": kappa_corr,
            },
            "near_tie_margin_analysis": margin_analysis,
        },
        "multistep_greedy": multistep_block,
        "is_clip_distortion": is_clip_rates,
        "merkle_prompt_leaves": prompt_diff_leaves,
    }


# ---------------------------------------------------------------------------
# Explicit CI Pass / Fail Gate Evaluation
# ---------------------------------------------------------------------------


def evaluate_ci_gate(
    diff_report: dict[str, Any],
    *,
    max_flip_rate: float | None = 0.01,
    max_p99_logprob_drift: float | None = 0.05,
    max_is_clip_rate: float | None = 0.01,
    clip_eps: float = 0.1,
    max_traj_div_rate: float | None = None,
) -> dict[str, Any]:
    """Evaluate explicit CI thresholds and return PASS (exit 0) or QUARANTINED (exit 1)."""
    checks: list[dict[str, Any]] = []

    if max_flip_rate is not None:
        obs_flip = float(diff_report["single_step"]["f_corr"])
        checks.append(
            {
                "metric": "single_step_f_corr",
                "observed": obs_flip,
                "threshold": float(max_flip_rate),
                "comparator": "<=",
                "passed": bool(obs_flip <= float(max_flip_rate)),
            }
        )

    if max_p99_logprob_drift is not None:
        obs_p99 = float(diff_report["single_step"]["top1_logprob_abs_drift"]["p99"])
        checks.append(
            {
                "metric": "p99_top1_logprob_drift",
                "observed": obs_p99,
                "threshold": float(max_p99_logprob_drift),
                "comparator": "<=",
                "passed": bool(obs_p99 <= float(max_p99_logprob_drift)),
            }
        )

    if max_is_clip_rate is not None:
        eps_key = f"eps_{float(clip_eps):g}"
        clip_entry = diff_report["is_clip_distortion"].get(eps_key)
        if clip_entry is None:
            # Compute fallback from eps_0.1 if non-standard eps requested
            clip_entry = diff_report["is_clip_distortion"]["eps_0.1"]
        obs_clip = float(clip_entry["clip_rate"])
        checks.append(
            {
                "metric": f"is_clip_rate_{eps_key}",
                "observed": obs_clip,
                "threshold": float(max_is_clip_rate),
                "comparator": "<=",
                "passed": bool(obs_clip <= float(max_is_clip_rate)),
            }
        )

    if max_traj_div_rate is not None and diff_report["multistep_greedy"].get("available"):
        obs_tdiv = float(diff_report["multistep_greedy"]["trajectory_divergence_rate"])
        checks.append(
            {
                "metric": "multistep_trajectory_divergence_rate",
                "observed": obs_tdiv,
                "threshold": float(max_traj_div_rate),
                "comparator": "<=",
                "passed": bool(obs_tdiv <= float(max_traj_div_rate)),
            }
        )

    failed = [c for c in checks if not c["passed"]]
    passed_all = len(failed) == 0
    return {
        "verdict": "PASS" if passed_all else "QUARANTINED",
        "passed": passed_all,
        "exit_code": 0 if passed_all else 1,
        "failed_checks": [c["metric"] for c in failed],
        "checks": checks,
    }


def seal_diff_report(
    report: dict[str, Any],
    *,
    artifact_kind: str = "cross_silicon_diff_gate",
    seed32: bytes | None = None,
) -> dict[str, Any]:
    """Seal a diff or CI-gate report with Ed25519 + RFC 6962 Merkle over prompt leaves."""
    leaves: list[dict[str, Any]] = [
        {
            "kind": "summary",
            "f_corr": report["single_step"]["f_corr"],
            "p99_top1_logprob_drift": report["single_step"]["top1_logprob_abs_drift"]["p99"],
            "ci_verdict": report.get("ci_gate", {}).get("verdict"),
        }
    ]
    for item in report.get("merkle_prompt_leaves", []):
        leaves.append(item)
    payload_clean = {k: v for k, v in report.items() if k != "merkle_prompt_leaves"}
    return seal_artifact(
        payload_clean,
        artifact_kind=artifact_kind,
        leaf_records=leaves,
        seed32=seed32,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoints (`arithseal diff` and `arithseal ci-gate`)
# ---------------------------------------------------------------------------


def _load_or_query_pair(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.snapshot_a and args.snapshot_b:
        snap_a = load_snapshot(args.snapshot_a, arm=args.arm_a)
        snap_b = load_snapshot(args.snapshot_b, arm=args.arm_b)
        return snap_a, snap_b

    if args.endpoint_a and args.endpoint_b:
        mc = build_mc_prompts(args.n_mc) if args.n_mc > 0 else []
        gen = build_autoregressive_prompts(args.n_gen) if args.n_gen > 0 else []
        snap_a = collect_openai_endpoint_snapshot(
            args.endpoint_a,
            model=args.model_a or "default",
            api_key=args.api_key_a,
            api_style=args.api_style,
            mc_prompts=mc,
            gen_prompts=gen,
            gen_tokens=args.gen_tokens,
            timeout_s=args.timeout,
            seed=args.seed,
            label=args.arm_a or "endpoint_a",
        )
        snap_b = collect_openai_endpoint_snapshot(
            args.endpoint_b,
            model=args.model_b or args.model_a or "default",
            api_key=args.api_key_b,
            api_style=args.api_style,
            mc_prompts=mc,
            gen_prompts=gen,
            gen_tokens=args.gen_tokens,
            timeout_s=args.timeout,
            seed=args.seed,
            label=args.arm_b or "endpoint_b",
        )
        if args.save_snapshot_a:
            write_sealed_receipt(args.save_snapshot_a, snap_a)
        if args.save_snapshot_b:
            write_sealed_receipt(args.save_snapshot_b, snap_b)
        return snap_a, snap_b

    raise ValueError(
        "Provide either (--snapshot-a and --snapshot-b) or (--endpoint-a and --endpoint-b)"
    )


def _run_diff_or_gate(args: argparse.Namespace, *, enforce_gate: bool) -> int:
    try:
        snap_a, snap_b = _load_or_query_pair(args)
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    clip_eps_list = (0.1, 0.2)
    if getattr(args, "clip_eps", 0.1) not in clip_eps_list:
        clip_eps_list = (0.1, 0.2, float(args.clip_eps))

    report = diff_snapshots(snap_a, snap_b, clip_epsilons=clip_eps_list)

    exit_code = 0
    if enforce_gate or any(
        v is not None
        for v in (
            args.max_flip_rate,
            args.max_p99_logprob_drift,
            args.max_is_clip_rate,
            args.max_traj_div_rate,
        )
    ):
        gate = evaluate_ci_gate(
            report,
            max_flip_rate=(
                args.max_flip_rate
                if args.max_flip_rate is not None
                else (0.01 if enforce_gate else None)
            ),
            max_p99_logprob_drift=(
                args.max_p99_logprob_drift
                if args.max_p99_logprob_drift is not None
                else (0.05 if enforce_gate else None)
            ),
            max_is_clip_rate=(
                args.max_is_clip_rate
                if args.max_is_clip_rate is not None
                else (0.01 if enforce_gate else None)
            ),
            clip_eps=getattr(args, "clip_eps", 0.1),
            max_traj_div_rate=args.max_traj_div_rate,
        )
        report["ci_gate"] = gate
        exit_code = int(gate["exit_code"])

    kind = "ci_migration_gate" if enforce_gate else "cross_silicon_diff"
    if args.seal:
        out_obj = seal_diff_report(report, artifact_kind=kind)
    else:
        out_obj = {k: v for k, v in report.items() if k != "merkle_prompt_leaves"}

    if args.output:
        out_path = write_sealed_receipt(args.output, out_obj)
        status_str = ""
        if "ci_gate" in report:
            status_str = f" | verdict={report['ci_gate']['verdict']}"
        extra = f" | merkle_root={out_obj['merkle_root_sha256']}" if args.seal else ""
        print(f"Report written to {out_path}{status_str}{extra}")
    else:
        print(json.dumps(out_obj, indent=2))

    return exit_code


def _cmd_diff(args: argparse.Namespace) -> int:
    return _run_diff_or_gate(args, enforce_gate=False)


def _cmd_ci_gate(args: argparse.Namespace) -> int:
    return _run_diff_or_gate(args, enforce_gate=True)


def _add_shared_diff_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--snapshot-a", help="Path to reference snapshot JSON (arm A)")
    parser.add_argument("--snapshot-b", help="Path to candidate snapshot JSON (arm B)")
    parser.add_argument("--arm-a", help="Arm name inside multi-arm snapshot A (or label for endpoint A)")
    parser.add_argument("--arm-b", help="Arm name inside multi-arm snapshot B (or label for endpoint B)")
    parser.add_argument("--endpoint-a", help="OpenAI-compatible HTTP endpoint URL for arm A")
    parser.add_argument("--endpoint-b", help="OpenAI-compatible HTTP endpoint URL for arm B")
    parser.add_argument("--api-key-a", default=None, help="Optional Bearer API key for endpoint A")
    parser.add_argument("--api-key-b", default=None, help="Optional Bearer API key for endpoint B")
    parser.add_argument("--model-a", default=None, help="Model name sent to endpoint A")
    parser.add_argument("--model-b", default=None, help="Model name sent to endpoint B")
    parser.add_argument(
        "--api-style",
        choices=("chat", "completions"),
        default="chat",
        help="OpenAI HTTP payload format when base URL does not specify path",
    )
    parser.add_argument("--n-mc", type=int, default=32, help="Number of deterministic MC prompts for live HTTP mode")
    parser.add_argument("--n-gen", type=int, default=0, help="Number of multi-step greedy prompts for live HTTP mode")
    parser.add_argument("--gen-tokens", type=int, default=32, help="Greedy tokens per prompt in live HTTP mode")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP request timeout in seconds")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-snapshot-a", help="Optional path to save live endpoint A snapshot JSON")
    parser.add_argument("--save-snapshot-b", help="Optional path to save live endpoint B snapshot JSON")
    parser.add_argument("--max-flip-rate", type=float, default=None, help="Max allowed single-step F_corr")
    parser.add_argument(
        "--max-p99-logprob-drift",
        type=float,
        default=None,
        help="Max allowed P99 top-1 logprob absolute drift in nats",
    )
    parser.add_argument(
        "--max-is-clip-rate",
        type=float,
        default=None,
        help="Max allowed matched-token IS clip distortion rate",
    )
    parser.add_argument("--clip-eps", type=float, default=0.1, help="IS clipping epsilon (default: 0.1)")
    parser.add_argument(
        "--max-traj-div-rate",
        type=float,
        default=None,
        help="Optional max allowed multi-step trajectory divergence rate",
    )
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Seal JSON output with Ed25519 + RFC 6962 Merkle receipt",
    )
    parser.add_argument("-o", "--output", help="Path to write JSON report or sealed receipt")


def register_diff_gate_subparsers(subparsers: Any) -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Register `diff` and `ci-gate` subcommands onto an existing ArithSeal CLI parser."""
    p_diff = subparsers.add_parser(
        "diff",
        help="Diff two OpenAI-compatible HTTP endpoints or saved cross-silicon JSON snapshots",
    )
    _add_shared_diff_args(p_diff)
    p_diff.set_defaults(func=_cmd_diff)

    p_gate = subparsers.add_parser(
        "ci-gate",
        help="Run CI pass/fail migration gate across endpoints or snapshots (exit 0=PASS, 1=QUARANTINED)",
    )
    _add_shared_diff_args(p_gate)
    p_gate.set_defaults(func=_cmd_ci_gate)
    return p_diff, p_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arithseal-diff-gate",
        description="ArithSeal Cross-Endpoint / Cross-Silicon Diff & CI Migration Gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_diff_gate_subparsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
