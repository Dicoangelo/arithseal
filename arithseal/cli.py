"""ArithSeal CLI entrypoint exposing probe, audit, gate, and verify-receipt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from arithseal import __version__
from arithseal.audit import run_qwen25_full_audit_and_gate, run_tiny_transformer_audit
from arithseal.diff_gate import register_diff_gate_subparsers
from arithseal.probe import run_silicon_probe
from arithseal.receipts import (
    load_and_verify_receipt,
    seal_artifact,
    write_sealed_receipt,
)
from arithseal.rl_audit import register_rl_audit_subparser


def _cmd_probe(args: argparse.Namespace) -> int:
    k_vals = tuple(int(x) for x in args.k_values.split(",") if x.strip())
    payload = run_silicon_probe(
        k_values=k_vals,
        include_datacenter_sims=not args.no_datacenter,
        seed=args.seed,
    )
    leaves = [
        {"backend": name, "eps_hw_max_k": data["eps_hw_max_k"]}
        for name, data in sorted(payload["local_backends"].items())
    ]
    if "datacenter_simulators_fp16" in payload:
        leaves.append(
            {
                "datacenter_fp16": payload["datacenter_simulators_fp16"][
                    "bias_hierarchy_at_max_k"
                ]
            }
        )
    receipt = seal_artifact(
        payload,
        artifact_kind="silicon_fingerprint",
        leaf_records=leaves,
    )
    if args.output:
        out_path = write_sealed_receipt(args.output, receipt)
        print(
            f"Sealed silicon fingerprint written to {out_path} "
            f"(merkle_root={receipt['merkle_root_sha256']})"
        )
    else:
        print(json.dumps(receipt, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.synthetic:
        payload = run_tiny_transformer_audit(seed=args.seed)
        leaves = [
            {"arm": k, "f_vocab": v["full_vocab"]["f_vocab"]}
            for k, v in sorted(payload["single_step_arms"].items())
        ]
        receipt = seal_artifact(payload, artifact_kind="llm_flip_audit_synthetic", leaf_records=leaves)
        if args.output:
            out_path = write_sealed_receipt(args.output, receipt)
            print(f"Sealed synthetic audit written to {out_path} (merkle_root={receipt['merkle_root_sha256']})")
        else:
            print(json.dumps(receipt, indent=2))
        return 0

    audit_payload, gate_payload = run_qwen25_full_audit_and_gate(
        model_id=args.model,
        n_mc=args.n_mc,
        n_gen=args.n_gen,
        gen_tokens=args.gen_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=not args.quiet,
        snapshot_output=args.snapshot_output,
        torch_cache_dir=args.torch_cache_dir,
    )
    audit_leaves = [
        {
            "arm": k,
            "mc_f_corr": v["mc_4way"]["f_corr"],
            "mc_mean_kl": v["mc_4way"]["mean_kl"],
            "vocab_f": v["full_vocab"]["f_vocab"],
        }
        for k, v in sorted(audit_payload["single_step_flip_law_arms"].items())
    ]
    audit_receipt = seal_artifact(
        audit_payload, artifact_kind="llm_flip_audit", leaf_records=audit_leaves
    )
    if args.output:
        out_path = write_sealed_receipt(args.output, audit_receipt)
        print(f"Sealed LLM flip audit written to {out_path} (merkle_root={audit_receipt['merkle_root_sha256']})")
    else:
        print(json.dumps(audit_receipt, indent=2))

    if args.gate_output:
        gate_leaves = [
            {"criterion": k, "verdict": v["verdict"]}
            for k, v in sorted(gate_payload["kill_criteria_verdicts"].items())
        ]
        gate_receipt = seal_artifact(
            gate_payload, artifact_kind="margin_gate_eval", leaf_records=gate_leaves
        )
        g_path = write_sealed_receipt(args.gate_output, gate_receipt)
        print(f"Sealed margin gate eval written to {g_path} (merkle_root={gate_receipt['merkle_root_sha256']})")
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    if args.synthetic:
        res = run_tiny_transformer_audit(seed=args.seed)
        payload: dict[str, Any] = {
            "mode": "synthetic_tiny_transformer",
            "margin_gate_s1_to_q32": res["margin_gate_s1_to_q32"],
            "q32_vs_nonlinear_attribution": res["q32_vs_nonlinear_attribution"],
        }
        receipt = seal_artifact(payload, artifact_kind="margin_gate_eval_synthetic")
        if args.output:
            out_path = write_sealed_receipt(args.output, receipt)
            print(f"Sealed synthetic margin gate written to {out_path} (merkle_root={receipt['merkle_root_sha256']})")
        else:
            print(json.dumps(receipt, indent=2))
        return 0

    _, gate_payload = run_qwen25_full_audit_and_gate(
        model_id=args.model,
        n_mc=args.n_mc,
        n_gen=args.n_gen,
        gen_tokens=args.gen_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=not args.quiet,
    )
    gate_leaves = [
        {"criterion": k, "verdict": v["verdict"]}
        for k, v in sorted(gate_payload["kill_criteria_verdicts"].items())
    ]
    receipt = seal_artifact(gate_payload, artifact_kind="margin_gate_eval", leaf_records=gate_leaves)
    if args.output:
        out_path = write_sealed_receipt(args.output, receipt)
        print(f"Sealed margin gate eval written to {out_path} (merkle_root={receipt['merkle_root_sha256']})")
    else:
        print(json.dumps(receipt, indent=2))
    return 0


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"ERROR: Receipt file not found: {path}", file=sys.stderr)
        return 2
    res = load_and_verify_receipt(path)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        status = "VALID" if res.valid else "INVALID"
        print(
            f"[{status}] {path.name} | kind={res.artifact_kind} | "
            f"leaves={res.leaf_count} | verify_ms={res.verify_ms:.3f} | "
            f"merkle_root={res.merkle_root_sha256[:16]}... | reason={res.reason}"
        )
    return 0 if res.valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arithseal",
        description=(
            "ArithSeal: cross-silicon matrix-core fingerprinting, associative Q32 arithmetic, "
            "margin-gated LLM escalation, and Ed25519/Merkle determinism receipts."
        ),
    )
    parser.add_argument("--version", action="version", version=f"arithseal {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Fingerprint local silicon backends and datacenter matrix cores")
    p_probe.add_argument(
        "--k-values",
        default="100,1000,10000,100000,1000000",
        help="Comma-separated dot-product lengths k (default: 100,1000,10000,100000,1000000)",
    )
    p_probe.add_argument("--no-datacenter", action="store_true", help="Skip B200/XMX/MI300X simulators")
    p_probe.add_argument("--seed", type=int, default=2026)
    p_probe.add_argument("-o", "--output", help="Path to write sealed JSON receipt")
    p_probe.set_defaults(func=_cmd_probe)

    p_audit = sub.add_parser("audit", help="Run LLM flip-law, autoregressive chain, and Q32 attribution audit")
    p_audit.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p_audit.add_argument("--n-mc", type=int, default=256)
    p_audit.add_argument("--n-gen", type=int, default=64)
    p_audit.add_argument("--gen-tokens", type=int, default=64)
    p_audit.add_argument("--batch-size", type=int, default=16)
    p_audit.add_argument("--seed", type=int, default=2026)
    p_audit.add_argument("--synthetic", action="store_true", help="Run fast tiny deterministic Transformer audit")
    p_audit.add_argument("--quiet", action="store_true")
    p_audit.add_argument("-o", "--output", help="Path to write sealed audit JSON receipt")
    p_audit.add_argument("--gate-output", help="Optional path to also write sealed margin-gate JSON receipt")
    p_audit.add_argument("--snapshot-output", help="Optional path to export cross-vendor snapshot JSON")
    p_audit.add_argument("--torch-cache-dir", help="Optional directory to cache isolated PyTorch phase outputs")
    p_audit.set_defaults(func=_cmd_audit)

    p_gate = sub.add_parser("gate", help="Run margin-gated associative escalation and K1-K4 evaluation")
    p_gate.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p_gate.add_argument("--n-mc", type=int, default=256)
    p_gate.add_argument("--n-gen", type=int, default=64)
    p_gate.add_argument("--gen-tokens", type=int, default=64)
    p_gate.add_argument("--batch-size", type=int, default=16)
    p_gate.add_argument("--seed", type=int, default=2026)
    p_gate.add_argument("--synthetic", action="store_true", help="Run fast tiny deterministic Transformer gate")
    p_gate.add_argument("--quiet", action="store_true")
    p_gate.add_argument("-o", "--output", help="Path to write sealed margin-gate JSON receipt")
    p_gate.set_defaults(func=_cmd_gate)

    p_ver = sub.add_parser("verify-receipt", help="Offline verify an Ed25519 + RFC 6962 Merkle receipt")
    p_ver.add_argument("path", help="Path to sealed receipt JSON file")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON verification result")
    p_ver.set_defaults(func=_cmd_verify_receipt)

    register_rl_audit_subparser(sub)
    register_diff_gate_subparsers(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
