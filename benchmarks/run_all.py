"""Run the full ArithSeal v0.1 benchmark suite and seal all three JSON receipts."""

from __future__ import annotations

from pathlib import Path

from arithseal.cli import main as cli_main


def main() -> int:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    probe_path = results_dir / "silicon_fingerprint_sealed.json"
    audit_path = results_dir / "llm_flip_audit_sealed.json"
    gate_path = results_dir / "margin_gate_eval_sealed.json"
    snapshot_path = results_dir / "apple_m1pro_arithseal_snapshot.json"

    rc = cli_main(
        [
            "probe",
            "--k-values",
            "100,1000,10000,100000,1000000",
            "-o",
            str(probe_path),
        ]
    )
    if rc != 0:
        return rc

    rc = cli_main(
        [
            "audit",
            "--model",
            "Qwen/Qwen2.5-1.5B",
            "--n-mc",
            "256",
            "--n-gen",
            "64",
            "--gen-tokens",
            "64",
            "-o",
            str(audit_path),
            "--gate-output",
            str(gate_path),
            "--snapshot-output",
            str(snapshot_path),
        ]
    )
    if rc != 0:
        return rc

    for p in (probe_path, audit_path, gate_path):
        rc = cli_main(["verify-receipt", str(p)])
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
