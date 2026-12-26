"""Tests for RFC 8785 JCS + RFC 6962 Merkle + RFC 8032 Ed25519 receipts."""

from __future__ import annotations

import copy
import json

import pytest

from arithseal.receipts import (
    canonicalize_json,
    generate_ed25519_keypair,
    load_and_verify_receipt,
    merkle_inclusion_proof,
    merkle_root_sha256,
    seal_artifact,
    verify_merkle_inclusion,
    verify_receipt,
    write_sealed_receipt,
)


def test_jcs_canonicalization_deterministic_and_utf16_sorted() -> None:
    obj_a = {"b": 1.0, "a": -0.0, "nested": {"z": True, "m": [3, 2, 1]}}
    obj_b = {"nested": {"m": [3, 2, 1], "z": True}, "a": 0, "b": 1}
    assert canonicalize_json(obj_a) == canonicalize_json(obj_b)
    assert canonicalize_json(obj_a) == b'{"a":0,"b":1,"nested":{"m":[3,2,1],"z":true}}'


def test_jcs_rejects_non_finite_floats() -> None:
    with pytest.raises(ValueError):
        canonicalize_json({"x": float("nan")})
    with pytest.raises(ValueError):
        canonicalize_json({"x": float("inf")})


def test_rfc6962_merkle_root_and_inclusion_proofs() -> None:
    leaves = [f"leaf-{i}".encode("utf-8") for i in range(7)]
    root = merkle_root_sha256(leaves)
    assert len(root) == 64
    for idx, leaf in enumerate(leaves):
        path = merkle_inclusion_proof(leaves, idx)
        assert verify_merkle_inclusion(leaf, idx, len(leaves), path, root)
        # 1-byte tamper in leaf must fail inclusion
        tampered = bytes([leaf[0] ^ 0x01]) + leaf[1:]
        assert not verify_merkle_inclusion(tampered, idx, len(leaves), path, root)


def test_seal_and_verify_receipt_under_5ms_and_1byte_tamper_rejection(tmp_path) -> None:
    priv, _ = generate_ed25519_keypair(seed32=b"arithseal-deterministic-test-key")
    payload = {
        "model": "Qwen/Qwen2.5-1.5B",
        "tau_nats": 0.10,
        "escalation_rate": 0.085,
        "flips_eliminated": 0.95,
    }
    leaves = [{"step": i, "margin": 0.05 * i} for i in range(5)]
    receipt = seal_artifact(
        payload,
        artifact_kind="margin_gate_eval",
        leaf_records=leaves,
        private_key=priv,
    )

    out_path = write_sealed_receipt(tmp_path / "sealed.json", receipt)
    # Take median across 5 verifications to avoid single-call OS scheduler jitter under load
    runs = [load_and_verify_receipt(out_path) for _ in range(5)]
    res = runs[0]
    median_ms = sorted(r.verify_ms for r in runs)[2]
    assert res.valid is True
    assert res.reason == "ok"
    assert median_ms < 5.0
    assert res.leaf_count == 5

    # 1. Tamper 1 byte in payload value
    bad_payload = copy.deepcopy(receipt)
    bad_payload["payload"]["tau_nats"] = 0.11
    r1 = verify_receipt(bad_payload)
    assert not r1.valid
    assert "payload_sha256" in r1.reason

    # 2. Tamper 1 byte in Merkle leaf
    bad_leaf = copy.deepcopy(receipt)
    bad_leaf["merkle_leaves"][2]["step"] = 999
    r2 = verify_receipt(bad_leaf)
    assert not r2.valid
    assert "merkle_root_sha256" in r2.reason

    # 3. Tamper 1 bit in Ed25519 signature
    bad_sig = copy.deepcopy(receipt)
    sig_bytes = bytearray.fromhex(bad_sig["signature_hex"])
    sig_bytes[0] ^= 0x01
    bad_sig["signature_hex"] = sig_bytes.hex()
    r3 = verify_receipt(bad_sig)
    assert not r3.valid
    assert "Ed25519" in r3.reason

    # 4. Tamper timestamp header
    bad_ts = copy.deepcopy(receipt)
    bad_ts["created_utc"] = "2026-12-26T00:00:00Z"
    r4 = verify_receipt(bad_ts)
    assert not r4.valid

    # Verify JSON round-trip stays valid
    reloaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert verify_receipt(reloaded).valid is True
