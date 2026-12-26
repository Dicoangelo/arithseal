"""Cryptographic determinism receipts: RFC 8785 JCS + RFC 6962 Merkle + RFC 8032 Ed25519."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

RECEIPT_SCHEMA = "arithseal.receipt.v1"


def _utf16_sort_key(text: str) -> bytes:
    """RFC 8785 Section 3.2.3 property name ordering by UTF-16BE code units."""
    return text.encode("utf-16-be")


def _format_jcs_number(value: int | float) -> str:
    """Serialize finite numbers deterministically per RFC 8785 Section 3.2.2.3."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float cannot be canonicalized in RFC 8785 JCS: {value!r}")
    if value == 0.0:
        return "0"
    # Match ECMAScript Number.prototype.toString / RFC 8785 rules for finite IEEE-754 doubles
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if 1e-6 <= abs_val < 1e21 and abs_val.is_integer():
        return f"{sign}{int(abs_val)}"
    raw = repr(abs_val)
    if "e" in raw or "E" in raw:
        mantissa, exp_str = raw.lower().split("e")
        exp = int(exp_str)
        if mantissa.endswith(".0"):
            mantissa = mantissa[:-2]
        elif "." in mantissa:
            mantissa = mantissa.rstrip("0").rstrip(".")
        if -6 <= exp < 21:
            digits = mantissa.replace(".", "")
            frac_len = len(mantissa.split(".")[1]) if "." in mantissa else 0
            point_pos = len(digits) - frac_len + exp
            if point_pos <= 0:
                return f"{sign}0.{'0' * (-point_pos)}{digits}".rstrip("0").rstrip(".")
            if point_pos >= len(digits):
                return f"{sign}{digits}{'0' * (point_pos - len(digits))}"
            return f"{sign}{digits[:point_pos]}.{digits[point_pos:]}"
        exp_sign = "+" if exp >= 0 else "-"
        return f"{sign}{mantissa}e{exp_sign}{abs(exp)}"
    if raw.endswith(".0"):
        raw = raw[:-2]
    return f"{sign}{raw}"


_JSON_ENCODE_STR = json.encoder.encode_basestring


def _encode_jcs_into(obj: Any, out: list[str]) -> None:
    """Append RFC 8785 canonical JSON tokens directly into list buffer for sub-ms speed."""
    if obj is None:
        out.append("null")
        return
    t = type(obj)
    if t is str:
        out.append(_JSON_ENCODE_STR(obj))
        return
    if t is bool:
        out.append("true" if obj else "false")
        return
    if t is int:
        out.append(str(obj))
        return
    if t is float:
        out.append(_format_jcs_number(obj))
        return
    if t is dict:
        out.append("{")
        items = sorted(obj.items(), key=lambda kv: _utf16_sort_key(str(kv[0])))
        first = True
        for k, v in items:
            if not first:
                out.append(",")
            first = False
            out.append(_JSON_ENCODE_STR(str(k)))
            out.append(":")
            _encode_jcs_into(v, out)
        out.append("}")
        return
    if t is list or t is tuple:
        out.append("[")
        first = True
        for item in obj:
            if not first:
                out.append(",")
            first = False
            _encode_jcs_into(item, out)
        out.append("]")
        return
    if isinstance(obj, bool):
        out.append("true" if obj else "false")
        return
    if isinstance(obj, (int, float)):
        out.append(_format_jcs_number(obj))
        return
    if isinstance(obj, str):
        out.append(_JSON_ENCODE_STR(obj))
        return
    if isinstance(obj, dict):
        out.append("{")
        items = sorted(obj.items(), key=lambda kv: _utf16_sort_key(str(kv[0])))
        first = True
        for k, v in items:
            if not first:
                out.append(",")
            first = False
            out.append(_JSON_ENCODE_STR(str(k)))
            out.append(":")
            _encode_jcs_into(v, out)
        out.append("}")
        return
    if isinstance(obj, (list, tuple)):
        out.append("[")
        first = True
        for item in obj:
            if not first:
                out.append(",")
            first = False
            _encode_jcs_into(item, out)
        out.append("]")
        return
    if hasattr(obj, "item") and callable(obj.item):
        _encode_jcs_into(obj.item(), out)
        return
    if hasattr(obj, "tolist") and callable(obj.tolist):
        _encode_jcs_into(obj.tolist(), out)
        return
    raise TypeError(f"Unsupported type for RFC 8785 JCS canonicalization: {type(obj).__name__}")


def _encode_jcs(obj: Any) -> str:
    """Recursively encode a Python JSON value into an RFC 8785 canonical JSON string."""
    buf: list[str] = []
    _encode_jcs_into(obj, buf)
    return "".join(buf)


def canonicalize_json(obj: Any) -> bytes:
    """Return UTF-8 RFC 8785 canonical JSON bytes."""
    return _encode_jcs(obj).encode("utf-8")


def _largest_power_of_two_less_than(n: int) -> int:
    """Return the largest power of two strictly less than n (RFC 6962 Section 2.1)."""
    if n <= 1:
        return 0
    return 1 << ((n - 1).bit_length() - 1)


def merkle_leaf_hash(data: bytes) -> bytes:
    """RFC 6962 leaf hash: SHA256(0x00 || data)."""
    return hashlib.sha256(b"\x00" + data).digest()


def merkle_node_hash(left: bytes, right: bytes) -> bytes:
    """RFC 6962 interior node hash: SHA256(0x01 || left || right)."""
    return hashlib.sha256(b"\x01" + left + right).digest()


def _merkle_tree_hash(leaves: Sequence[bytes]) -> bytes:
    n = len(leaves)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return merkle_leaf_hash(leaves[0])
    k = _largest_power_of_two_less_than(n)
    return merkle_node_hash(_merkle_tree_hash(leaves[:k]), _merkle_tree_hash(leaves[k:]))


def merkle_root_sha256(leaves: Sequence[bytes]) -> str:
    """Compute hex-encoded RFC 6962 Merkle Tree Hash over raw byte leaves."""
    return _merkle_tree_hash(leaves).hex()


def merkle_inclusion_proof(leaves: Sequence[bytes], index: int) -> list[str]:
    """Compute an RFC 6962 audit path (hex sibling hashes) for leaf at index."""
    n = len(leaves)
    if index < 0 or index >= n:
        raise IndexError(f"Leaf index {index} out of range for {n} leaves")

    def _path(m: int, sub_leaves: Sequence[bytes]) -> list[bytes]:
        size = len(sub_leaves)
        if size <= 1:
            return []
        k = _largest_power_of_two_less_than(size)
        if m < k:
            return _path(m, sub_leaves[:k]) + [_merkle_tree_hash(sub_leaves[k:])]
        return _path(m - k, sub_leaves[k:]) + [_merkle_tree_hash(sub_leaves[:k])]

    return [h.hex() for h in _path(index, leaves)]


def verify_merkle_inclusion(
    leaf_data: bytes,
    index: int,
    tree_size: int,
    audit_path_hex: Sequence[str],
    expected_root_hex: str,
) -> bool:
    """Verify an RFC 6962 Merkle inclusion proof against expected_root_hex."""
    if index < 0 or index >= tree_size:
        return False
    node = merkle_leaf_hash(leaf_data)
    fn = index
    sn = tree_size - 1
    for sibling_hex in audit_path_hex:
        try:
            sibling = bytes.fromhex(sibling_hex)
        except ValueError:
            return False
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            node = merkle_node_hash(sibling, node)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            node = merkle_node_hash(node, sibling)
        fn >>= 1
        sn >>= 1
    return sn == 0 and node.hex() == expected_root_hex


def generate_ed25519_keypair(seed32: bytes | None = None) -> tuple[Ed25519PrivateKey, bytes]:
    """Generate an Ed25519 private key and raw 32-byte public key."""
    if seed32 is not None:
        if len(seed32) != 32:
            raise ValueError("Ed25519 seed must be exactly 32 bytes")
        priv = Ed25519PrivateKey.from_private_bytes(seed32)
    else:
        priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return priv, pub_raw


def private_key_to_hex(priv: Ed25519PrivateKey) -> str:
    """Serialize raw 32-byte Ed25519 private key as hex."""
    return priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex()


def _build_signing_header(receipt: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": receipt["schema"],
        "created_utc": receipt["created_utc"],
        "artifact_kind": receipt["artifact_kind"],
        "payload_sha256": receipt["payload_sha256"],
        "merkle_root_sha256": receipt["merkle_root_sha256"],
        "leaf_count": receipt["leaf_count"],
        "public_key_hex": receipt["public_key_hex"],
    }


def _extract_merkle_leaves(payload: Any, leaf_records: Sequence[Any] | None = None) -> list[bytes]:
    if leaf_records is not None and len(leaf_records) > 0:
        return [canonicalize_json(rec) for rec in leaf_records]
    return [canonicalize_json(payload)]


def seal_artifact(
    payload: dict[str, Any],
    *,
    artifact_kind: str = "generic",
    leaf_records: Sequence[Any] | None = None,
    private_key: Ed25519PrivateKey | None = None,
    seed32: bytes | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Seal a JSON-serializable payload with RFC 8785 JCS + RFC 6962 Merkle + Ed25519."""
    if private_key is None:
        private_key, pub_raw = generate_ed25519_keypair(seed32=seed32)
    else:
        pub_raw = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    canonical_payload = canonicalize_json(payload)
    payload_sha256 = hashlib.sha256(canonical_payload).hexdigest()

    stored_leaves: list[Any] | None = list(leaf_records) if leaf_records is not None else None
    leaf_bytes = _extract_merkle_leaves(payload, stored_leaves)
    merkle_root = merkle_root_sha256(leaf_bytes)

    ts = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": ts,
        "artifact_kind": artifact_kind,
        "payload_sha256": payload_sha256,
        "merkle_root_sha256": merkle_root,
        "leaf_count": len(leaf_bytes),
        "public_key_hex": pub_raw.hex(),
        "signature_hex": "",
        "payload": payload,
    }
    if stored_leaves is not None:
        receipt["merkle_leaves"] = stored_leaves

    header_bytes = canonicalize_json(_build_signing_header(receipt))
    receipt["signature_hex"] = private_key.sign(header_bytes).hex()
    return receipt


@dataclass(frozen=True)
class ReceiptVerificationResult:
    valid: bool
    reason: str
    verify_ms: float
    schema: str
    artifact_kind: str
    payload_sha256: str
    merkle_root_sha256: str
    leaf_count: int
    public_key_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "verify_ms": round(self.verify_ms, 4),
            "schema": self.schema,
            "artifact_kind": self.artifact_kind,
            "payload_sha256": self.payload_sha256,
            "merkle_root_sha256": self.merkle_root_sha256,
            "leaf_count": self.leaf_count,
            "public_key_hex": self.public_key_hex,
        }


def verify_receipt(receipt: dict[str, Any]) -> ReceiptVerificationResult:
    """Offline verify a sealed receipt in < 5 ms with 1-byte tamper rejection."""
    t0 = time.perf_counter()
    required = {
        "schema",
        "created_utc",
        "artifact_kind",
        "payload_sha256",
        "merkle_root_sha256",
        "leaf_count",
        "public_key_hex",
        "signature_hex",
        "payload",
    }

    def _fail(reason: str) -> ReceiptVerificationResult:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ReceiptVerificationResult(
            valid=False,
            reason=reason,
            verify_ms=dt_ms,
            schema=str(receipt.get("schema", "")),
            artifact_kind=str(receipt.get("artifact_kind", "")),
            payload_sha256=str(receipt.get("payload_sha256", "")),
            merkle_root_sha256=str(receipt.get("merkle_root_sha256", "")),
            leaf_count=int(receipt.get("leaf_count", 0))
            if isinstance(receipt.get("leaf_count"), int)
            else 0,
            public_key_hex=str(receipt.get("public_key_hex", "")),
        )

    if not isinstance(receipt, dict):
        return _fail("receipt must be a JSON object")
    missing = sorted(required - set(receipt.keys()))
    if missing:
        return _fail(f"missing required fields: {', '.join(missing)}")
    if receipt["schema"] != RECEIPT_SCHEMA:
        return _fail(f"unsupported schema: {receipt['schema']!r}")

    try:
        canonical_payload = canonicalize_json(receipt["payload"])
    except (TypeError, ValueError) as exc:
        return _fail(f"payload canonicalization failed: {exc}")

    computed_payload_sha = hashlib.sha256(canonical_payload).hexdigest()
    if computed_payload_sha != receipt["payload_sha256"]:
        return _fail("payload_sha256 mismatch (payload tampered)")

    leaf_records = receipt.get("merkle_leaves")
    if leaf_records is not None:
        if not isinstance(leaf_records, list):
            return _fail("merkle_leaves must be a list")
        leaf_bytes = [canonicalize_json(rec) for rec in leaf_records]
    else:
        leaf_bytes = [canonical_payload]

    if len(leaf_bytes) != receipt["leaf_count"]:
        return _fail(
            f"leaf_count mismatch: header={receipt['leaf_count']} computed={len(leaf_bytes)}"
        )

    computed_root = merkle_root_sha256(leaf_bytes)
    if computed_root != receipt["merkle_root_sha256"]:
        return _fail("merkle_root_sha256 mismatch (merkle leaves tampered)")

    try:
        pub_bytes = bytes.fromhex(receipt["public_key_hex"])
        sig_bytes = bytes.fromhex(receipt["signature_hex"])
        pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
    except (ValueError, TypeError) as exc:
        return _fail(f"invalid Ed25519 key or signature encoding: {exc}")

    header_bytes = canonicalize_json(_build_signing_header(receipt))
    try:
        pub_key.verify(sig_bytes, header_bytes)
    except InvalidSignature:
        return _fail("Ed25519 signature verification failed")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return ReceiptVerificationResult(
        valid=True,
        reason="ok",
        verify_ms=dt_ms,
        schema=receipt["schema"],
        artifact_kind=receipt["artifact_kind"],
        payload_sha256=computed_payload_sha,
        merkle_root_sha256=computed_root,
        leaf_count=len(leaf_bytes),
        public_key_hex=receipt["public_key_hex"],
    )


def write_sealed_receipt(path: str | Path, receipt: dict[str, Any]) -> Path:
    """Write a sealed receipt to disk as deterministic UTF-8 JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_and_verify_receipt(path: str | Path) -> ReceiptVerificationResult:
    """Load a receipt JSON file from disk and verify it offline."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return verify_receipt(data)
