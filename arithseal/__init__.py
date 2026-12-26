"""ArithSeal: Cross-silicon fingerprinting, Q32 associative arithmetic, and margin-gated escalation."""

__version__ = "0.1.2"
__author__ = "Dico Angelo"

from arithseal.receipts import (
    ReceiptVerificationResult,
    canonicalize_json,
    merkle_root_sha256,
    seal_artifact,
    verify_receipt,
)

__all__ = [
    "__version__",
    "__author__",
    "ReceiptVerificationResult",
    "canonicalize_json",
    "merkle_root_sha256",
    "seal_artifact",
    "verify_receipt",
]
