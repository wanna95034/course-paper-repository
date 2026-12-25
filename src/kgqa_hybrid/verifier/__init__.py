"""Module 5: Dual-head NLI factuality consistency verifier."""

from kgqa_hybrid.verifier.fact_verifier import (
    ClaimVerification,
    FactualityContrastiveVerifier,
    FactualityVerifierService,
    VerificationReport,
    is_abstention_text,
    split_atomic_claims,
)

__all__ = [
    "ClaimVerification",
    "FactualityContrastiveVerifier",
    "FactualityVerifierService",
    "VerificationReport",
    "is_abstention_text",
    "split_atomic_claims",
]
