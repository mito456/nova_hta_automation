"""
reasoning_verification — HTA Reasoning Verification (Workstream 4)

Consumes a WS2 ``EvidencePacket`` and a WS3 ``ReasoningOutput`` and produces a
``VerificationOutput``: an independent, evidence-grounded critique of the WS3
reasoning (per-claim support level, deterministic checks, overall status).

Workstream 4 never generates a replacement assessment, never mutates the
EvidencePacket or the ReasoningOutput, and never rewrites the deterministic
``precedent_comparison`` — it only reports on it.

    EvidencePacket + ReasoningOutput -> ReasoningVerifier -> VerificationOutput
"""

from .schema import (
    ClaimCheck,
    ClaimType,
    CheckOrigin,
    DeterministicCheck,
    OverallStatus,
    SourceRef,
    SupportLevel,
    VerificationOutput,
)
from .verifier import ReasoningVerifier

__all__ = [
    "ReasoningVerifier",
    "VerificationOutput",
    "ClaimCheck",
    "ClaimType",
    "CheckOrigin",
    "DeterministicCheck",
    "OverallStatus",
    "SupportLevel",
    "SourceRef",
]
