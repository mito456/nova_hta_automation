"""
Pydantic contract for Workstream 4 — reasoning verification.

WS4 is an independent critic of the Workstream 3 ``ReasoningOutput``. It reads
the WS2 ``EvidencePacket`` and the WS3 ``ReasoningOutput`` and emits a
``VerificationOutput``: a per-claim support judgement plus a set of cheap
deterministic checks and an overall status. It never regenerates an assessment
and never mutates either input.

Citations reuse ``hta_predictor.reasoning.schema.SourceRef`` — WS4 deliberately
does not introduce a second, incompatible evidence/citation model.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Reuse the WS3 provenance/citation model rather than inventing another one.
from hta_predictor.reasoning.schema import SourceRef

__all__ = [
    "SupportLevel",
    "ClaimType",
    "OverallStatus",
    "CheckOrigin",
    "ClaimCheck",
    "DeterministicCheck",
    "VerificationOutput",
    "SourceRef",
]


# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------

class SupportLevel(str, Enum):
    """How well a single WS3 claim is backed by the EvidencePacket."""

    VERIFIED = "verified"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


#: Support levels that count as "the claim stands" for the ``supported`` flag.
_SUPPORTED_LEVELS = frozenset(
    {SupportLevel.VERIFIED, SupportLevel.PARTIALLY_SUPPORTED}
)


class ClaimType(str, Enum):
    """Which part of the WS3 ReasoningOutput a claim check refers to."""

    POSITIVE_DRIVER = "positive_driver"
    NEGATIVE_DRIVER = "negative_driver"
    EVIDENCE_GAP = "evidence_gap"
    SUGGESTED_RESTRICTION = "suggested_restriction"
    PRELIMINARY_RECOMMENDATION = "preliminary_recommendation"
    SEVERITY_MODIFIER = "severity_modifier"
    REASONING_NARRATIVE = "reasoning_narrative"
    PRECEDENT_CLAIM = "precedent_claim"
    NUMERICAL_CLAIM = "numerical_claim"
    SOURCE_CITATION = "source_citation"


class OverallStatus(str, Enum):
    """Top-level verdict for the whole ReasoningOutput."""

    VERIFIED = "verified"
    NEEDS_REVISION = "needs_revision"
    FAILED = "failed"


class CheckOrigin(str, Enum):
    """Where a claim check's verdict came from."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    COMBINED = "combined"


class IssueSeverity(str, Enum):
    """Materiality of a verification finding (NOVA WS4 PART 9).

    CRITICAL — could materially invalidate the recommendation, a safety/clinical
    conclusion, or a major restriction.
    MAJOR    — a real weakness that needs correction but does not invalidate the
    assessment as a whole.
    MINOR    — wording, provenance clarity, or a framework/reference-only issue.
    """

    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------

class ClaimCheck(BaseModel):
    """One material WS3 claim, checked against the evidence."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(description="The WS3 statement being checked, quoted or closely paraphrased.")
    claim_type: ClaimType
    support_level: SupportLevel
    supported: bool = Field(
        default=False,
        description=(
            "Convenience flag, derived from support_level "
            "(True iff verified or partially_supported). Do not set by hand."
        ),
    )
    cited_sources: list[SourceRef] = Field(
        default_factory=list,
        description="Sources the WS3 claim relied on (echoed from the ReasoningOutput).",
    )
    checked_against: list[SourceRef] = Field(
        default_factory=list,
        description="Sources the verifier actually resolved and inspected for this claim.",
    )
    reason: str = Field(description="Why this support level was assigned.")
    required_revision: Optional[str] = Field(
        default=None,
        description="Concrete revision WS3 should make. None when no revision is required.",
    )
    origin: CheckOrigin = CheckOrigin.LLM

    @model_validator(mode="after")
    def _sync_supported(self) -> "ClaimCheck":
        # `supported` is always derived from `support_level`, never trusted from input.
        object.__setattr__(self, "supported", self.support_level in _SUPPORTED_LEVELS)
        return self


class DeterministicCheck(BaseModel):
    """A cheap, code-only validation that ran before/around the LLM critic."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    detail: str = ""
    offending_items: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Top-level output
# --------------------------------------------------------------------------

class VerificationOutput(BaseModel):
    """Structured result of Workstream 4, produced from an EvidencePacket +
    ReasoningOutput pair. Never overwrites either input; the deterministic
    ``precedent_comparison`` in the ReasoningOutput remains authoritative."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(description="Copied from the EvidencePacket / ReasoningOutput for traceability.")
    claim_checks: list[ClaimCheck] = Field(default_factory=list)
    deterministic_checks: list[DeterministicCheck] = Field(default_factory=list)
    overall_status: OverallStatus
    verification_summary: str = Field(
        description="Short prose summary of what was verified and what needs revision."
    )
    critical_issues: list[str] = Field(
        default_factory=list,
        description="Issues serious enough that the WS3 output should not be used as-is.",
    )
    major_issues: list[str] = Field(
        default_factory=list,
        description="Real weaknesses to correct that do not invalidate the whole assessment (NOVA WS4 PART 9).",
    )
    minor_issues: list[str] = Field(
        default_factory=list,
        description="Wording / provenance-clarity / framework-reference issues (advisory).",
    )
    support_level_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Tally of claim_checks by SupportLevel value.",
    )
    verified_at: str = Field(description="ISO-8601 UTC timestamp of this verification run.")
    generated_by: str = Field(default="reasoning_verification.ReasoningVerifier")
    verifier_model_used: Optional[str] = Field(
        default=None, description="Verifier model id, 'mock', or None."
    )
    reasoning_model_used: Optional[str] = Field(
        default=None, description="Echoed from ReasoningOutput.model_used — what was verified."
    )
    # Provenance / fallback transparency (NOVA PART 11).
    verifier_provider: Optional[str] = Field(
        default=None, description="'gemini' | 'mock' — provider that actually produced this verification."
    )
    fallback_used: bool = Field(
        default=False, description="True if the verifier model was not the first in the configured chain."
    )
    fallback_reason: Optional[str] = Field(
        default=None, description="Why the primary verifier model was not used, when fallback_used."
    )
