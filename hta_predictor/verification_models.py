"""Pydantic models for Milestone 2.5: independent AI classification verification.

All Gemini responses are parsed into these models. Verification results are
kept strictly separate from the original Milestone 2 classification; nothing
here ever mutates ``classified_documents.jsonl``.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class VerificationStatus(str, Enum):
    """Field-level verification statuses."""

    AGREE = "agree"
    DISAGREE = "disagree"
    UNCERTAIN = "uncertain"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NOT_APPLICABLE = "not_applicable"
    API_FAILURE = "api_failure"


# Statuses that route a record into classification_disagreements.jsonl.
DISAGREEMENT_STATUSES = frozenset(
    {
        VerificationStatus.DISAGREE.value,
        VerificationStatus.UNCERTAIN.value,
        VerificationStatus.INSUFFICIENT_EVIDENCE.value,
        VerificationStatus.API_FAILURE.value,
        # Deterministic consensus outcome when models jointly contradict the
        # original rule-based value.
        "probable_rule_error",
    }
)


class VerifiedFieldType(str, Enum):
    """Fields subject to independent verification (document_id is never verified)."""

    APPRAISAL_ID = "appraisal_id"
    ASSET_NAME = "asset_name"
    LIFECYCLE_STAGE = "lifecycle_stage"
    DOCUMENT_TYPE = "document_type"
    DOCUMENT_ROLE = "document_role"
    VERSION_STATUS = "version_status"
    RELEVANCE = "relevance"


VERIFIED_FIELDS = [e.value for e in VerifiedFieldType]

# Controlled vocabularies the verifier must stay inside (mirrors
# hta_predictor.classification enums; imported lazily to avoid cycles would be
# overkill - these are stable value lists).
CONTROLLED_VOCABULARIES: dict[str, tuple[str, ...]] = {
    "lifecycle_stage": (
        "published",
        "in_development",
        "awaiting_development",
        "topic_prioritisation",
        "guideline",
        "health_technology_guidance",
        "rules",
        "unknown",
    ),
    "document_type": (
        "final_guidance",
        "draft_guidance",
        "information_for_public",
        "committee_papers",
        "final_appraisal_determination",
        "appraisal_consultation_document",
        "final_scope",
        "draft_scope",
        "stakeholder_comments",
        "equality_impact_assessment",
        "resource_impact",
        "implementation_support",
        "project_information",
        "company_submission",
        "evidence_review",
        "research",
        "statistical_data",
        "methodology_rules",
        "administrative",
        "other",
        "unknown",
    ),
    "document_role": (
        "primary_decision",
        "primary_evidence",
        "supporting_evidence",
        "background",
        "administrative",
        "unknown",
    ),
    "version_status": (
        "final",
        "draft",
        "consultation",
        "historical",
        "current",
        "unknown",
    ),
    "relevance": (
        "high",
        "medium",
        "low",
        "exclude",
        "unknown",
    ),
}

MODEL_STATUS_VALUES = frozenset(
    {
        VerificationStatus.AGREE.value,
        VerificationStatus.DISAGREE.value,
        VerificationStatus.UNCERTAIN.value,
        VerificationStatus.INSUFFICIENT_EVIDENCE.value,
        VerificationStatus.NOT_APPLICABLE.value,
    }
)


class ModelFieldVerdict(BaseModel):
    """A single field verdict returned by one Gemini model."""

    field: str
    original_value: Optional[str] = None
    verified_value: Optional[str] = None
    status: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    source_signal: Optional[str] = None

    @field_validator("field")
    @classmethod
    def _normalise_field(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("status")
    @classmethod
    def _check_status(cls, v: str) -> str:
        status = v.strip().lower()
        if status not in MODEL_STATUS_VALUES:
            raise ValueError(
                f"invalid status {v!r}; expected one of {sorted(MODEL_STATUS_VALUES)}"
            )
        return status

    @field_validator("verified_value")
    @classmethod
    def _clean_value(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class GeminiVerificationResponse(BaseModel):
    """Structured JSON every Gemini verification call must return."""

    fields: list[ModelFieldVerdict] = Field(default_factory=list)


class FieldVerificationResult(BaseModel):
    """Final field-level verification result written to JSONL outputs."""

    document_id: str
    appraisal_id: Optional[str] = None
    asset_name: Optional[str] = None
    field: str
    original_value: Optional[str] = None
    verified_value: Optional[str] = None
    verification_status: str
    verification_confidence: float = 0.0
    verification_strategy: str = ""
    models_used: list[str] = Field(default_factory=list)
    reason: str = ""
    source_signals: list[str] = Field(default_factory=list)
    needs_followup: bool = False


class VerificationFailure(BaseModel):
    """Structured record for every failed Gemini interaction."""

    document_id: str
    field: Optional[str] = None
    failure_type: str  # api_failure | timeout | invalid_json | schema_validation | retry_exhaustion
    model: Optional[str] = None
    attempts: int = 0
    error: str = ""
    timestamp: str = ""


class DocumentVerificationSummary(BaseModel):
    """Per-document roll-up used by the report and CLI progress display."""

    document_id: str
    appraisal_id: Optional[str] = None
    asset_name: Optional[str] = None
    strategy: str = ""
    tier: int = 1
    fields_verified: int = 0
    agree_count: int = 0
    disagree_count: int = 0
    uncertain_count: int = 0
    insufficient_evidence_count: int = 0
    not_applicable_count: int = 0
    api_failure_count: int = 0
    probable_rule_error_count: int = 0
    needs_followup: bool = False
