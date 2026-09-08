"""
Pydantic schema for Workstream 3.

Two halves:

1. INPUT — a loose model of the Workstream 2 EvidencePacket contract.
   We only declare the fields Workstream 3 actually reads (asset,
   precedents, retrieved_evidence, retrieval_warnings, knowledge_base,
   request_id). Extra fields on the packet are allowed and ignored,
   since Workstream 3 must treat the packet as read-only and must not
   assume it owns the full WS2 shape.

2. OUTPUT — the ReasoningOutput contract handed to Workstream 4, per
   Workstream 3 Report section 4 ("Output from Workstream 3").
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, ConfigDict, model_validator


# --------------------------------------------------------------------------
# INPUT: EvidencePacket (as produced by Workstream 2)
# --------------------------------------------------------------------------

class KnowledgeBase(BaseModel):
    model_config = ConfigDict(extra="allow")
    version: Optional[str] = None
    backend: Optional[str] = None
    case_table: Optional[str] = None
    evidence_table: Optional[str] = None
    embedding_model: Optional[str] = None
    schema_version: Optional[str] = None


class Asset(BaseModel):
    """Normalised asset profile (report section 2.1). Values may be
    scalars or {value, unit, status, ...} objects per the WS2 contract —
    kept as Any so we don't reject legitimate 'not_available' shapes."""

    model_config = ConfigDict(extra="allow")

    asset_name: Optional[str] = None
    development_phase: Optional[Any] = None
    mechanism: Optional[Any] = None
    target_population: Optional[Any] = None
    bmi_threshold: Optional[Any] = None
    comorbidities: Optional[Any] = None
    comparator: Optional[Any] = None
    mean_weight_loss: Optional[Any] = None
    trial_follow_up: Optional[Any] = None
    safety_profile: Optional[Any] = None
    treatment_duration: Optional[Any] = None
    weight_regain_assumption: Optional[Any] = None
    annual_price: Optional[Any] = None
    icer: Optional[Any] = None
    specialist_service_requirement: Optional[Any] = None
    stopping_rule: Optional[Any] = None


class FeatureSimilarity(BaseModel):
    model_config = ConfigDict(extra="allow")
    population: Optional[float] = None
    clinical: Optional[float] = None
    comparator: Optional[float] = None
    economic: Optional[float] = None
    implementation: Optional[float] = None
    treatment_duration: Optional[float] = None
    evidence_maturity: Optional[float] = None


class Precedent(BaseModel):
    model_config = ConfigDict(extra="allow")

    rank: Optional[int] = None
    case_id: str
    asset_name: Optional[str] = None
    recommendation_class: Optional[str] = None
    recommendation_rationale: Optional[str] = None
    structured_similarity: Optional[float] = None
    semantic_relevance: Optional[float] = None
    source_quality: Optional[float] = None
    final_retrieval_score: Optional[float] = Field(
        default=None,
        description="Primary similarity score to rank/select the closest precedent.",
    )
    feature_similarity: Optional[FeatureSimilarity] = None
    matching_features: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    historical_restrictions: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)


class EvidenceSource(BaseModel):
    model_config = ConfigDict(extra="allow")
    source_file: Optional[str] = None
    document_id: Optional[str] = None
    document_type: Optional[str] = None
    source_role: Optional[str] = None
    section: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None


class RetrievalMeta(BaseModel):
    model_config = ConfigDict(extra="allow")
    score: Optional[float] = None
    methods: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    fusion_method: Optional[str] = None


class RetrievedEvidenceItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    rank: Optional[int] = None
    chunk_id: str
    case_id: Optional[str] = None
    text: str
    source: EvidenceSource
    retrieval: Optional[RetrievalMeta] = None
    driver_tags: list[str] = Field(default_factory=list)


class RetrievalWarning(BaseModel):
    model_config = ConfigDict(extra="allow")
    code: Optional[str] = None
    category: Optional[str] = None
    severity: str = "medium"
    message: str

    @model_validator(mode="after")
    def normalize_warning_code(self) -> "RetrievalWarning":
        if self.code is None and self.category is not None:
            self.code = self.category
        if self.category is None and self.code is not None:
            self.category = self.code
        return self


class EvidencePacket(BaseModel):
    """Read-only input to Workstream 3. Workstream 3 must not alter
    retrieved evidence or source citations (Handoff Rule)."""

    model_config = ConfigDict(extra="allow")

    request_id: str
    created_at: Optional[str] = None
    knowledge_base: Optional[KnowledgeBase] = None
    asset: Asset
    retrieval_queries: list[dict[str, Any]] = Field(default_factory=list)
    precedents: list[Precedent] = Field(default_factory=list)
    retrieved_evidence: list[RetrievedEvidenceItem] = Field(default_factory=list)
    retrieval_warnings: list[RetrievalWarning] = Field(default_factory=list)
    retrieval_quality: Optional[dict[str, Any]] = None
    # Internal observability only. Carried for completeness/traceability; the
    # reasoning layer must never fold this into drivers/gaps/restrictions
    # (NOVA hardening FIX 1.1).
    retrieval_diagnostics: Optional[dict[str, Any]] = None


# --------------------------------------------------------------------------
# OUTPUT: ReasoningOutput (handed to Workstream 4)
# --------------------------------------------------------------------------

class EvidenceStatus(str, Enum):
    REPORTED = "reported"
    ESTIMATED = "estimated"
    PLANNED = "planned"
    ASSUMED = "assumed"
    MISSING = "missing"
    CONFIDENTIAL = "confidential"
    NOT_AVAILABLE = "not_available"


class Importance(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class GapStatus(str, Enum):
    MISSING = "missing"
    WEAK = "weak"
    CONFLICTING = "conflicting"


class InferenceStatus(str, Enum):
    """How confidently a suggested restriction is grounded, per report
    section 3.7 / 4.1 ('historical basis and inference status')."""

    DIRECTLY_PRECEDENTED = "directly_precedented"
    PATTERN_INFERRED = "pattern_inferred"
    SPECULATIVE = "speculative"


class RecommendationCategory(str, Enum):
    RECOMMENDED = "recommended"
    RECOMMENDED_WITH_RESTRICTIONS = "recommended_with_restrictions"
    RECOMMENDED_ONLY_IN_RESEARCH_OR_SPECIAL_ARRANGEMENTS = (
        "recommended_only_in_research_or_with_special_arrangements"
    )
    MANAGED_ACCESS = "managed_access"
    NOT_RECOMMENDED = "not_recommended"
    UNCERTAIN_INSUFFICIENT_EVIDENCE = "uncertain_insufficient_evidence"


class SeverityModifierWeight(str, Enum):
    """PMG36 (NICE health technology evaluations: the manual), Chapter 6:
    the severity modifier applies a QALY weight of 1.2x or 1.7x depending
    on the estimated QALY shortfall for the condition, replacing the old
    end-of-life criteria. NONE means the modifier was considered but not
    judged applicable; NOT_ASSESSED means there was insufficient
    information in the packet to judge it at all."""

    NOT_ASSESSED = "not_assessed"
    NONE = "none"
    WEIGHT_1_2X = "1.2x"
    WEIGHT_1_7X = "1.7x"


class ConfidenceLevel(str, Enum):
    LOW = "low"
    LOW_TO_MODERATE = "low_to_moderate"
    MODERATE = "moderate"
    MODERATE_TO_HIGH = "moderate_to_high"
    HIGH = "high"


# --------------------------------------------------------------------------
# Outcome-calibration support (NOVA WS3 calibration pass)
#
# A structured read of the evidence that IS available, per assessment domain,
# so ``uncertain_insufficient_evidence`` is reserved for a genuine
# decision-level blocker rather than "some desirable evidence is missing".
# All fields optional/defaulted -> additive, backward compatible.
# --------------------------------------------------------------------------

class ClinicalEffectivenessRating(str, Enum):
    POSITIVE = "positive"
    MIXED = "mixed"
    NEGATIVE = "negative"
    INSUFFICIENT = "insufficient"


class SafetyRating(str, Enum):
    ACCEPTABLE = "acceptable"
    UNCERTAIN = "uncertain"
    CONCERNING = "concerning"
    INSUFFICIENT = "insufficient"


class EconomicRating(str, Enum):
    SUPPORTIVE = "supportive"
    UNCERTAIN = "uncertain"
    UNFAVOURABLE = "unfavourable"
    MISSING = "missing"


class DurabilityRating(str, Enum):
    SUPPORTIVE = "supportive"
    UNCERTAIN = "uncertain"
    INSUFFICIENT = "insufficient"


class ImplementationRating(str, Enum):
    FEASIBLE = "feasible"
    UNCERTAIN = "uncertain"
    PROBLEMATIC = "problematic"


class DomainAssessment(BaseModel):
    """WS3's explicit read of the evidence already available, by domain.

    Populated by the LLM on the live path and derived deterministically on the
    mock path. Consumed by the deterministic calibration guard
    (``reasoning/calibration.py``) which uses it — never a hidden heuristic — to
    decide whether ``uncertain_insufficient_evidence`` is justified."""

    model_config = ConfigDict(extra="forbid")

    clinical_effectiveness: ClinicalEffectivenessRating
    safety: SafetyRating
    economic: EconomicRating
    durability: DurabilityRating
    implementation: ImplementationRating
    rationale: str = Field(
        default="",
        description="One or two sentences on why these ratings, grounded in the packet.",
    )


class DecisionRationale(BaseModel):
    """Concise, structured decision accountability (NOVA WS3 PART 3). Not
    chain-of-thought — three short answers a committee reviewer would expect."""

    model_config = ConfigDict(extra="forbid")

    why_this_outcome: str = Field(
        default="", description="The strongest positive / supportive evidence behind the outcome."
    )
    what_prevents_stronger: str = Field(
        default="", description="The actual limiting evidence stopping a more favourable outcome."
    )
    why_not_other_outcomes: str = Field(
        default="",
        description=(
            "Why not recommended / recommended_with_restrictions / managed_access / "
            "uncertain_insufficient_evidence, as relevant to the available classes."
        ),
    )


class SourceRef(BaseModel):
    """A citation back into the EvidencePacket. Workstream 3 does not
    validate these — that is Workstream 4's job — it only records
    which packet item(s) it drew the claim from."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: Optional[str] = Field(
        default=None, description="retrieved_evidence.chunk_id this claim is drawn from, if any."
    )
    case_id: Optional[str] = Field(
        default=None, description="precedents.case_id this claim is drawn from, if any."
    )
    note: Optional[str] = Field(
        default=None, description="e.g. 'asset profile field: mean_weight_loss'."
    )


class PrecedentComparison(BaseModel):
    """The deterministic layer of Workstream 3, computed in code from
    EvidencePacket.precedents (see precedent.py) — never produced or altered
    by the LLM.

    This is the authoritative part of the reasoning output: which historical
    NICE precedent is closest, how close, and what restrictions that precedent
    actually carried. `ReasoningOutput.preliminary_recommendation` is the LLM's
    separate, independent review and does not override or replace this object;
    the two are kept as distinct fields precisely so a divergence between the
    closest precedent's historical outcome and the LLM's preliminary call is
    visible rather than silently reconciled."""

    model_config = ConfigDict(extra="forbid")

    closest_precedent_case_id: Optional[str] = None
    closest_precedent_asset_name: Optional[str] = None
    similarity_score: Optional[float] = None
    # Historical published NICE outcome of the closest precedent. Deterministic,
    # read straight off the retrieved precedent — the reasoning LLM never writes
    # these (NOVA hardening FIX 1.3 / 1.4).
    historical_recommendation_class: Optional[str] = None
    historical_recommendation_rationale: Optional[str] = None
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    historical_restrictions: list[str] = Field(default_factory=list)
    other_precedents_considered: list[str] = Field(
        default_factory=list, description="case_ids of remaining precedents in the packet, for context."
    )


class Driver(BaseModel):
    """DRIVER — an observed factor that affects the *current* likelihood of a
    favourable HTA outcome. Its polarity is the list it sits in
    (``positive_drivers`` / ``negative_drivers``). A driver is a judgement about
    direction of travel, distinct from an EVIDENCE GAP (missing information) and
    from a RESTRICTION (a condition on use). See NOVA hardening FIX 2.2."""

    model_config = ConfigDict(extra="forbid")

    driver: str = Field(description="Short statement of the factor, e.g. 'Strong reported weight-loss efficacy'.")
    importance: Importance
    evidence_status: EvidenceStatus
    rationale: str = Field(description="Why this factor counts as a driver, grounded in the packet.")
    sources: list[SourceRef] = Field(default_factory=list)


class EvidenceGap(BaseModel):
    """EVIDENCE GAP — important information that is missing, insufficient or
    uncertain. Not the same as a negative DRIVER: a gap is about what is *not
    known*, a driver is about what the known picture *implies*. A gap carries a
    concrete ACTION that would resolve it (see ``recommended_action``). A single
    underlying issue may surface as both a driver and a gap; when it does, the
    two are recorded in ``ReasoningOutput.issue_links`` rather than deleted
    (NOVA hardening FIX 2.2 / 2.3)."""

    model_config = ConfigDict(extra="forbid")

    gap: str
    status: GapStatus
    importance: Importance
    likely_impact: str = Field(description="How this gap could affect the recommendation.")
    recommended_action: str = Field(
        description=(
            "ACTION — a concrete, issue-specific next step that would resolve THIS gap. "
            "Must not be a generic placeholder ('provide more evidence') repeated across "
            "unrelated gaps."
        )
    )
    sources: list[SourceRef] = Field(default_factory=list)


class SuggestedRestriction(BaseModel):
    """RESTRICTION — a potential condition or limitation on use (eligibility,
    stopping rule, service setting, commercial arrangement). It is a *suggestion*
    grounded in precedent or evidence, never a confirmed requirement; its
    grounding strength is carried in ``inference_status`` (NOVA hardening
    FIX 2.2 / 4.5)."""

    model_config = ConfigDict(extra="forbid")

    restriction: str
    historical_basis: str = Field(description="Which precedent(s)/pattern this restriction is drawn from.")
    inference_status: InferenceStatus
    sources: list[SourceRef] = Field(default_factory=list)


class IssueRelation(str, Enum):
    SAME_ISSUE = "same_issue"
    RELATED = "related"


class IssueLink(BaseModel):
    """A code-computed relationship between a driver and an evidence gap that
    describe the same or a related underlying issue. Never written by the LLM;
    lets consumers (and WS4) present them as linked instead of flagging a
    false duplicate (NOVA hardening FIX 2.2 / 2.3 / 4.3)."""

    model_config = ConfigDict(extra="forbid")

    driver: str = Field(description="The `driver` text of the linked negative/positive driver.")
    gap: str = Field(description="The `gap` text of the linked evidence gap.")
    relation: IssueRelation


class SeverityModifierAssessment(BaseModel):
    """PMG36 Chapter 6: committees may apply a QALY severity weight
    (1.2x or 1.7x, based on QALY shortfall) when evaluating uncertain or
    borderline cost-effectiveness evidence. This is a preliminary,
    unverified read of whether the asset's profile plausibly falls into
    that territory — not a QALY-shortfall calculation, which Workstream 3
    has no data to perform."""

    model_config = ConfigDict(extra="forbid")

    weight: SeverityModifierWeight = SeverityModifierWeight.NOT_ASSESSED
    rationale: str = Field(
        description=(
            "Why this weight (or NOT_ASSESSED/NONE) was judged plausible, referencing "
            "condition severity/QALY-shortfall signals in the packet, per PMG36 Ch.6."
        )
    )
    sources: list[SourceRef] = Field(default_factory=list)


class PreliminaryRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: RecommendationCategory
    rationale: str
    confidence: ConfidenceLevel
    severity_modifier: SeverityModifierAssessment = Field(
        default_factory=lambda: SeverityModifierAssessment(
            weight=SeverityModifierWeight.NOT_ASSESSED,
            rationale="Not assessed by default.",
        )
    )
    disclaimer: str = Field(
        default=(
            "Preliminary, unverified interpretation for hackathon prototype purposes only. "
            "Not a statistically validated probability and not an official NICE decision."
        )
    )


class ReasoningOutput(BaseModel):
    """Structured output of Workstream 3, passed to Workstream 4 for
    verification. Mirrors report section 4.

    Two layers, deliberately kept separate:

    * ``precedent_comparison`` — DETERMINISTIC. Computed in code
      (precedent.py) from the retrieved precedents. Authoritative; the LLM
      never writes or edits it.
    * ``positive_drivers`` / ``negative_drivers`` / ``evidence_gaps`` /
      ``suggested_restrictions`` / ``preliminary_recommendation`` /
      ``reasoning_narrative`` — the LLM's INDEPENDENT PRELIMINARY REVIEW of
      that material. ``preliminary_recommendation`` is a preliminary,
      unverified interpretation (see its ``disclaimer``); it is allowed to
      diverge from the closest precedent's historical recommendation class
      and should explain any divergence in its ``rationale``. It does not
      replace or override ``precedent_comparison`` or constitute an official
      NICE decision. Consumers should present both layers, not collapse the
      LLM's category into "the answer"."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(description="Copied from the source EvidencePacket for traceability.")
    # Deterministic layer (code-owned).
    precedent_comparison: PrecedentComparison
    # LLM independent-review layer (from LLMReasoningPayload).
    positive_drivers: list[Driver] = Field(default_factory=list)
    negative_drivers: list[Driver] = Field(default_factory=list)
    evidence_gaps: list[EvidenceGap] = Field(default_factory=list)
    suggested_restrictions: list[SuggestedRestriction] = Field(default_factory=list)
    preliminary_recommendation: PreliminaryRecommendation
    issue_links: list[IssueLink] = Field(
        default_factory=list,
        description=(
            "Code-computed driver<->gap relationships (never LLM-written). Present so a "
            "driver and a gap about the same underlying issue read as linked rather than "
            "as a duplicate."
        ),
    )
    reasoning_narrative: str = Field(
        description="Short prose summary tying drivers, gaps, precedent and restrictions together."
    )
    # Outcome-calibration + accountability layer (optional/defaulted -> additive).
    # Guaranteed non-null in a real run: the LLM fills them on the live path, the
    # mock fills them offline, and the calibration guard back-fills if omitted.
    domain_assessment: Optional[DomainAssessment] = None
    decision_rationale: Optional[DecisionRationale] = None
    calibration_notes: list[str] = Field(
        default_factory=list,
        description=(
            "Deterministic WS3 self-consistency adjustments applied after generation "
            "(e.g. reclassifying an unblocked 'uncertain_insufficient_evidence'). "
            "Empty when the LLM's own category was left untouched."
        ),
    )
    generated_by: str = Field(default="workstream3.ReasoningAgent")
    model_used: Optional[str] = None
    # Provenance / fallback transparency (NOVA PART 11). Never claim the primary
    # model when a fallback actually served the result.
    reasoning_provider: Optional[str] = Field(
        default=None, description="'gemini' | 'mock' — the provider that actually produced this output."
    )
    fallback_used: bool = Field(
        default=False, description="True if the reasoning model was not the first in the configured chain."
    )
    fallback_reason: Optional[str] = Field(
        default=None, description="Why the primary model was not used (status / error), when fallback_used."
    )
