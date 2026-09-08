"""Public Workstream 2 contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AssetValue(FrozenModel):
    value: Any = None
    unit: str | None = None
    timepoint: str | None = None
    summary: str | None = None
    status: str = "not_available"

    @field_validator("status")
    @classmethod
    def valid_status(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("status must not be empty")
        return value


class NumericAssetValue(AssetValue):
    value: float | int | None = None
    operator: str | None = None


class PriceValue(FrozenModel):
    minimum: float | None = None
    maximum: float | None = None
    currency: str | None = "GBP"
    unit: str | None = "per patient per year"
    status: str = "not_available"


class IcerValue(FrozenModel):
    value: float | None = None
    currency: str | None = "GBP"
    unit: str | None = "per QALY"
    status: str = "not_available"
    validated: bool = False


class AssetInput(FrozenModel):
    asset_name: str
    development_phase: AssetValue = Field(default_factory=AssetValue)
    mechanism: AssetValue = Field(default_factory=AssetValue)
    target_population: AssetValue = Field(default_factory=AssetValue)
    bmi_threshold: NumericAssetValue = Field(default_factory=NumericAssetValue)
    comorbidities: AssetValue = Field(default_factory=AssetValue)
    comparator: AssetValue = Field(default_factory=AssetValue)
    mean_weight_loss: NumericAssetValue = Field(default_factory=NumericAssetValue)
    trial_follow_up: NumericAssetValue = Field(default_factory=NumericAssetValue)
    safety_profile: AssetValue = Field(default_factory=AssetValue)
    treatment_duration: NumericAssetValue = Field(default_factory=NumericAssetValue)
    weight_regain_assumption: AssetValue = Field(default_factory=AssetValue)
    annual_price: PriceValue = Field(default_factory=PriceValue)
    icer: IcerValue = Field(default_factory=IcerValue)
    specialist_service_requirement: AssetValue = Field(default_factory=AssetValue)
    stopping_rule: AssetValue = Field(default_factory=AssetValue)


class KnowledgeBase(FrozenModel):
    version: str
    backend: Literal["LanceDB"] = "LanceDB"
    case_table: str = "appraisal_cases"
    evidence_table: str = "evidence_chunks"
    embedding_model: str = "hashing-v1"
    schema_version: str = "1.0"


class SourceReference(FrozenModel):
    source_file: str | None = None
    document_id: str
    document_type: str | None = None
    source_role: str | None = None
    section: str | None = None
    page_start: int
    page_end: int
    case_id: str
    chunk_id: str


class RetrievedEvidence(FrozenModel):
    rank: int = Field(ge=1)
    chunk_id: str
    case_id: str
    text: str
    source: SourceReference
    retrieval: dict[str, Any]
    driver_tags: tuple[str, ...] = ()


class RetrievalQuery(FrozenModel):
    query: str
    query_type: str
    fields: tuple[str, ...] = ()


class Precedent(FrozenModel):
    rank: int = Field(ge=1)
    case_id: str
    asset_name: str
    recommendation_class: str | None = None
    recommendation_rationale: str | None = None
    structured_similarity: float = Field(ge=0, le=1)
    semantic_relevance: float = Field(ge=0, le=1)
    source_quality: float = Field(ge=0, le=1)
    final_retrieval_score: float
    feature_similarity: dict[str, float]
    matching_features: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()
    historical_restrictions: tuple[str, ...] = ()
    source_references: tuple[SourceReference, ...] = ()


class RetrievalWarning(FrozenModel):
    """A genuine gap in the *input asset's* evidence base — something a
    committee would legitimately note as missing/weak (e.g. "Stopping rule is
    not reported"). Pipeline diagnostics (excluded-passage counts, retrieval
    statistics, fallback events) do NOT belong here — see RetrievalDiagnostics
    and hta_predictor.retrieval.warning_kinds."""

    category: str
    message: str


class RetrievalDiagnostics(FrozenModel):
    """Internal observability for a single retrieval run.

    NOT evidence and NOT an HTA finding. Nothing in this object may enter
    reasoning drivers / evidence gaps / restrictions / recommended actions —
    it exists for developer observability and honest status reporting only
    (NOVA hardening FIX 1.1 / 1.2 / 3.4). Counts here are actual measured
    values, never derived as ``queries × top_k``."""

    queries_executed: int = 0
    candidate_passages_seen: int = 0
    unique_passages_excluded_post_decision: int = 0
    final_passages_returned: int = 0
    passages_dropped_by_dedup_diversity: int = 0
    diversity_reranking_applied: bool = False
    semantic_retrieval_used: bool = False
    keyword_retrieval_used: bool = False
    fusion_method: str = "none"
    embedding_provider: str = "unknown"
    keyword_algorithm: str = "unknown"
    notes: tuple[str, ...] = ()


class RetrievalQuality(FrozenModel):
    cases_returned: int = 0
    passages_returned: int = 0
    case_diversity_applied: bool = False
    deduplication_applied: bool = False
    provenance_complete: bool = False
    hybrid_search_status: str = "unknown"
    excluded_post_decision: int = 0


class EvidencePacket(FrozenModel):
    request_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    knowledge_base: KnowledgeBase
    asset: AssetInput
    retrieval_queries: tuple[RetrievalQuery, ...] = ()
    precedents: tuple[Precedent, ...] = ()
    retrieved_evidence: tuple[RetrievedEvidence, ...] = ()
    retrieval_warnings: tuple[RetrievalWarning, ...] = ()
    retrieval_quality: RetrievalQuality = Field(default_factory=RetrievalQuality)
    retrieval_diagnostics: RetrievalDiagnostics = Field(default_factory=RetrievalDiagnostics)