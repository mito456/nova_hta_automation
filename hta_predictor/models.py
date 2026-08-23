"""Core data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum


class ParseStatus(str, Enum):
    COMPLETE = "complete"
    DUPLICATE = "duplicate"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


class ExtractionStatus(str, Enum):
    COMPLETE = "complete"
    FAILED = "failed"


# =============================================================================
# Milestone 3: Evidence Extraction Models
# =============================================================================

class EvidenceField(str, Enum):
    """HTA-relevant evidence fields to extract."""
    RECOMMENDATION = "recommendation"
    PATIENT_POPULATION = "patient_population"
    INTERVENTION = "intervention"
    COMPARATOR = "comparator"
    CLINICAL_EFFECTIVENESS = "clinical_effectiveness"
    MAGNITUDE_OF_BENEFIT = "magnitude_of_benefit"
    ECONOMIC_EVIDENCE = "economic_evidence"
    ICER = "icer"
    COSTS = "costs"
    RESOURCE_USE = "resource_use"
    UNCERTAINTY = "uncertainty"
    EVIDENCE_DURATION = "evidence_duration"
    REAL_WORLD_EVIDENCE = "real_world_evidence"
    SUBGROUP_INFORMATION = "subgroup_information"
    COMMERCIAL_ARRANGEMENT = "commercial_arrangement"


class ExtractionMethod(str, Enum):
    LLM_STRUCTURED = "llm_structured"
    LLM_TABLE = "llm_table"
    RULE_BASED = "rule_based"
    HYBRID = "hybrid"


class EvidenceStatus(str, Enum):
    EXTRACTED = "extracted"
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    CONFLICT = "conflict"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


@dataclass
class EvidenceItem:
    """A single atomic evidence item, source-grounded to a document page."""
    document_id: str
    field: str
    value: str
    page: int
    quote: str
    confidence: float
    appraisal_id: str | None = None
    asset_name: str | None = None
    document_type: str | None = None
    document_role: str | None = None
    extraction_method: str = ExtractionMethod.LLM_STRUCTURED.value
    status: str = EvidenceStatus.EXTRACTED.value
    conflict_flag: bool = False
    verification_status: str = "pending"
    verification_note: str | None = None

    def as_json(self) -> dict:
        return asdict(self)


@dataclass
class ExtractionReport:
    """Aggregate extraction statistics."""
    total_documents_processed: int = 0
    documents_with_evidence: int = 0
    documents_no_evidence: int = 0
    documents_failed: int = 0
    documents_skipped: int = 0
    total_evidence_items: int = 0
    verified_items: int = 0
    unverified_items: int = 0
    conflict_items: int = 0
    review_items: int = 0
    by_field: dict[str, int] = field(default_factory=dict)
    by_document_type: dict[str, int] = field(default_factory=dict)
    by_extraction_method: dict[str, int] = field(default_factory=dict)
    failures: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def as_json(self) -> dict:
        return asdict(self)


# =============================================================================
# Existing Models (Milestone 1)
# =============================================================================

@dataclass
class ScanRecord:
    """A file discovered by the recursive scanner (before parsing)."""

    relative_path: str
    abs_path: str
    long_path: str
    filename: str
    file_type: str
    file_size_bytes: int
    modified_at: datetime
    sha256: str

    @property
    def document_id(self) -> str:
        from .util import make_document_id
        return make_document_id(self.relative_path, self.sha256)


@dataclass
class PageRecord:
    document_id: str
    page_number: int
    text: str
    text_length: int
    extraction_status: str
    empty: bool = False
    low_text: bool = False

    def as_json(self) -> dict:
        return asdict(self)


@dataclass
class DocumentRecord:
    document_id: str
    relative_path: str
    filename: str
    file_type: str
    file_size_bytes: int
    sha256: str
    modified_at: str
    parse_status: str
    page_count: int = 0
    needs_ocr: bool = False
    ocr_performed: bool = False
    duplicate_of: str | None = None
    low_text_pages: int = 0
    empty_pages: int = 0
    extraction_failed_pages: int = 0
    error: str | None = None

    def as_json(self) -> dict:
        return asdict(self)


@dataclass
class IngestionReport:
    documents_scanned: int = 0
    documents_parsed: int = 0
    documents_failed: int = 0
    pdf_count: int = 0
    html_count: int = 0
    other_count: int = 0
    pages_extracted: int = 0
    documents_needing_ocr: int = 0
    duplicate_files: int = 0
    empty_pages: int = 0
    low_text_pages: int = 0
    extraction_failed_pages: int = 0
    missing_page_extraction: int = 0
    failures: list[dict] = field(default_factory=list)
    duplicates: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def as_json(self) -> dict:
        return asdict(self)