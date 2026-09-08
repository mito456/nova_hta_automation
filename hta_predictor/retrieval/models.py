"""Canonical internal rows used by retrieval stores and ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AppraisalCase:
    case_id: str
    asset_name: str
    therapy_area: str | None = None
    appraisal_type: str | None = None
    recommendation_class: str | None = None
    recommendation_rationale: str | None = None
    mechanism: str | None = None
    population_age_group: str | None = None
    population_text: str | None = None
    bmi_threshold: float | None = None
    comorbidities: tuple[str, ...] = ()
    comparator: tuple[str, ...] = ()
    mean_weight_loss_percent: float | None = None
    trial_follow_up_weeks: float | None = None
    treatment_duration_years: float | None = None
    specialist_service_required: bool | None = None
    stopping_rule: str | None = None
    annual_price: float | None = None
    icer: float | None = None
    evidence_maturity: str | None = None
    restriction_labels: tuple[str, ...] = ()
    restriction_components: tuple[str, ...] = ()
    source_references: tuple[Any, ...] = ()
    source_quality: float = 0.0
    raw_record: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "AppraisalCase":
        data = dict(value)
        for name in ("comorbidities", "comparator", "restriction_labels", "restriction_components"):
            if data.get(name) is None:
                data[name] = ()
            elif isinstance(data[name], str):
                data[name] = (data[name],)
            else:
                data[name] = tuple(data[name])
        data.setdefault("raw_record", dict(value))
        return cls(**{key: data[key] for key in cls.__dataclass_fields__ if key in data})


@dataclass(frozen=True)
class EvidencePassage:
    chunk_id: str
    case_id: str
    asset_name: str = ""
    therapy_area: str | None = None
    document_id: str = ""
    document_type: str | None = None
    source_role: str | None = None
    section: str | None = None
    page_start: int = 0
    page_end: int = 0
    text: str = ""
    driver_tags: tuple[str, ...] = ()
    source_file: str | None = None
    stage: str | None = None
    is_pre_decision: bool | None = None
    source_hash: str | None = None
    asserted_by: str | None = None
    confidence: float | None = None
    evidence_status: str | None = None
    conflict_flag: bool = False
    redaction_flag: bool = False
    ocr_flag: bool = False
    duplicate_flag: bool = False
    score: float = 0.0
    retrieval: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "EvidencePassage":
        data = dict(value)
        if isinstance(data.get("driver_tags"), list):
            data["driver_tags"] = tuple(data["driver_tags"])
        return cls(**{key: data[key] for key in cls.__dataclass_fields__ if key in data})