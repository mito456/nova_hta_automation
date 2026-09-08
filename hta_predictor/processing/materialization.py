"""Translate published ingestion artifacts into retrieval rows."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

from hta_predictor.retrieval.models import AppraisalCase, EvidencePassage
from hta_predictor.retrieval.restrictions import restriction_labels as _restriction_labels

PRE_DECISION_STAGES = frozenset({"pre_referral", "scoping", "submission", "clarification", "eag_assessment", "technical_engagement"})
CORE_FIELDS = ("development_phase", "mechanism", "target_population", "bmi_threshold", "comorbidities", "comparator", "mean_weight_loss", "trial_follow_up", "safety_profile", "treatment_duration", "weight_regain_assumption", "annual_price", "icer", "specialist_service_requirement", "stopping_rule")


def deterministic_chunk_id(case_id: str, document_id: str, page: int, field: str, text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    payload = f"{case_id}|{document_id}|{page}|{field}|{normalized}"
    return "chunk-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _number(item: Mapping[str, Any] | None) -> float | None:
    if not item:
        return None
    value = item.get("value_numeric")
    return float(value) if isinstance(value, (int, float)) else None


def _gt_value(node: Any) -> Any:
    """Historical ground-truth entries are ``{"value": ..., "provenance": {...}}``
    or occasionally a bare scalar."""
    if isinstance(node, Mapping):
        return node.get("value")
    return node


def _historical_outcome(record: Mapping[str, Any]) -> dict[str, Any]:
    """Pull the published historical NICE outcome for a precedent out of the
    extraction record's ``ground_truth`` block.

    This is *precedent outcome metadata*, not evidence about the input asset —
    it is exactly what a precedent comparison needs and must survive
    materialisation/indexing (NOVA hardening FIX 1.3). It never re-enters the
    evidence-passage stream (which stays pre-decision only).
    """
    gt = record.get("ground_truth") or {}
    if not isinstance(gt, Mapping):
        return {}
    rec_class = _gt_value(gt.get("recommendation_class"))
    rationale = _gt_value(gt.get("recommendation_rationale"))
    components = gt.get("restriction_components")
    if not isinstance(components, (list, tuple)):
        components = ()
    components = tuple(str(t).strip() for t in components if str(t).strip())
    return {
        "recommendation_class": str(rec_class).strip() or None if rec_class else None,
        "recommendation_rationale": str(rationale).strip() or None if rationale else None,
        "restriction_components": components,
        "restriction_labels": _restriction_labels(components),
    }


def _reference(case_id: str, item: Mapping[str, Any], chunk_id: str) -> dict[str, Any]:
    provenance = item.get("provenance") or {}
    return {"document_id": provenance.get("source_document_id", ""), "document_type": provenance.get("source_document_type"), "source_role": provenance.get("asserted_by"), "section": provenance.get("source_document_stage"), "page_start": provenance.get("page_number", 0), "page_end": provenance.get("page_number", 0), "case_id": case_id, "chunk_id": chunk_id}


def materialize_rows(records: Iterable[Mapping[str, Any]], classifications: Iterable[Mapping[str, Any]] = (), pages: Iterable[Mapping[str, Any]] = (), documents: Iterable[Mapping[str, Any]] = ()) -> tuple[list[AppraisalCase], list[EvidencePassage]]:
    """Build stable rows from extraction records, classification, and page artifacts."""
    classified = {row.get("document_id"): row for row in classifications}
    manifests = {row.get("document_id"): row for row in documents}
    cases: list[AppraisalCase] = []
    passages: list[EvidencePassage] = []
    for record in records:
        appraisal = record.get("appraisal", {})
        case_id = appraisal.get("appraisal_id") or record.get("appraisal_id")
        if not case_id:
            continue
        fields = record.get("core_parameters", {})
        refs: list[dict[str, Any]] = []
        field = lambda name: fields.get(name, {})
        outcome = _historical_outcome(record)
        case = AppraisalCase(case_id=case_id, asset_name=appraisal.get("technology_name", ""), therapy_area="obesity_weight_management",
            recommendation_class=outcome.get("recommendation_class"),
            recommendation_rationale=outcome.get("recommendation_rationale"),
            restriction_labels=outcome.get("restriction_labels", ()),
            restriction_components=outcome.get("restriction_components", ()),
            mechanism=field("mechanism").get("value"), population_text=field("target_population").get("value"), bmi_threshold=_number(field("bmi_threshold")), comorbidities=tuple(x.strip() for x in re.split(r",| or ", str(field("comorbidities").get("value") or "")) if x.strip()), comparator=(str(field("comparator").get("value")),) if field("comparator").get("value") else (), mean_weight_loss_percent=_number(field("mean_weight_loss")), trial_follow_up_weeks=_number(field("trial_follow_up")), treatment_duration_years=_number(field("treatment_duration")), specialist_service_required=bool(field("specialist_service_requirement").get("value")) if field("specialist_service_requirement").get("value") else None, stopping_rule=field("stopping_rule").get("value"), annual_price=_number(field("annual_price")), icer=_number(field("icer")), evidence_maturity=field("development_phase").get("value"), raw_record=dict(record))
        for name in CORE_FIELDS:
            item = field(name)
            provenance = item.get("provenance") or {}
            quote = item.get("value") or provenance.get("supporting_quote") or ""
            document_id = provenance.get("source_document_id", "")
            page = int(provenance.get("page_number") or 0)
            if not quote or not document_id:
                continue
            chunk_id = deterministic_chunk_id(case_id, document_id, page, name, quote)
            ref = _reference(case_id, item, chunk_id)
            document = manifests.get(document_id, {})
            refs.append(ref)
            stage = provenance.get("source_document_stage")
            passages.append(EvidencePassage(chunk_id=chunk_id, case_id=case_id, asset_name=case.asset_name, therapy_area=case.therapy_area, document_id=document_id, document_type=provenance.get("source_document_type"), source_role=provenance.get("asserted_by"), section=stage, page_start=page, page_end=page, text=str(quote), driver_tags=(name,), stage=stage, is_pre_decision=provenance.get("is_pre_decision", stage in PRE_DECISION_STAGES), source_file=document.get("relative_path") or document.get("filename"), source_hash=document.get("sha256"), asserted_by=provenance.get("asserted_by"), confidence=provenance.get("extraction_confidence"), evidence_status=item.get("status"), conflict_flag=bool(item.get("conflict_flag")), redaction_flag="*" in str(quote), ocr_flag=bool(document.get("needs_ocr") or document.get("ocr_performed")), duplicate_flag=bool(document.get("duplicate_of")), retrieval={"field": name, "status": item.get("status", "not_available"), "confidence": provenance.get("extraction_confidence")}))
        cases.append(AppraisalCase(**{**case.__dict__, "source_references": tuple(refs), "source_quality": sum(float((fields.get(name, {}).get("provenance") or {}).get("extraction_confidence", 0)) for name in CORE_FIELDS) / len(CORE_FIELDS)}))
    case_ids = {case.case_id for case in cases}
    for page_row in pages:
        classification = classified.get(page_row.get("document_id"), {})
        case_id = classification.get("appraisal_id")
        text = str(page_row.get("text") or "").strip()
        if case_id not in case_ids or not text:
            continue
        stage = classification.get("stage") or classification.get("lifecycle_stage")
        is_pre_decision = classification.get("is_pre_decision", stage in PRE_DECISION_STAGES if stage else None)
        document = manifests.get(page_row.get("document_id"), {})
        chunk_id = deterministic_chunk_id(case_id, page_row["document_id"], int(page_row.get("page_number", 0)), "page", text)
        passages.append(EvidencePassage(chunk_id=chunk_id, case_id=case_id, asset_name=next(case.asset_name for case in cases if case.case_id == case_id), therapy_area=classification.get("therapy_area"), document_id=page_row["document_id"], document_type=classification.get("document_type"), source_role=classification.get("source_role") or classification.get("document_role"), section=stage, page_start=int(page_row.get("page_number", 0)), page_end=int(page_row.get("page_number", 0)), text=text, driver_tags=("page",), source_file=document.get("relative_path") or document.get("filename"), source_hash=document.get("sha256"), stage=stage, is_pre_decision=is_pre_decision, confidence=classification.get("classification_confidence"), conflict_flag=bool(classification.get("classification_issues")), ocr_flag=bool(document.get("needs_ocr") or document.get("ocr_performed")), duplicate_flag=bool(document.get("duplicate_of")), retrieval={"field": "page", "extraction_status": page_row.get("extraction_status")}))
    return cases, passages


materialize = materialize_rows
