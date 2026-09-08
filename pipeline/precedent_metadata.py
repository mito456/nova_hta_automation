"""Read-only presentation adapter for historical precedent metadata.

This module is **presentation only** and deliberately isolated so it can be
changed or deleted without touching the analysis pipeline.

It runs *after* the existing pipeline has produced an ``EvidencePacket`` /
``ReasoningOutput``. Given the ``case_id`` values that retrieval actually
returned, it looks up the matching ``data/records/<case_id>_extraction.json``
file and surfaces a few already-extracted historical facts (the published NICE
outcome, the restriction components, the recorded core parameters) for the
Precedents and Restrictions views.

Hard rules (see also the redesign notes):

* It does not modify retrieval, precedent ranking, the ``EvidencePacket`` or the
  ``ReasoningOutput``.
* It never feeds anything back into reasoning or recommendation generation.
* It only reads records for precedents the pipeline already returned — it does
  not scan or expose unrelated records.
* Missing files or missing fields degrade to ``None`` / empty and never raise
  into the UI.

The data it returns is *historical extracted precedent metadata*, not newly
generated reasoning, and callers must label it as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

try:  # keep this module importable even if config layout changes
    from hta_predictor.config import PROJECT_ROOT
except Exception:  # pragma: no cover - defensive only
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

RECORDS_DIR = PROJECT_ROOT / "data" / "records"

#: Human labels for the ``ground_truth.restriction_components`` tokens seen in
#: the current record set. Unknown tokens fall back to a title-cased split.
_RESTRICTION_LABELS: dict[str, str] = {
    "bmi_floor": "BMI floor threshold",
    "ethnicity_adjusted_bmi_threshold": "Ethnicity-adjusted BMI threshold",
    "comorbidity_requirement": "Comorbidity requirement",
    "stopping_rule_non_response": "Stopping rule for non-response",
    "maximum_treatment_duration": "Maximum treatment duration",
    "commercial_arrangement_condition": "Commercial arrangement condition",
    "grandfathering_clause": "Grandfathering clause",
    "phased_implementation_cohorts": "Phased implementation cohorts",
    "secondary_care_prescribing_only": "Secondary-care prescribing only",
    "biomarker_requirement": "Biomarker requirement",
    "cardiovascular_risk_requirement": "Cardiovascular risk requirement",
    "specialist_service_requirement": "Specialist weight-management service",
}

#: Core-parameter fields worth showing in a precedent comparison, in order.
COMPARISON_FIELDS: tuple[tuple[str, str], ...] = (
    ("target_population", "Population"),
    ("bmi_threshold", "BMI threshold"),
    ("comorbidities", "Comorbidities"),
    ("comparator", "Comparator"),
    ("mean_weight_loss", "Mean weight loss"),
    ("trial_follow_up", "Trial follow-up"),
    ("treatment_duration", "Treatment duration"),
    ("safety_profile", "Safety profile"),
    ("specialist_service_requirement", "Specialist service"),
    ("stopping_rule", "Stopping rule"),
    ("icer", "ICER"),
)

SOURCE_LABEL = "Historical extracted precedent record"


try:  # single source of truth lives in the retrieval layer (FIX 1.3)
    from hta_predictor.retrieval.restrictions import restriction_label as _canonical_label
except Exception:  # pragma: no cover - defensive only
    _canonical_label = None


def restriction_label(token: str) -> str:
    """Human label for a ``restriction_components`` token."""
    key = str(token or "").strip()
    if _canonical_label is not None:
        return _canonical_label(key)
    if key in _RESTRICTION_LABELS:
        return _RESTRICTION_LABELS[key]
    return key.replace("_", " ").strip().capitalize() or "—"


@dataclass(frozen=True)
class PrecedentParameter:
    """One recorded core parameter of a historical precedent."""

    field: str
    label: str
    text: str
    numeric: float | None = None
    unit: str | None = None
    status: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class PrecedentMetadata:
    """Historical, already-extracted facts about one precedent appraisal.

    Every field is optional: an absent record or an absent key yields the
    default. ``available`` is True only when the record file was found and
    parsed.
    """

    case_id: str
    available: bool = False
    technology_name: str | None = None
    recommendation_class: str | None = None
    recommendation_quote: str | None = None
    recommendation_page: int | None = None
    population_restricted: bool | None = None
    restriction_components: tuple[str, ...] = ()
    parameters: tuple[PrecedentParameter, ...] = ()
    source_label: str = SOURCE_LABEL
    record_filename: str | None = None

    @property
    def restriction_labels(self) -> list[str]:
        return [restriction_label(t) for t in self.restriction_components]


def _record_path(case_id: str) -> Path:
    safe = Path(str(case_id or "").strip()).name  # no path traversal
    return RECORDS_DIR / f"{safe}_extraction.json"


def _load_record(case_id: str) -> Mapping[str, Any] | None:
    path = _record_path(case_id)
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _gt_value(ground_truth: Mapping[str, Any], key: str) -> Any:
    node = _as_mapping(ground_truth.get(key))
    return node.get("value") if "value" in node else ground_truth.get(key)


def _gt_provenance(ground_truth: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    return _as_mapping(_as_mapping(ground_truth.get(key)).get("provenance"))


def _parameters(core_parameters: Mapping[str, Any]) -> tuple[PrecedentParameter, ...]:
    out: list[PrecedentParameter] = []
    for key, label in COMPARISON_FIELDS:
        node = _as_mapping(core_parameters.get(key))
        if not node:
            continue
        text = node.get("value")
        numeric = node.get("value_numeric")
        if text in (None, "") and numeric in (None, ""):
            continue
        display = str(text) if text not in (None, "") else str(numeric)
        prov = _as_mapping(node.get("provenance"))
        page = prov.get("page_number")
        out.append(
            PrecedentParameter(
                field=key,
                label=label,
                text=display,
                numeric=float(numeric) if isinstance(numeric, (int, float)) else None,
                unit=node.get("unit"),
                status=node.get("status"),
                page=int(page) if isinstance(page, int) else None,
            )
        )
    return tuple(out)


def load_one(case_id: str) -> PrecedentMetadata:
    """Load historical metadata for a single precedent ``case_id``.

    Always returns a ``PrecedentMetadata``; ``available`` is False when the
    record is missing or unreadable.
    """
    record = _load_record(case_id)
    if record is None:
        return PrecedentMetadata(case_id=str(case_id))

    appraisal = _as_mapping(record.get("appraisal"))
    ground_truth = _as_mapping(record.get("ground_truth"))
    core_parameters = _as_mapping(record.get("core_parameters"))

    rec_class = _gt_value(ground_truth, "recommendation_class")
    rec_prov = _gt_provenance(ground_truth, "recommendation_class")
    pop_restricted = _gt_value(ground_truth, "population_restricted_vs_scope")
    restrictions = ground_truth.get("restriction_components")
    if not isinstance(restrictions, (list, tuple)):
        restrictions = ()

    page = rec_prov.get("page_number")
    return PrecedentMetadata(
        case_id=str(case_id),
        available=True,
        technology_name=appraisal.get("technology_name"),
        recommendation_class=str(rec_class) if rec_class not in (None, "") else None,
        recommendation_quote=rec_prov.get("supporting_quote"),
        recommendation_page=int(page) if isinstance(page, int) else None,
        population_restricted=pop_restricted if isinstance(pop_restricted, bool) else None,
        restriction_components=tuple(str(t) for t in restrictions),
        parameters=_parameters(core_parameters),
        record_filename=_record_path(case_id).name,
    )


def load_precedent_metadata(case_ids: Iterable[str]) -> dict[str, PrecedentMetadata]:
    """Load historical metadata for exactly the given precedent ``case_ids``.

    Order-preserving, de-duplicated. Only these ids are read — no directory
    scan. Never raises; unreadable records come back with ``available=False``.
    """
    seen: dict[str, PrecedentMetadata] = {}
    for raw in case_ids or ():
        case_id = str(raw or "").strip()
        if not case_id or case_id in seen:
            continue
        try:
            seen[case_id] = load_one(case_id)
        except Exception:  # pragma: no cover - belt and braces for the UI
            seen[case_id] = PrecedentMetadata(case_id=case_id)
    return seen
