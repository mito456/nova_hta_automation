"""Canonical human labels for historical NICE restriction components.

The extraction records carry ``ground_truth.restriction_components`` as short
tokens (e.g. ``"stopping_rule_non_response"``). Retrieval, reasoning and the UI
all need the same readable label for a token, so the mapping lives here once
rather than being redefined per layer (NOVA hardening FIX 1.3).
"""

from __future__ import annotations

#: token -> human label. Unknown tokens fall back to a title-cased split.
RESTRICTION_LABELS: dict[str, str] = {
    "bmi_floor": "BMI floor threshold",
    "bmi_ceiling": "BMI ceiling threshold",
    "ethnicity_adjusted_bmi_threshold": "Ethnicity-adjusted BMI threshold",
    "comorbidity_requirement": "Comorbidity requirement",
    "biomarker_requirement": "Biomarker requirement",
    "cardiovascular_risk_requirement": "Cardiovascular risk requirement",
    "stopping_rule_non_response": "Stopping rule for non-response",
    "maximum_treatment_duration": "Maximum treatment duration",
    "treatment_response_reassessment": "Treatment-response reassessment",
    "commercial_arrangement_condition": "Commercial arrangement condition",
    "grandfathering_clause": "Grandfathering clause",
    "phased_implementation_cohorts": "Phased implementation cohorts",
    "phased_rollout_cohorts": "Phased implementation cohorts",
    "secondary_care_prescribing_only": "Secondary-care prescribing only",
    "specialist_service_requirement": "Specialist weight-management service",
    "specialist_service_only": "Specialist weight-management service",
}


def restriction_label(token: str) -> str:
    """Readable label for a ``restriction_components`` token."""
    key = str(token or "").strip()
    if key in RESTRICTION_LABELS:
        return RESTRICTION_LABELS[key]
    return key.replace("_", " ").strip().capitalize() or "—"


def restriction_labels(tokens) -> tuple[str, ...]:
    """Map an iterable of tokens to labels, dropping blanks, order-preserving."""
    out: list[str] = []
    for token in tokens or ():
        label = restriction_label(token)
        if label and label != "—" and label not in out:
            out.append(label)
    return tuple(out)
