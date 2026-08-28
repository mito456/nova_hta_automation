"""Normalize loose company input into the frozen retrieval asset contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .contracts import AssetInput


CORE_FIELDS = (
    "development_phase", "mechanism", "target_population", "bmi_threshold",
    "comorbidities", "comparator", "mean_weight_loss", "trial_follow_up",
    "safety_profile", "treatment_duration", "weight_regain_assumption",
    "annual_price", "icer", "specialist_service_requirement", "stopping_rule",
)


def normalize_asset(value: AssetInput | Mapping[str, Any]) -> AssetInput:
    """Validate an asset and fill omitted fields with explicit unavailable values."""
    if isinstance(value, AssetInput):
        return value
    data = dict(value)
    data.setdefault("asset_name", "Unnamed asset")
    for field in CORE_FIELDS:
        if field in {"annual_price", "icer"}:
            data.setdefault(field, {"status": "not_available"})
        else:
            data.setdefault(field, {"value": None, "status": "not_available"})
    return AssetInput.model_validate(data)