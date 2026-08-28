"""Transparent structured similarity for theoretical assets and appraisal cases."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import AssetInput
from .models import AppraisalCase

SIMILARITY_WEIGHTS = {
    "population": 0.25,
    "clinical": 0.20,
    "comparator": 0.15,
    "economic": 0.15,
    "implementation": 0.10,
    "duration": 0.05,
    "evidence_maturity": 0.10,
}


def _value(value: Any) -> Any:
    value = getattr(value, "value", value)
    if value is not None:
        return value
    return getattr(value, "summary", None)


def _text(value: Any) -> str:
    value = _value(value)
    return str(value).strip().lower() if value is not None else ""


def numeric_similarity(left: Any, right: Any, scale: float | None = None) -> float | None:
    left, right = _value(left), _value(right)
    if left is None or right is None:
        return None
    try:
        left, right = float(left), float(right)
    except (TypeError, ValueError):
        return None
    denominator = scale if scale and scale > 0 else max(abs(left), abs(right), 1.0)
    return max(0.0, 1.0 - abs(left - right) / denominator)


def category_similarity(left: Any, right: Any) -> float | None:
    left, right = _text(left), _text(right)
    if not left or not right:
        return None
    return 1.0 if left == right else 0.0


def text_similarity(left: Any, right: Any) -> float | None:
    left, right = set(re.findall(r"[a-z0-9]+", _text(left))), set(re.findall(r"[a-z0-9]+", _text(right)))
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def set_similarity(left: Any, right: Any) -> float | None:
    def values(value: Any) -> set[str]:
        value = _value(value)
        if isinstance(value, str):
            return {value.strip().lower()} if value.strip() else set()
        return {str(item).strip().lower() for item in (value or ()) if str(item).strip()}
    left, right = values(left), values(right)
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def _asset_features(asset: AssetInput | Mapping[str, Any]) -> dict[str, Any]:
    get = asset.get if isinstance(asset, Mapping) else lambda name: getattr(asset, name, None)
    return {
        "population": get("target_population"),
        "clinical": (get("mechanism"), get("mean_weight_loss")),
        "comparator": get("comparator"),
        "economic": (get("annual_price"), get("icer")),
        "implementation": (get("specialist_service_requirement"), get("stopping_rule")),
        "duration": (get("trial_follow_up"), get("treatment_duration")),
        "evidence_maturity": get("development_phase"),
    }


def _case_features(case: AppraisalCase | Mapping[str, Any]) -> dict[str, Any]:
    get = case.get if isinstance(case, Mapping) else lambda name: getattr(case, name, None)
    return {
        "population": (get("population_age_group"), get("population_text")),
        "clinical": (get("mechanism"), get("mean_weight_loss_percent")),
        "comparator": get("comparator"),
        "economic": (get("annual_price"), get("icer")),
        "implementation": (get("specialist_service_required"), get("stopping_rule")),
        "duration": (get("trial_follow_up_weeks"), get("treatment_duration_years")),
        "evidence_maturity": get("evidence_maturity"),
    }


def _component(left: Any, right: Any) -> float | None:
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
            scores = [_component(a, b) for a, b in zip(left, right)]
        else:
            sequence = left if isinstance(left, (tuple, list)) else right
            scalar = right if isinstance(left, (tuple, list)) else left
            scores = [_component(item, scalar) for item in sequence]
        scores = [score for score in scores if score is not None]
        return sum(scores) / len(scores) if scores else None
    if isinstance(left, (list, set)) or isinstance(right, (list, set)):
        return set_similarity(left, right)
    if isinstance(left, bool) or isinstance(right, bool):
        return category_similarity(left, right)
    if isinstance(_value(left), (int, float)) and isinstance(_value(right), (int, float)):
        return numeric_similarity(left, right)
    return text_similarity(left, right) if " " in f"{left} {right}" else category_similarity(left, right)


def calculate_similarity(asset: AssetInput | Mapping[str, Any], case: AppraisalCase | Mapping[str, Any], weights: Mapping[str, float] | None = None) -> dict[str, Any]:
    selected = dict(weights or SIMILARITY_WEIGHTS)
    if any(value < 0 for value in selected.values()) or not math.isclose(sum(selected.values()), 1.0, abs_tol=1e-9):
        raise ValueError("similarity weights must be non-negative and sum to 1")
    left, right = _asset_features(asset), _case_features(case)
    scores = {name: _component(left[name], right[name]) for name in selected}
    known = [(selected[name], score) for name, score in scores.items() if score is not None]
    total = sum(weight * score for weight, score in known) / sum(weight for weight, _ in known) if known else 0.0
    return {"feature_similarity": {name: score for name, score in scores.items() if score is not None}, "structured_similarity": total}


structured_similarity = calculate_similarity