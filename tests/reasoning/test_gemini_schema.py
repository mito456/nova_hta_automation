"""Compatibility + contract-parity tests for the WS3 Gemini response schema.

Proves that `to_gemini_schema(LLMReasoningPayload)`:
  * is accepted by the installed google-generativeai SDK (marshals to a
    google.ai.generativelanguage.Schema without error);
  * contains none of the constructs that proto Schema rejects
    ($defs / $ref / title / default / anyOf / additionalProperties);
  * preserves every enum and every `required` list from the Pydantic contract;
  * preserves the nested SourceRef structure everywhere it appears;
  * does not alter LLMReasoningPayload validation itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hta_predictor.reasoning.gemini_schema import to_gemini_schema
from hta_predictor.reasoning.llm_agent import LLMReasoningPayload

GEMINI_SCHEMA = to_gemini_schema(LLMReasoningPayload)


def _walk(node):
    yield node
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def _all_keys(node) -> set[str]:
    keys: set[str] = set()
    for sub in _walk(node):
        if isinstance(sub, dict):
            keys.update(sub.keys())
    return keys


def test_no_proto_incompatible_constructs():
    keys = _all_keys(GEMINI_SCHEMA)
    for forbidden in ("$defs", "$ref", "title", "default", "anyOf", "additionalProperties"):
        assert forbidden not in keys, f"{forbidden!r} leaked into the Gemini schema"


def test_sdk_accepts_the_schema():
    """The isolated SDK-acceptance proof required before wiring it into production."""
    genai = pytest.importorskip("google.generativeai")
    from google.generativeai.types import generation_types

    cfg = genai.GenerationConfig(
        response_mime_type="application/json",
        response_schema=GEMINI_SCHEMA,
    )
    marshalled = generation_types.to_generation_config_dict(cfg)
    # If the dict were Schema-incompatible this raises ValueError / KeyError above.
    assert marshalled["response_schema"] is not None


def test_top_level_shape_and_required():
    assert GEMINI_SCHEMA["type"] == "object"
    assert set(GEMINI_SCHEMA["properties"]) == {
        "positive_drivers",
        "negative_drivers",
        "evidence_gaps",
        "suggested_restrictions",
        "preliminary_recommendation",
        "reasoning_narrative",
        # NOVA WS3 calibration + accountability (optional -> not in `required`).
        "domain_assessment",
        "decision_rationale",
    }
    assert sorted(GEMINI_SCHEMA["required"]) == ["preliminary_recommendation", "reasoning_narrative"]


def test_enums_preserved_exactly():
    raw = LLMReasoningPayload.model_json_schema()
    expected = {
        name: set(body["enum"])
        for name, body in raw["$defs"].items()
        if "enum" in body
    }
    assert expected, "no enums found in the Pydantic schema - test wiring broken"

    found: dict[str, set[str]] = {}
    for sub in _walk(GEMINI_SCHEMA):
        if isinstance(sub, dict) and "enum" in sub:
            found.setdefault(frozenset(sub["enum"]), set()).add(tuple(sub["enum"]))

    flat_found = {frozenset(e) for sub in _walk(GEMINI_SCHEMA) if isinstance(sub, dict) and "enum" in sub for e in [sub["enum"]]}
    for name, members in expected.items():
        assert frozenset(members) in flat_found, f"enum {name} ({sorted(members)}) missing from Gemini schema"


def _find_object(schema: dict, prop_path: list[str]) -> dict:
    node = schema
    for p in prop_path:
        node = node["properties"][p]
        while node.get("type") == "array":
            node = node["items"]
    return node


def test_nested_required_lists_preserved():
    driver = _find_object(GEMINI_SCHEMA, ["positive_drivers"])
    assert sorted(driver["required"]) == ["driver", "evidence_status", "importance", "rationale"]

    gap = _find_object(GEMINI_SCHEMA, ["evidence_gaps"])
    assert sorted(gap["required"]) == ["gap", "importance", "likely_impact", "recommended_action", "status"]

    restr = _find_object(GEMINI_SCHEMA, ["suggested_restrictions"])
    assert sorted(restr["required"]) == ["historical_basis", "inference_status", "restriction"]

    rec = _find_object(GEMINI_SCHEMA, ["preliminary_recommendation"])
    assert sorted(rec["required"]) == ["category", "confidence", "rationale"]

    sev = rec["properties"]["severity_modifier"]
    assert sev["required"] == ["rationale"]


def test_sourceref_structure_reachable_everywhere():
    for path in (
        ["positive_drivers"],
        ["negative_drivers"],
        ["evidence_gaps"],
        ["suggested_restrictions"],
    ):
        obj = _find_object(GEMINI_SCHEMA, path)
        src = obj["properties"]["sources"]["items"]
        assert set(src["properties"]) == {"chunk_id", "case_id", "note"}
        for f in src["properties"].values():
            assert f.get("nullable") is True

    rec = _find_object(GEMINI_SCHEMA, ["preliminary_recommendation"])
    sev_src = rec["properties"]["severity_modifier"]["properties"]["sources"]["items"]
    assert set(sev_src["properties"]) == {"chunk_id", "case_id", "note"}


def test_payload_validation_contract_unchanged():
    good = {
        "positive_drivers": [
            {
                "driver": "Reported weight-loss efficacy",
                "importance": "high",
                "evidence_status": "reported",
                "rationale": "20.5% mean weight loss at 68 weeks per the asset profile.",
                "sources": [{"note": "asset profile field: mean_weight_loss"}],
            }
        ],
        "negative_drivers": [],
        "evidence_gaps": [
            {
                "gap": "No active-comparator evidence",
                "status": "missing",
                "importance": "high",
                "likely_impact": "Weakens the committee's confidence in relative efficacy.",
                "recommended_action": "Supply a head-to-head trial.",
                "sources": [],
            }
        ],
        "suggested_restrictions": [
            {
                "restriction": "Specialist weight-management service only",
                "historical_basis": "Applied in TA875",
                "inference_status": "directly_precedented",
                "sources": [{"case_id": "TA875"}],
            }
        ],
        "preliminary_recommendation": {
            "category": "recommended_with_restrictions",
            "rationale": "Consistent with TA875 given comparable outcomes.",
            "confidence": "moderate",
        },
        "reasoning_narrative": "Closest precedent TA875 supports a restricted recommendation.",
    }
    obj = LLMReasoningPayload.model_validate(good)
    assert obj.preliminary_recommendation.category.value == "recommended_with_restrictions"
    # defaults still fill
    assert obj.preliminary_recommendation.severity_modifier.weight.value == "not_assessed"

    with pytest.raises(Exception):
        LLMReasoningPayload.model_validate({**good, "reasoning_narrative": 5, "unexpected": 1})

    bad_enum = {**good, "preliminary_recommendation": {**good["preliminary_recommendation"], "confidence": "very_high"}}
    with pytest.raises(Exception):
        LLMReasoningPayload.model_validate(bad_enum)
