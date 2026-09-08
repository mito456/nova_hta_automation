"""NOVA WS4 PART 10 — WS4 criticises, it never silently rewrites the WS3
recommendation into another class."""

from __future__ import annotations

import json
from pathlib import Path

from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.agent import ReasoningAgent
from hta_predictor.reasoning_verification import ReasoningVerifier

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_evidence_packet.json"


def test_ws4_mock_does_not_change_ws3_recommendation():
    packet = WS3Packet.model_validate(json.loads(SAMPLE.read_text()))
    reasoning = ReasoningAgent(use_mock=True).run(packet)

    before = reasoning.model_dump(mode="json")
    before_category = reasoning.preliminary_recommendation.category

    result = ReasoningVerifier(use_mock=True).verify(packet, reasoning)

    # the ReasoningOutput object is untouched
    assert reasoning.model_dump(mode="json") == before
    assert reasoning.preliminary_recommendation.category == before_category
    # WS4 only reports; it has no field that restates a replacement category
    assert not hasattr(result, "revised_recommendation")
    assert result.reasoning_model_used == reasoning.model_used
    # integrity checks confirm immutability
    names = {c.name for c in result.deterministic_checks}
    assert {"reasoning_output_not_mutated", "precedent_comparison_not_mutated"} <= names
    for c in result.deterministic_checks:
        if c.name in ("reasoning_output_not_mutated", "precedent_comparison_not_mutated"):
            assert c.passed
