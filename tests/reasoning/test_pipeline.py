"""
Minimal smoke tests. Run with: python -m pytest tests/ -v
(or just: python tests/test_pipeline.py)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hta_predictor.reasoning import EvidencePacket, ReasoningAgent, ReasoningOutput
from hta_predictor.reasoning.precedent import build_precedent_comparison

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_evidence_packet.json"


def load_packet() -> EvidencePacket:
    with open(SAMPLE) as f:
        return EvidencePacket.model_validate(json.load(f))


def test_evidence_packet_parses():
    packet = load_packet()
    assert packet.request_id == "REQ-001"
    assert len(packet.precedents) == 2
    assert len(packet.retrieved_evidence) == 3
    assert len(packet.retrieval_warnings) == 4


def test_precedent_comparison_picks_rank_1():
    packet = load_packet()
    pc = build_precedent_comparison(packet)
    assert pc.closest_precedent_case_id == "TA875"
    assert pc.similarity_score == 0.81
    assert "TA1026" in pc.other_precedents_considered
    assert pc.similarities  # matching_features carried through
    assert pc.historical_restrictions


def test_precedent_comparison_empty_packet():
    packet = load_packet()
    packet.precedents = []
    pc = build_precedent_comparison(packet)
    assert pc.closest_precedent_case_id is None
    assert pc.similarities == []


def test_mock_agent_produces_valid_reasoning_output():
    packet = load_packet()
    agent = ReasoningAgent(use_mock=True)
    output = agent.run(packet)

    assert isinstance(output, ReasoningOutput)
    assert output.request_id == "REQ-001"
    assert output.precedent_comparison.closest_precedent_case_id == "TA875"
    assert len(output.negative_drivers) == len(packet.retrieval_warnings)
    assert len(output.evidence_gaps) == len(packet.retrieval_warnings)
    assert output.preliminary_recommendation is not None
    assert output.model_used == "mock"

    # round-trips through JSON cleanly (this is what gets handed to WS4)
    round_tripped = ReasoningOutput.model_validate_json(output.model_dump_json())
    assert round_tripped == output


def test_agent_requires_api_key_when_not_mocked(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    try:
        ReasoningAgent(use_mock=False)
        assert False, "expected RuntimeError for missing API key"
    except RuntimeError as e:
        assert "API key" in str(e)


if __name__ == "__main__":
    test_evidence_packet_parses()
    test_precedent_comparison_picks_rank_1()
    test_precedent_comparison_empty_packet()
    test_mock_agent_produces_valid_reasoning_output()

    class _FakeMonkeypatch:
        def delenv(self, name, raising=False):
            import os

            os.environ.pop(name, None)

    test_agent_requires_api_key_when_not_mocked(_FakeMonkeypatch())
    print("All tests passed.")
