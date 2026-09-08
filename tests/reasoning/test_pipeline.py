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
    # NOVA hardening FIX 2.1/2.2: a retrieval warning is no longer mechanically
    # turned into BOTH a negative driver AND an evidence gap. Each non-diagnostic
    # warning yields at least a gap; some also yield a driver, per issue
    # semantics. So gaps track the (non-diagnostic) warning count, drivers are a
    # subset, and neither is fabricated beyond the warnings + asset signals.
    from hta_predictor.retrieval.warning_kinds import is_diagnostic_warning

    real_warnings = [
        w for w in packet.retrieval_warnings
        if not is_diagnostic_warning(w.code or w.category, w.message)
    ]
    assert len(output.evidence_gaps) == len(real_warnings)
    assert 0 < len(output.negative_drivers) <= len(real_warnings)
    # FIX 2.4: every recommended action is issue-specific and distinct
    actions = [g.recommended_action for g in output.evidence_gaps]
    assert len(actions) == len(set(actions))
    assert output.preliminary_recommendation is not None
    assert output.model_used == "mock"

    # round-trips through JSON cleanly (this is what gets handed to WS4)
    round_tripped = ReasoningOutput.model_validate_json(output.model_dump_json())
    assert round_tripped == output


def test_agent_requires_api_key_when_not_mocked(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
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
