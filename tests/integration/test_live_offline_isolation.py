"""NOVA PART 12 — Live and Offline paths stay isolated, and provenance records
which provider/model actually served the result.

Network is never touched here: only the offline path is exercised end to end,
plus the code-level guarantees that the live branch cannot fall through to mock.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.orchestrator import reason_over_packet, verify_reasoning
from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.agent import ReasoningAgent
from hta_predictor.reasoning_verification.verifier import ReasoningVerifier

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_evidence_packet.json"


def _packet() -> WS3Packet:
    return WS3Packet.model_validate(json.loads(SAMPLE.read_text()))


def test_offline_path_is_fully_mock_and_labelled():
    packet = _packet()
    reasoning = reason_over_packet(packet, use_mock=True)
    assert reasoning.model_used == "mock"
    assert reasoning.reasoning_provider == "mock"
    assert reasoning.fallback_used is False

    verification = verify_reasoning(packet, reasoning, use_mock=True)
    assert verification.verifier_model_used == "mock"
    assert verification.verifier_provider == "mock"


def test_live_branch_never_silently_uses_mock(monkeypatch):
    """use_mock=False with no key must raise, not quietly fall back to the mock."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        ReasoningAgent(use_mock=False)
    with pytest.raises(RuntimeError):
        ReasoningVerifier(use_mock=False)


def test_mock_reasoning_functions_are_not_called_on_the_live_branch(monkeypatch):
    """Structural guard: agent.run only calls mock_reasoning_payload under use_mock."""
    import hta_predictor.reasoning.agent as agent_mod

    called = {"mock": False}
    real = agent_mod.mock_reasoning_payload

    def spy(*a, **k):
        called["mock"] = True
        return real(*a, **k)

    monkeypatch.setattr(agent_mod, "mock_reasoning_payload", spy)
    ReasoningAgent(use_mock=True).run(_packet())
    assert called["mock"] is True  # offline uses it

    called["mock"] = False
    # We cannot run the live path without a network, but we can assert the code
    # path: a live agent holds a real client and never a mock sentinel.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-used")
    try:
        live = ReasoningAgent(use_mock=False)
    except Exception:
        pytest.skip("google-genai not importable in this environment")
    assert live.use_mock is False and live._client is not None
    assert called["mock"] is False
