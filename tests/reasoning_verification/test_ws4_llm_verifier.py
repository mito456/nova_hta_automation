"""GeminiCriticClient retry / malformed-response handling, with a fake SDK client.

No real Gemini calls: hta_predictor.llm_client.GeminiClient is monkeypatched.
"""

from __future__ import annotations

import json

import pytest

import hta_predictor.llm_client as llm_client_mod
import hta_predictor.reasoning_verification.llm_verifier as llm_verifier_mod
from hta_predictor.reasoning_verification import OverallStatus, ReasoningVerifier
from hta_predictor.reasoning_verification.llm_verifier import (
    GeminiCriticClient,
    LLMClaimCheck,
    LLMVerificationPayload,
)
from hta_predictor.reasoning_verification.schema import ClaimType, SupportLevel


def _valid_payload_dict() -> dict:
    payload = LLMVerificationPayload(
        claim_checks=[
            LLMClaimCheck(
                claim="Closest precedent is TA875",
                claim_type=ClaimType.PRECEDENT_CLAIM,
                support_level=SupportLevel.VERIFIED,
                cited_sources=[],
                reason="matches recompute",
                required_revision=None,
            )
        ],
        overall_assessment="looks fine",
        critical_issues=[],
    )
    return payload.model_dump(mode="json")


class _FakeGeminiClient:
    """Drop-in for hta_predictor.llm_client.GeminiClient. `queue` drives replies."""

    queue: list = []

    def __init__(self, model_id="", response_schema=None, **_kw):
        self.model_id = model_id or "fake-model"

    def generate_json(self, messages, timeout=300):
        item = type(self).queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    monkeypatch.setattr(llm_verifier_mod.time, "sleep", lambda *_a, **_k: None)
    import hta_predictor.config as cfg

    monkeypatch.setattr(cfg, "GEMINI_MAX_RETRIES", 3, raising=False)
    monkeypatch.setattr(cfg, "GEMINI_RETRY_DELAY_SECONDS", 0.0, raising=False)
    monkeypatch.setattr(cfg, "GEMINI_TIMEOUT_SECONDS", 5, raising=False)


@pytest.fixture
def fake_client(monkeypatch):
    _FakeGeminiClient.queue = []
    monkeypatch.setattr(llm_client_mod, "GeminiClient", _FakeGeminiClient)
    return _FakeGeminiClient


def test_valid_first_response(fake_client):
    fake_client.queue = [_valid_payload_dict()]
    client = GeminiCriticClient(api_key="x", model="fake-model")
    result = client.generate("sys", "user")
    assert isinstance(result, LLMVerificationPayload)
    assert result.claim_checks[0].claim_type is ClaimType.PRECEDENT_CLAIM


def test_retries_after_malformed_then_succeeds(fake_client):
    fake_client.queue = [
        json.JSONDecodeError("bad", "", 0),          # attempt 1: not JSON
        {"claim_checks": [], "critical_issues": []},  # attempt 2: missing overall_assessment
        _valid_payload_dict(),                        # attempt 3: good
    ]
    client = GeminiCriticClient(api_key="x")
    result = client.generate("sys", "user")
    assert result.overall_assessment == "looks fine"
    assert fake_client.queue == []


def test_persistent_malformed_raises_runtime_error(fake_client):
    fake_client.queue = [{"nope": True} for _ in range(10)]
    client = GeminiCriticClient(api_key="x")
    with pytest.raises(RuntimeError, match="Gemini verification failed"):
        client.generate("sys", "user")


def test_verifier_maps_llm_failure_to_failed_status(fake_client, base_packet, base_reasoning):
    fake_client.queue = [{"nope": True} for _ in range(10)]
    verifier = ReasoningVerifier(api_key="x", use_mock=False)
    out = verifier.verify(base_packet, base_reasoning)

    assert out.overall_status is OverallStatus.FAILED
    assert any("critic LLM" in ci.lower() or "llm failure" in ci.lower() for ci in out.critical_issues)
    # Deterministic checks still ran and inputs were not mutated.
    assert any(c.name == "cited_sources_resolve" for c in out.deterministic_checks)
    assert next(
        c for c in out.deterministic_checks if c.name == "evidence_packet_not_mutated"
    ).passed


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Gemini API key"):
        GeminiCriticClient()
