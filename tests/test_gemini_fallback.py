"""Ordered Gemini model fallback chain (GeminiClient + WS3/WS4 wrappers).

All offline: the google-genai SDK client is replaced with a scripted fake, so
no real Gemini quota is consumed. API errors (429 / 404 / 503) are mocked to the
shape of ``google.genai.errors.APIError`` (``.code`` / ``.status`` / ``.details``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hta_predictor.llm_client as llm_client_mod
from hta_predictor.llm_client import GeminiClient, GeminiModelsExhausted

SAMPLE_PACKET = Path(__file__).resolve().parents[0] / ".." / "examples" / "sample_evidence_packet.json"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeAPIError(Exception):
    """Mimics google.genai.errors.APIError for describe_api_error() duck typing."""

    def __init__(self, code: int, status: str, message: str = "", details: dict | None = None):
        super().__init__(f"{code} {status}. {message}")
        self.code = code
        self.status = status
        self.message = message or status
        self.details = details or {
            "error": {"code": code, "status": status, "message": message or status}
        }


def quota_error() -> FakeAPIError:
    return FakeAPIError(
        429,
        "RESOURCE_EXHAUSTED",
        "You exceeded your current quota",
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                                "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                                "quotaValue": "15",
                            }
                        ],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"},
                ],
            }
        },
    )


def not_found_error() -> FakeAPIError:
    return FakeAPIError(404, "NOT_FOUND", "This model is no longer available")


def unavailable_error() -> FakeAPIError:
    return FakeAPIError(503, "UNAVAILABLE", "The model is overloaded")


class _Resp:
    def __init__(self, text: str):
        self.text = text


class FakeModels:
    """`.generate_content` consumes a per-model script of outcomes."""

    def __init__(self, script: dict[str, list], success_text: str):
        # script: {model_name: [outcome, outcome, ...]} where an outcome is an
        # Exception instance (raised) or "ok" (returns success_text).
        self._script = {k: list(v) for k, v in script.items()}
        self._success_text = success_text
        self.calls: list[tuple[str, object]] = []  # (model, config)

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, config))
        outcomes = self._script.get(model, ["ok"])
        outcome = outcomes.pop(0) if outcomes else "ok"
        if isinstance(outcome, Exception):
            raise outcome
        return _Resp(self._success_text)


class FakeGenAIClient:
    def __init__(self, models: FakeModels):
        self.models = models


@pytest.fixture(autouse=True)
def _no_sleep_fast_retries(monkeypatch):
    monkeypatch.setattr(llm_client_mod.time, "sleep", lambda *_a, **_k: None)
    import hta_predictor.config as cfg

    monkeypatch.setattr(cfg, "GEMINI_MAX_RETRIES", 3, raising=False)
    monkeypatch.setattr(cfg, "GEMINI_RETRY_DELAY_SECONDS", 0.0, raising=False)
    monkeypatch.setattr(cfg, "GEMINI_TIMEOUT_SECONDS", 5, raising=False)


def _client_with_script(script: dict, *, models, response_schema=None, success_text='{"ok": true}'):
    client = GeminiClient(models=tuple(models), response_schema=response_schema, log_tag="TEST")
    fake_models = FakeModels(script, success_text)
    client._client = FakeGenAIClient(fake_models)
    return client, fake_models


CHAIN = ["model-a", "model-b", "model-c"]


# ---------------------------------------------------------------------------
# GeminiClient.generate_json — fallback rules
# ---------------------------------------------------------------------------

def test_first_model_succeeds_no_fallback():
    client, fake = _client_with_script({"model-a": ["ok"]}, models=CHAIN)
    out = client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert out == {"ok": True}
    assert [m for m, _ in fake.calls] == ["model-a"]
    assert client.last_model_used == "model-a"


def test_first_model_429_falls_back_to_second():
    client, fake = _client_with_script(
        {"model-a": [quota_error()], "model-b": ["ok"]}, models=CHAIN
    )
    out = client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert out == {"ok": True}
    # model-a tried exactly once (no per-model retry on 429), then model-b.
    assert [m for m, _ in fake.calls] == ["model-a", "model-b"]
    assert client.last_model_used == "model-b"


def test_first_model_404_falls_back_to_second():
    client, fake = _client_with_script(
        {"model-a": [not_found_error()], "model-b": ["ok"]}, models=CHAIN
    )
    out = client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert out == {"ok": True}
    assert [m for m, _ in fake.calls] == ["model-a", "model-b"]
    assert client.last_model_used == "model-b"


def test_first_model_503_retries_then_falls_back():
    # model-a: 503 on every attempt (3), then fall back; model-b succeeds.
    client, fake = _client_with_script(
        {"model-a": [unavailable_error(), unavailable_error(), unavailable_error()],
         "model-b": ["ok"]},
        models=CHAIN,
    )
    out = client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert out == {"ok": True}
    model_calls = [m for m, _ in fake.calls]
    assert model_calls == ["model-a", "model-a", "model-a", "model-b"]
    assert client.last_model_used == "model-b"


def test_503_then_success_on_same_model_no_fallback():
    client, fake = _client_with_script(
        {"model-a": [unavailable_error(), "ok"]}, models=CHAIN
    )
    out = client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert out == {"ok": True}
    assert [m for m, _ in fake.calls] == ["model-a", "model-a"]
    assert client.last_model_used == "model-a"


def test_all_models_fail_raises_models_exhausted():
    client, fake = _client_with_script(
        {"model-a": [quota_error()], "model-b": [quota_error()], "model-c": [quota_error()]},
        models=CHAIN,
    )
    with pytest.raises(GeminiModelsExhausted, match="across 3 model"):
        client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert [m for m, _ in fake.calls] == ["model-a", "model-b", "model-c"]


def test_mixed_429_then_503_retry_then_success():
    client, fake = _client_with_script(
        {
            "model-a": [quota_error()],                       # -> immediate fallback
            "model-b": [unavailable_error(), unavailable_error(), unavailable_error()],  # retries, then fallback
            "model-c": ["ok"],
        },
        models=CHAIN,
    )
    out = client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert out == {"ok": True}
    assert [m for m, _ in fake.calls] == [
        "model-a", "model-b", "model-b", "model-b", "model-c",
    ]
    assert client.last_model_used == "model-c"


def test_response_schema_preserved_across_fallback():
    schema = {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}, "required": ["ok"]}
    client, fake = _client_with_script(
        {"model-a": [quota_error()], "model-b": ["ok"]}, models=CHAIN, response_schema=schema
    )
    client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    # Every generate_content call (model-a AND the model-b fallback) got the
    # exact same config object carrying the response_schema.
    assert len(fake.calls) == 2
    configs = [cfg for _, cfg in fake.calls]
    for cfg in configs:
        assert getattr(cfg, "response_schema", None) == schema
        assert cfg.response_mime_type == "application/json"
    assert configs[0] is configs[1]  # one config reused for the whole chain


def test_pinned_single_model_id_has_no_fallback():
    client, fake = _client_with_script({"only-model": [quota_error()]}, models=["only-model"])
    # model_id= path (pinned) resolves to a 1-element chain.
    assert client.models == ("only-model",)
    with pytest.raises(GeminiModelsExhausted, match="across 1 model"):
        client.generate_json([{"role": "user", "content": "hi"}], timeout=5)
    assert [m for m, _ in fake.calls] == ["only-model"]


# ---------------------------------------------------------------------------
# WS3 / WS4 wrappers identify the model that actually answered
# ---------------------------------------------------------------------------

def _load_packet():
    from hta_predictor.reasoning import EvidencePacket

    return EvidencePacket.model_validate(json.loads(SAMPLE_PACKET.read_text(encoding="utf-8")))


def test_ws3_reports_fallback_model(monkeypatch):
    from hta_predictor.reasoning.llm_agent import GeminiReasoningClient
    from hta_predictor.reasoning.mock import mock_reasoning_payload
    from hta_predictor.reasoning.precedent import build_precedent_comparison

    packet = _load_packet()
    pc = build_precedent_comparison(packet)
    payload_json = mock_reasoning_payload(packet, pc).model_dump_json()

    client = GeminiReasoningClient(api_key="x", model=None)
    assert client.models == ["gemini-flash-latest", "gemini-3.5-flash", "gemini-flash-lite-latest"]

    fake_models = FakeModels(
        {client.models[0]: [quota_error()], client.models[1]: ["ok"]},
        success_text=payload_json,
    )
    client._client._client = FakeGenAIClient(fake_models)

    out = client.generate("sys", "user")
    assert out.reasoning_narrative  # parsed a real payload
    assert client.last_model_used == client.models[1]
    assert [m for m, _ in fake_models.calls] == [client.models[0], client.models[1]]


def test_ws4_reports_fallback_model():
    from hta_predictor.reasoning_verification.llm_verifier import (
        GeminiCriticClient,
        LLMClaimCheck,
        LLMVerificationPayload,
    )
    from hta_predictor.reasoning_verification.schema import ClaimType, SupportLevel

    payload_json = LLMVerificationPayload(
        claim_checks=[
            LLMClaimCheck(
                claim="c",
                claim_type=ClaimType.PRECEDENT_CLAIM,
                support_level=SupportLevel.VERIFIED,
                cited_sources=[],
                reason="r",
            )
        ],
        overall_assessment="ok",
        critical_issues=[],
    ).model_dump_json()

    client = GeminiCriticClient(api_key="x", model=None)
    assert client.models[0] == "gemini-flash-latest"

    fake_models = FakeModels(
        {client.models[0]: [not_found_error()], client.models[1]: ["ok"]},
        success_text=payload_json,
    )
    client._client._client = FakeGenAIClient(fake_models)

    out = client.generate("sys", "user")
    assert out.overall_assessment == "ok"
    assert client.last_model_used == client.models[1]


def test_ws3_all_models_exhausted_raises_runtime_error():
    from hta_predictor.reasoning.llm_agent import GeminiReasoningClient

    client = GeminiReasoningClient(api_key="x", model=None)
    fake_models = FakeModels({m: [quota_error()] for m in client.models}, success_text="{}")
    client._client._client = FakeGenAIClient(fake_models)

    with pytest.raises(RuntimeError, match="Gemini reasoning failed"):
        client.generate("sys", "user")
    # Every model tried once (429 => no per-model retry), and the WS3 outer loop
    # did NOT replay the whole chain.
    assert [m for m, _ in fake_models.calls] == client.models


def test_ws4_all_models_exhausted_maps_to_failed():
    from hta_predictor.reasoning import ReasoningAgent
    from hta_predictor.reasoning_verification import OverallStatus, ReasoningVerifier

    base_packet = _load_packet()
    base_reasoning = ReasoningAgent(use_mock=True).run(base_packet)

    verifier = ReasoningVerifier(api_key="x", use_mock=False)
    fake_models = FakeModels(
        {m: [quota_error()] for m in verifier._client.models}, success_text="{}"
    )
    verifier._client._client._client = FakeGenAIClient(fake_models)

    out = verifier.verify(base_packet, base_reasoning)
    assert out.overall_status is OverallStatus.FAILED
    assert [m for m, _ in fake_models.calls] == verifier._client.models
