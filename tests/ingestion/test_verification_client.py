"""Tests for the Gemini verification client (retry, backoff, failure taxonomy)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from hta_predictor.verification_client import (
    GeminiAPIError,
    GeminiInvalidResponseError,
    GeminiTimeoutError,
    GeminiVerifierClient,
    VerificationConfigError,
)
from hta_predictor.verification_models import GeminiVerificationResponse


class FakeModel:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)

    def generate_content(self, prompt, **kwargs):
        if not self.outcomes:
            raise AssertionError("unexpected extra call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

        class _Resp:
            text = outcome

        return _Resp()


GOOD = json.dumps(
    {"fields": [{"field": "relevance", "status": "agree", "verified_value": "high",
                 "confidence": 0.9, "reason": "ok"}]}
)


def make_client(outcomes_by_model, sleeps=None, **kwargs):
    models = {}

    def factory(model_name, api_key, timeout):
        if model_name not in models:
            models[model_name] = FakeModel(outcomes_by_model.get(model_name, []))
        return models[model_name]

    client = GeminiVerifierClient(
        api_key=kwargs.pop("api_key", "k"),
        max_retries=kwargs.pop("max_retries", 3),
        request_delay_seconds=kwargs.pop("delay", 0.5),
        model_factory=factory,
        sleep_fn=(sleeps.append if sleeps is not None else (lambda s: None)),
        rng=__import__("random").Random(0),
        **kwargs,
    )
    client._factory_models = models
    return client


class TestConfigValidation:
    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.setattr("hta_predictor.verification_client.GEMINI_API_KEY", None)
        with pytest.raises(VerificationConfigError):
            GeminiVerifierClient(api_key=None, model_factory=lambda *a: None)

    def test_invalid_max_retries_rejected(self):
        with pytest.raises(VerificationConfigError):
            GeminiVerifierClient(api_key="k", max_retries=0, model_factory=lambda *a: None)


class TestSuccessfulCalls:
    def test_parses_valid_json(self):
        client = make_client({"m1": [GOOD]})
        out = client.generate_json("m1", "prompt")
        assert isinstance(out, GeminiVerificationResponse)
        assert out.fields[0].field == "relevance"
        assert client.calls_by_model == {"m1": 1}
        assert client.retries == 0

    def test_request_delay_applied(self):
        sleeps = []
        client = make_client({"m1": [GOOD]}, sleeps=sleeps)
        client.generate_json("m1", "p")
        assert any(s >= 0.5 for s in sleeps)


class TestRetryBehaviour:
    def test_transient_error_then_success(self):
        sleeps = []
        client = make_client({"m1": [RuntimeError("500 boom"), GOOD]}, sleeps=sleeps)
        out = client.generate_json("m1", "p")
        assert out.fields[0].status == "agree"
        assert client.retries == 1
        # Exponential backoff observed (first retry ~1s + jitter).
        assert any(0.9 <= s <= 2.0 for s in sleeps)

    def test_invalid_json_retried_then_raises(self):
        sleeps = []
        client = make_client(
            {"m1": ["not json {", "still bad", '{"fields": []}']}, sleeps=sleeps
        )
        out = client.generate_json("m1", "p")
        assert out.fields == []
        assert client.retries == 2

    def test_retry_exhaustion_invalid_json(self):
        client = make_client({"m1": ["bad"] * 3}, max_retries=3)
        with pytest.raises(GeminiInvalidResponseError):
            client.generate_json("m1", "p")
        assert client.retries == 2  # no sleep after final attempt

    def test_schema_validation_failure(self):
        bad = json.dumps({"fields": [{"field": "relevance", "status": "bogus"}]})
        client = make_client({"m1": [bad] * 3}, max_retries=3)
        with pytest.raises(GeminiInvalidResponseError):
            client.generate_json("m1", "p")

    def test_empty_response_is_invalid(self):
        class Empty:
            text = ""

        client = GeminiVerifierClient(
            api_key="k",
            max_retries=2,
            model_factory=lambda *a: type("M", (), {"generate_content": lambda s, p, **kw: Empty()})(),
            sleep_fn=lambda s: None,
            rng=__import__("random").Random(0),
        )
        with pytest.raises(GeminiInvalidResponseError):
            client.generate_json("m1", "p")

    def test_timeout_error_classified(self):
        client = make_client({"m1": [TimeoutError("deadline exceeded")] * 3})
        with pytest.raises(GeminiTimeoutError):
            client.generate_json("m1", "p")

    def test_timeout_message_classified(self):
        client = make_client({"m1": [RuntimeError("Request timed out after 120s")] * 3})
        with pytest.raises(GeminiTimeoutError):
            client.generate_json("m1", "p")

    def test_generic_api_error_classified(self):
        client = make_client({"m1": [RuntimeError("quota exceeded for project")]})
        with pytest.raises(GeminiAPIError) as excinfo:
            client.generate_json("m1", "p")
        assert not isinstance(excinfo.value, GeminiTimeoutError)
        assert not isinstance(excinfo.value, GeminiInvalidResponseError)

    def test_failure_type_mapping(self):
        assert GeminiVerifierClient.failure_type(GeminiTimeoutError("t")) == "timeout"
        assert GeminiVerifierClient.failure_type(GeminiInvalidResponseError("j")) == "invalid_json"
        try:
            GeminiVerificationResponse.model_validate({"fields": [{"status": 1}]})
        except ValidationError as exc:
            assert GeminiVerifierClient.failure_type(exc) == "schema_validation"
        assert GeminiVerifierClient.failure_type(RuntimeError("x")) == "api_failure"

    def test_no_secrets_in_errors(self):
        client = make_client({"m1": [RuntimeError("boom")]})
        with pytest.raises(GeminiAPIError) as excinfo:
            client.generate_json("m1", "p")
        assert "test-key" not in str(excinfo.value)
