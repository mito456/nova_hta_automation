"""Gemini client for Milestone 2.5 classification verification.

Wraps the google-generativeai SDK with:
- configurable retry with exponential backoff
- request delay between calls (rate limiting)
- timeout handling
- structured failure taxonomy (config / api / timeout / invalid_json / schema)

The SDK model object is created through an injectable factory so unit tests
can mock Gemini without a real API key.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Callable

from pydantic import ValidationError

from .config import (
    GEMINI_API_KEY,
    VERIFICATION_MAX_RETRIES,
    VERIFICATION_TIMEOUT_SECONDS,
)
from .verification_models import GeminiVerificationResponse


class VerificationConfigError(RuntimeError):
    """Missing or invalid configuration (e.g. no API key)."""


class GeminiAPIError(RuntimeError):
    """Transient Gemini API failure (rate limit, quota, server error...)."""


class GeminiTimeoutError(GeminiAPIError):
    """Request timed out."""


class GeminiInvalidResponseError(GeminiAPIError):
    """Response was not valid JSON or failed schema validation."""


FAILURE_TYPE_FOR_EXCEPTION: dict[type[Exception], str] = {}


def _failure_type(exc: Exception) -> str:
    if isinstance(exc, VerificationConfigError):
        return "api_failure"
    if isinstance(exc, GeminiTimeoutError):
        return "timeout"
    if isinstance(exc, GeminiInvalidResponseError):
        return "invalid_json"
    if isinstance(exc, ValidationError):
        return "schema_validation"
    return "api_failure"


def default_model_factory(model_name: str, api_key: str, timeout: int) -> Any:
    """Create a google-generativeai GenerativeModel (JSON responses)."""
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name,
        generation_config=genai.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )


class GeminiVerifierClient:
    """Thin, resilient Gemini JSON client used by the verification engine."""

    def __init__(
        self,
        api_key: str | None = None,
        max_retries: int = VERIFICATION_MAX_RETRIES,
        timeout_seconds: int = VERIFICATION_TIMEOUT_SECONDS,
        request_delay_seconds: float = 0.0,
        model_factory: Callable[[str, str, int], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        primary_model_name: str = "",
        secondary_model_name: str = "",
        judge_model_name: str = "",
    ) -> None:
        self.api_key = api_key or GEMINI_API_KEY
        if not self.api_key:
            raise VerificationConfigError(
                "GEMINI_API_KEY not set; add it to .env before running verification"
            )
        if max_retries < 1:
            raise VerificationConfigError("max_retries must be >= 1")
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.request_delay_seconds = max(0.0, request_delay_seconds)
        self.primary_model_name = primary_model_name
        self.secondary_model_name = secondary_model_name or primary_model_name
        self.judge_model_name = judge_model_name or secondary_model_name or primary_model_name
        self._model_factory = model_factory or default_model_factory
        self._sleep = sleep_fn
        self._rng = rng or random.Random()
        self._models: dict[str, Any] = {}
        # Call counters for the verification report.
        self.calls_by_model: dict[str, int] = {}
        self.retries = 0

    def _get_model(self, model_name: str) -> Any:
        if model_name not in self._models:
            self._models[model_name] = self._model_factory(
                model_name, self.api_key, self.timeout_seconds
            )
        return self._models[model_name]

    def generate_json(
        self,
        model_name: str,
        prompt: str,
        response_model: type[GeminiVerificationResponse] = GeminiVerificationResponse,
    ) -> GeminiVerificationResponse:
        """Call Gemini and return a validated structured response.

        Retries transient failures with exponential backoff + jitter. Raises
        the most specific exception after retries are exhausted.
        """
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self.calls_by_model[model_name] = self.calls_by_model.get(model_name, 0) + 1
                model = self._get_model(model_name)
                response = model.generate_content(
                    prompt,
                    request_options={"timeout": self.timeout_seconds},
                )
                text = getattr(response, "text", None)
                if not text or not text.strip():
                    raise GeminiInvalidResponseError("empty response from Gemini")
                data = json.loads(text)
                parsed = response_model.model_validate(data)
                if self.request_delay_seconds:
                    self._sleep(self.request_delay_seconds)
                return parsed
            except GeminiInvalidResponseError as exc:
                last_exc = exc
                error = exc
            except (json.JSONDecodeError, ValidationError) as exc:
                last_exc = exc
                error = GeminiInvalidResponseError(
                    f"invalid Gemini response: {type(exc).__name__}: {exc}"
                )
            except TimeoutError as exc:  # pragma: no cover - SDK raises its own types too
                last_exc = exc
                error = GeminiTimeoutError(f"Gemini request timed out: {exc}")
            except Exception as exc:  # noqa: BLE001 - SDK error surface is broad
                last_exc = exc
                name = type(exc).__name__.lower()
                message = str(exc).lower()
                if "timeout" in name or "timed out" in message or "deadline" in message:
                    error = GeminiTimeoutError(f"Gemini request timed out: {exc}")
                else:
                    error = GeminiAPIError(f"{type(exc).__name__}: {exc}")

            if attempt < self.max_retries:
                self.retries += 1
                backoff = min(30.0, 2.0 ** (attempt - 1))
                jitter = self._rng.uniform(0, 0.5 * backoff)
                self._sleep(backoff + jitter)

        assert last_exc is not None
        raise error

    @staticmethod
    def failure_type(exc: Exception) -> str:
        return _failure_type(exc)
