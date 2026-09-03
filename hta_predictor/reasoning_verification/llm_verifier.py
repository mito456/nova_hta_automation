"""
LLM critic for Workstream 4.

Mirrors ``hta_predictor.reasoning.llm_agent.GeminiReasoningClient``: it reuses the
shared ``hta_predictor.llm_client.GeminiClient`` (Gemini JSON mode) with a native
``response_schema`` built from the same Pydantic model that validates the reply,
and retries malformed JSON / schema mismatches using the existing Gemini retry
configuration. A persistent failure raises ``RuntimeError`` rather than returning
an untrustworthy result — ``verifier.py`` turns that into ``overall_status =
failed``.

The critic only ever sees the EvidencePacket, the ReasoningOutput and the
deterministic findings (assembled in ``prompts.py``). No other context.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hta_predictor.reasoning.gemini_schema import to_gemini_schema
from hta_predictor.reasoning.schema import SourceRef

from .schema import ClaimType, SupportLevel

# WS4 shares WS3's live reasoning provider.
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"


class LLMClaimCheck(BaseModel):
    """One claim verdict as returned by the critic model."""

    model_config = ConfigDict(extra="forbid")

    claim: str
    claim_type: ClaimType
    support_level: SupportLevel
    cited_sources: list[SourceRef] = Field(default_factory=list)
    reason: str
    required_revision: Optional[str] = None


class LLMVerificationPayload(BaseModel):
    """The full structured reply the critic model must return."""

    model_config = ConfigDict(extra="forbid")

    claim_checks: list[LLMClaimCheck] = Field(default_factory=list)
    overall_assessment: str
    critical_issues: list[str] = Field(default_factory=list)


# Native structured-output schema, built once from the same model that validates
# the response (identical pattern to WS3's GEMINI_RESPONSE_SCHEMA).
GEMINI_VERIFICATION_RESPONSE_SCHEMA = to_gemini_schema(LLMVerificationPayload)


class GeminiCriticClient:
    """WS4 verification via Gemini JSON mode + native structured output."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "No Gemini API key found. Set GEMINI_API_KEY in the environment, "
                "or pass api_key= explicitly."
            )
        # Ordered fallback chain (shares WS3's config). ``model`` pins one model;
        # ``None`` uses the configured GEMINI_MODELS chain.
        from hta_predictor.config import resolve_gemini_models

        self.models = resolve_gemini_models(model)
        self.model = self.models[0]
        self.last_model_used: Optional[str] = None

        # Lazy import so the package (and the mock path) load without google-genai.
        from hta_predictor.llm_client import GeminiClient

        self._client = GeminiClient(
            models=tuple(self.models),
            response_schema=GEMINI_VERIFICATION_RESPONSE_SCHEMA,
            log_tag="WS4",
        )

    def generate(self, system_prompt: str, user_prompt: str) -> LLMVerificationPayload:
        from hta_predictor.config import (
            GEMINI_MAX_RETRIES,
            GEMINI_RETRY_DELAY_SECONDS,
            GEMINI_TIMEOUT_SECONDS,
        )
        from hta_predictor.diagnostics import get_logger

        log = get_logger()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_error: Optional[Exception] = None
        attempts = max(1, GEMINI_MAX_RETRIES)
        log.info(
            "[WS4] Gemini request START (models=%s, max_attempts=%s)",
            ",".join(self.models),
            attempts,
        )
        for attempt in range(attempts):
            log.info("[WS4] attempt=%s", attempt + 1)
            t0 = time.monotonic()
            try:
                # generate_json applies the model fallback chain + per-model
                # transient retries internally.
                data = self._client.generate_json(messages, timeout=GEMINI_TIMEOUT_SECONDS)
            except json.JSONDecodeError as e:
                last_error = e
                log.info("[WS4] attempt=%s FAILED: invalid JSON (%s)", attempt + 1, e)
            except Exception as e:  # every model exhausted (fallback done downstream)
                last_error = e
                log.info("[WS4] attempt=%s FAILED: %s", attempt + 1, type(e).__name__)
                break
            else:
                try:
                    payload = LLMVerificationPayload.model_validate(data)
                    self.last_model_used = getattr(self._client, "last_model_used", "") or self.model
                    log.info(
                        "[WS4] attempt=%s OK (model=%s, elapsed=%.2fs)",
                        attempt + 1,
                        self.last_model_used,
                        time.monotonic() - t0,
                    )
                    log.info("[WS4] Gemini request SUCCESS")
                    return payload
                except ValidationError as e:
                    last_error = e
                    log.info("[WS4] attempt=%s FAILED: schema validation", attempt + 1)

            if attempt < attempts - 1:
                delay = GEMINI_RETRY_DELAY_SECONDS * (attempt + 1)
                log.info("[WS4] RETRY attempt=%s (sleep=%.1fs)", attempt + 2, delay)
                time.sleep(delay)

        log.info("[WS4] FINAL FAILURE: %s", last_error)
        raise RuntimeError(f"Gemini verification failed: {last_error}")
