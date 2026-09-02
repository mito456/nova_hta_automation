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
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

        # Lazy import so the package (and the mock path) load without google-genai.
        from hta_predictor.llm_client import GeminiClient

        self._client = GeminiClient(
            model_id=self.model,
            response_schema=GEMINI_VERIFICATION_RESPONSE_SCHEMA,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> LLMVerificationPayload:
        from hta_predictor.config import (
            GEMINI_MAX_RETRIES,
            GEMINI_RETRY_DELAY_SECONDS,
            GEMINI_TIMEOUT_SECONDS,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_error: Optional[Exception] = None
        attempts = max(1, GEMINI_MAX_RETRIES)
        for attempt in range(attempts):
            try:
                data = self._client.generate_json(messages, timeout=GEMINI_TIMEOUT_SECONDS)
            except json.JSONDecodeError as e:
                last_error = e
            except Exception as e:  # transport / API / empty-response
                last_error = e
            else:
                try:
                    return LLMVerificationPayload.model_validate(data)
                except ValidationError as e:
                    last_error = e

            if attempt < attempts - 1:
                time.sleep(GEMINI_RETRY_DELAY_SECONDS * (attempt + 1))

        raise RuntimeError(
            f"Gemini verification failed after {attempts} attempt(s): {last_error}"
        )
