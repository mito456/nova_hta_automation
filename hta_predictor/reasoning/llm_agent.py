"""
LLM client wrappers for the Workstream 3 reasoning step.

Live path — GeminiReasoningClient:
    WS3's live reasoning provider is Google Gemini. It reuses the shared
    `hta_predictor.llm_client.GeminiClient` (Gemini JSON mode,
    response_mime_type="application/json") rather than a second Gemini
    implementation. The model is asked for a single JSON object matching
    `LLMReasoningPayload`; the response is parsed with `json.loads`
    (inside GeminiClient) and validated with
    `LLMReasoningPayload.model_validate(...)`. If Gemini returns invalid
    JSON or JSON that does not fit the schema, the call is retried using
    the existing Gemini retry knobs (GEMINI_MAX_RETRIES /
    GEMINI_RETRY_DELAY_SECONDS); a persistent failure raises rather than
    silently accepting malformed output.

Legacy path — GroqReasoningClient (retained, not used by WS3):
    Groq's API is OpenAI-compatible (base_url
    https://api.groq.com/openai/v1), so it uses the `openai` SDK pointed
    at Groq and forces structure via a single forced tool call. Kept for
    reference / other callers; the live WS3 ReasoningAgent no longer
    instantiates it.

The tool's parameter schema (Groq path) is generated directly from the
`LLMReasoningPayload` Pydantic model, so the tool call arguments can be
validated straight back into that model.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .gemini_schema import to_gemini_schema
from .schema import (
    Driver,
    EvidenceGap,
    SuggestedRestriction,
    PreliminaryRecommendation,
)

# Live WS3 reasoning provider: Google Gemini.
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"

# Legacy Groq path (retained for reference / non-WS3 callers).
DEFAULT_MODEL = "llama-3.3-70b-versatile"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LLMReasoningPayload(BaseModel):
    """The subset of ReasoningOutput the LLM is responsible for.
    precedent_comparison, request_id, generated_by and model_used are
    filled in by code, not the model."""

    model_config = ConfigDict(extra="forbid")

    positive_drivers: list[Driver] = Field(default_factory=list)
    negative_drivers: list[Driver] = Field(default_factory=list)
    evidence_gaps: list[EvidenceGap] = Field(default_factory=list)
    suggested_restrictions: list[SuggestedRestriction] = Field(default_factory=list)
    preliminary_recommendation: PreliminaryRecommendation
    reasoning_narrative: str


# ---------------------------------------------------------------------------
# Live WS3 reasoning client — Google Gemini (JSON mode)
# ---------------------------------------------------------------------------

def _payload_json_schema_text() -> str:
    """The LLMReasoningPayload JSON Schema as text.

    Retained for tooling/inspection. The live Gemini path no longer embeds
    this in the prompt — it uses ``GEMINI_RESPONSE_SCHEMA`` (native structured
    output) instead. The legacy Groq path still builds its tool schema from
    ``LLMReasoningPayload.model_json_schema()`` via ``_tool_schema()``.
    """
    return json.dumps(LLMReasoningPayload.model_json_schema(), indent=2)


# Native structured-output schema for the WS3 payload, built once from the same
# Pydantic model that validates the response — so what Gemini is constrained to
# emit and what the result is checked against cannot drift apart. This replaces
# embedding the full JSON Schema (~2.3k tokens) in the prompt.
GEMINI_RESPONSE_SCHEMA = to_gemini_schema(LLMReasoningPayload)


class GeminiReasoningClient:
    """WS3 reasoning via Gemini JSON mode.

    Reuses `hta_predictor.llm_client.GeminiClient` (which sets
    response_mime_type="application/json" and parses the response with
    json.loads). The parsed JSON is validated with
    `LLMReasoningPayload.model_validate(...)`; malformed JSON or a schema
    mismatch is retried via the existing Gemini retry configuration and,
    if it never succeeds, raised.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "No Gemini API key found. Set GEMINI_API_KEY in the "
                "environment, or pass api_key= explicitly."
            )
        # Explicit model resolution so a stale config-level GEMINI_MODEL
        # default cannot silently override the WS3 reasoning model.
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

        # Imported lazily so the package imports (and the mock path runs)
        # without google-generativeai being installed.
        from ..llm_client import GeminiClient

        self._client = GeminiClient(
            model_id=self.model,
            response_schema=GEMINI_RESPONSE_SCHEMA,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> LLMReasoningPayload:
        from ..config import (
            GEMINI_MAX_RETRIES,
            GEMINI_RETRY_DELAY_SECONDS,
            GEMINI_TIMEOUT_SECONDS,
        )

        # The output contract is enforced by GEMINI_RESPONSE_SCHEMA (native
        # structured output) + LLMReasoningPayload.model_validate below, so it
        # is no longer spelled out in the prompt text.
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
            except Exception as e:  # transport / API / empty-response errors
                last_error = e
            else:
                try:
                    return LLMReasoningPayload.model_validate(data)
                except ValidationError as e:
                    last_error = e

            if attempt < attempts - 1:
                time.sleep(GEMINI_RETRY_DELAY_SECONDS * (attempt + 1))

        raise RuntimeError(
            f"Gemini reasoning failed after {attempts} attempt(s): {last_error}"
        )


# ---------------------------------------------------------------------------
# Legacy Groq client — retained for reference, not used by the WS3 agent
# ---------------------------------------------------------------------------

def _tool_schema() -> dict:
    schema = LLMReasoningPayload.model_json_schema()
    # OpenAI/Groq tool schemas want a clean JSON Schema without pydantic's
    # top-level "$defs"-only quirks; model_json_schema already inlines
    # via $defs + $ref, which Groq's tool-calling accepts, so pass through.
    return {
        "type": "function",
        "function": {
            "name": "submit_reasoning_output",
            "description": (
                "Submit the Workstream 3 reasoning result: drivers, evidence "
                "gaps, suggested restrictions, preliminary recommendation and "
                "narrative."
            ),
            "parameters": schema,
        },
    }


class GroqReasoningClient:
    """Thin wrapper around the Groq chat-completions endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: str = GROQ_BASE_URL,
        temperature: float = 0.2,
    ):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "No Groq API key found. Set GROQ_API_KEY in the "
                "environment, or pass api_key= explicitly."
            )
        self.model = model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
        self.base_url = base_url
        self.temperature = temperature

        # Imported lazily so the package can be imported (and the mock
        # path exercised) without the `openai` dependency being present.
        from openai import OpenAI

        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate(self, system_prompt: str, user_prompt: str) -> LLMReasoningPayload:
        tool = _tool_schema()
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": "submit_reasoning_output"}},
        )

        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            raise RuntimeError(
                f"Groq did not return a tool call. Raw content: {message.content!r}"
            )

        args_raw = tool_calls[0].function.arguments
        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Groq tool call arguments were not valid JSON: {args_raw!r}") from e

        try:
            return LLMReasoningPayload.model_validate(args)
        except ValidationError as e:
            raise RuntimeError(
                f"Groq tool call arguments did not match LLMReasoningPayload schema: {e}"
            ) from e
