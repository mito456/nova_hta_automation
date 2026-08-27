"""
Grok (xAI) client wrapper.

xAI's API is OpenAI-compatible (base_url https://api.x.ai/v1), so we use
the `openai` SDK pointed at xAI, and force structured output via a single
forced tool call rather than free-form JSON-in-prose. This is the
"function-calling / tool-use for guaranteed structure" approach.

The tool's parameter schema is generated directly from the
`LLMReasoningPayload` Pydantic model, so the tool call arguments can be
validated straight back into that model — if Grok returns something that
doesn't fit, Pydantic raises and the caller can retry/inspect rather than
silently accepting malformed output.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .schema import (
    Driver,
    EvidenceGap,
    SuggestedRestriction,
    PreliminaryRecommendation,
)

DEFAULT_MODEL = "grok-4-fast"
XAI_BASE_URL = "https://api.x.ai/v1"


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


def _tool_schema() -> dict:
    schema = LLMReasoningPayload.model_json_schema()
    # OpenAI/xAI tool schemas want a clean JSON Schema without pydantic's
    # top-level "$defs"-only quirks; model_json_schema already inlines
    # via $defs + $ref, which xAI's tool-calling accepts, so pass through.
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


class GrokReasoningClient:
    """Thin wrapper around the xAI Grok chat-completions endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: str = XAI_BASE_URL,
        temperature: float = 0.2,
    ):
        self.api_key = api_key or os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "No Grok API key found. Set XAI_API_KEY (or GROK_API_KEY) in the "
                "environment, or pass api_key= explicitly."
            )
        self.model = model or os.environ.get("GROK_MODEL", DEFAULT_MODEL)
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
                f"Grok did not return a tool call. Raw content: {message.content!r}"
            )

        args_raw = tool_calls[0].function.arguments
        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Grok tool call arguments were not valid JSON: {args_raw!r}") from e

        try:
            return LLMReasoningPayload.model_validate(args)
        except ValidationError as e:
            raise RuntimeError(
                f"Grok tool call arguments did not match LLMReasoningPayload schema: {e}"
            ) from e
