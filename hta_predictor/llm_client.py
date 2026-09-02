"""Unified LLM client interface for Gemini and OpenRouter providers.

Provides a common interface for structured JSON extraction across providers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import requests


# ---------------------------------------------------------------------------
# Common interface
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    """Protocol for LLM clients that support structured JSON extraction."""

    provider: str
    model_id: str

    def generate_json(self, messages: list[dict[str, str]], timeout: int) -> list | dict: ...


# ---------------------------------------------------------------------------
# Gemini Client
# ---------------------------------------------------------------------------

@dataclass
class GeminiClient:
    """Gemini LLM client wrapping the google-genai SDK (``google.genai``).

    Migrated off the deprecated/EOL ``google.generativeai`` package, whose
    gRPC path was hanging on ``:generateContent`` in this environment while
    every other endpoint (models.list / models.get / countTokens) and a raw
    HTTP/1.1 ``:generateContent`` all succeeded. The public surface is
    unchanged: same ``provider`` / ``model_id`` attributes, same
    ``generate_json(messages, timeout)`` semantics (one call, JSON mode,
    ``json.loads`` of the response text), same config keys
    (``GEMINI_API_KEY`` / ``GEMINI_MODEL`` / ``GEMINI_TEMPERATURE``).

    ``response_schema`` is optional. When set (a google-genai-compatible schema
    dict / ``types.Schema`` / pydantic model), it is passed to Gemini native
    structured output so the contract does not have to be spelled out in the
    prompt. Callers that leave it ``None`` (the M3 extractor, ``create_client``)
    are unaffected.
    """

    provider: str = "gemini"
    model_id: str = ""
    response_schema: Any = None
    _client: Any = None
    _temperature: float = 0.1

    def __post_init__(self):
        from google import genai
        from .config import GEMINI_API_KEY, GEMINI_TEMPERATURE, validate_gemini_config

        valid, error = validate_gemini_config()
        if not valid:
            raise RuntimeError(f"Gemini configuration invalid: {error}")

        if not self.model_id:
            from .config import GEMINI_MODEL
            self.model_id = GEMINI_MODEL

        self._temperature = GEMINI_TEMPERATURE
        self._client = genai.Client(api_key=GEMINI_API_KEY)

    def generate_json(self, messages: list[dict[str, str]], timeout: int = 300) -> list | dict:
        """Call Gemini and return parsed JSON."""
        from google.genai import types

        # Convert messages to Gemini format: [system_prompt, user_prompt]
        contents = [m["content"] for m in messages]

        config_kwargs: dict[str, Any] = dict(
            temperature=self._temperature,
            response_mime_type="application/json",
            # No tools are ever passed here; disabling AFC avoids a per-call
            # advisory log line from google-genai.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            # google-genai expresses the request timeout in milliseconds.
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
        )
        if self.response_schema is not None:
            config_kwargs["response_schema"] = self.response_schema

        response = self._client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        text = response.text
        if not text:
            raise ValueError("Empty response from Gemini")

        return json.loads(text)


# ---------------------------------------------------------------------------
# OpenRouter Client
# ---------------------------------------------------------------------------

@dataclass
class OpenRouterClient:
    """OpenRouter LLM client using OpenAI-compatible HTTP API."""

    provider: str = "openrouter"
    model_id: str = ""
    _api_key: str = ""
    _base_url: str = ""

    def __post_init__(self):
        from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, validate_openrouter_config

        valid, error = validate_openrouter_config()
        if not valid:
            raise RuntimeError(f"OpenRouter configuration invalid: {error}")

        if not self.model_id:
            raise ValueError("OpenRouter model_id is required")

        # Enforce free-only
        if not self.model_id.endswith(":free"):
            raise ValueError(
                f"OpenRouter model {self.model_id} is not a free model. "
                "Only models ending with ':free' are allowed."
            )

        self._api_key = OPENROUTER_API_KEY
        self._base_url = (OPENROUTER_BASE_URL or "https://openrouter.ai/api/v1").rstrip("/")

    def generate_json(self, messages: list[dict[str, str]], timeout: int = 120) -> list | dict:
        """Call OpenRouter and return parsed JSON."""
        from .config import OPENROUTER_TIMEOUT_SECONDS
        timeout = OPENROUTER_TIMEOUT_SECONDS

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
        }

        response = requests.post(url, json=payload, headers=headers, timeout=timeout)

        if response.status_code == 429:
            raise RuntimeError(f"Rate limited by OpenRouter (429)")
        if response.status_code == 404:
            raise RuntimeError(f"Model {self.model_id} not found on OpenRouter (404)")
        if response.status_code == 503:
            raise RuntimeError(f"OpenRouter service unavailable (503)")
        if response.status_code >= 400:
            raise RuntimeError(f"OpenRouter API error {response.status_code}: {response.text[:500]}")

        data = response.json()
        content = data["choices"][0]["message"]["content"]

        if not content:
            raise ValueError("Empty response from OpenRouter")

        return json.loads(content)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_client(provider: str, model_id: str) -> LLMClient:
    """Create an LLM client for the specified provider."""
    if provider == "gemini":
        return GeminiClient(model_id=model_id)
    elif provider == "openrouter":
        return OpenRouterClient(model_id=model_id)
    else:
        raise ValueError(f"Unknown provider: {provider}")
