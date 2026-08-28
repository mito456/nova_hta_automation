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
    """Gemini LLM client wrapping google.generativeai."""

    provider: str = "gemini"
    model_id: str = ""
    _model: Any = None

    def __post_init__(self):
        import google.generativeai as genai
        from .config import GEMINI_API_KEY, GEMINI_TEMPERATURE, validate_gemini_config

        valid, error = validate_gemini_config()
        if not valid:
            raise RuntimeError(f"Gemini configuration invalid: {error}")

        if not self.model_id:
            from .config import GEMINI_MODEL
            self.model_id = GEMINI_MODEL

        genai.configure(api_key=GEMINI_API_KEY)
        self._model = genai.GenerativeModel(
            self.model_id,
            generation_config=genai.GenerationConfig(
                temperature=GEMINI_TEMPERATURE,
                response_mime_type="application/json",
            ),
        )

    def generate_json(self, messages: list[dict[str, str]], timeout: int = 300) -> list | dict:
        """Call Gemini and return parsed JSON."""
        # Convert messages to Gemini format: [system_prompt, user_prompt]
        contents = [m["content"] for m in messages]

        response = self._model.generate_content(
            contents,
            request_options={"timeout": timeout},
        )

        if not response.text:
            raise ValueError("Empty response from Gemini")

        return json.loads(response.text)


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
