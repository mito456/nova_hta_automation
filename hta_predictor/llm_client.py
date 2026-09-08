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


class GeminiModelsExhausted(RuntimeError):
    """Every model in a ``GeminiClient`` fallback chain failed for one request.

    Distinct type so callers' outer retry loops can stop immediately instead of
    replaying the whole chain (the chain + per-model transient retries already
    ran inside ``generate_json``).
    """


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
    are unaffected. The same ``response_schema`` is applied to every model in
    the fallback chain, so structured output survives a fallback unchanged.

    ``models`` is the ordered fallback chain. ``generate_json`` tries each in
    order: 429 / 404 skip immediately to the next model (no per-model retry);
    503 / timeout / network do the normal per-model retries first and then fall
    back; a success stops the chain. ``model_id`` stays the *primary* model for
    back-compat; ``last_model_used`` records which model actually answered.
    """

    provider: str = "gemini"
    model_id: str = ""
    response_schema: Any = None
    models: tuple[str, ...] = ()
    log_tag: str = "GEMINI"
    last_model_used: str = ""
    # Fallback transparency (NOVA PART 11): set on every generate_json call.
    fell_back: bool = False
    fallback_reason: str = ""
    _client: Any = None
    _temperature: float = 0.1

    def __post_init__(self):
        from google import genai
        from .config import (
            GEMINI_API_KEY,
            GEMINI_MODEL,
            GEMINI_TEMPERATURE,
            resolve_gemini_models,
            validate_gemini_config,
        )

        valid, error = validate_gemini_config()
        if not valid:
            raise RuntimeError(f"Gemini configuration invalid: {error}")

        # Resolve the fallback chain. Precedence: explicit ``models=`` list >
        # explicit ``model_id=`` (pinned single model) > configured chain.
        if self.models:
            chain = resolve_gemini_models(list(self.models))
        elif self.model_id:
            chain = [self.model_id]
        else:
            chain = resolve_gemini_models(None)
        if not chain:
            chain = [GEMINI_MODEL]
        self.models = tuple(dict.fromkeys(chain))
        self.model_id = self.models[0]

        self._temperature = GEMINI_TEMPERATURE
        self._client = genai.Client(api_key=GEMINI_API_KEY)

    # ------------------------------------------------------------------
    def _generate_content_config(self, timeout: int) -> Any:
        from google.genai import types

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
            # Same schema for every model in the chain — fallback preserves
            # native structured output.
            config_kwargs["response_schema"] = self.response_schema
        return types.GenerateContentConfig(**config_kwargs)

    def generate_json(self, messages: list[dict[str, str]], timeout: int = 300) -> list | dict:
        """Call Gemini (with the model fallback chain) and return parsed JSON."""
        from google.genai import types  # noqa: F401  (kept for parity / lazy import)

        from .config import GEMINI_MAX_RETRIES, GEMINI_RETRY_DELAY_SECONDS
        from .diagnostics import describe_api_error, get_logger, log_api_error

        log = get_logger()
        tag = self.log_tag or "GEMINI"

        # Convert messages to Gemini format: [system_prompt, user_prompt]
        contents = [m["content"] for m in messages]
        gen_config = self._generate_content_config(timeout)

        chain = list(self.models) or [self.model_id]
        per_model_retries = max(1, GEMINI_MAX_RETRIES)
        last_error: Exception | None = None
        primary_model = chain[0] if chain else self.model_id
        self.fell_back = False
        self.fallback_reason = ""

        log.info("[GEMINI] temperature=%s timeout=%ss", self._temperature, timeout)

        for idx, model in enumerate(chain):
            next_model = chain[idx + 1] if idx + 1 < len(chain) else None
            log.info("[%s] model=%s", tag, model)
            log.info("[GEMINI] model=%s", model)
            log.info("[GEMINI] response_schema=%s", self.response_schema is not None)

            for attempt in range(per_model_retries):
                start = time.monotonic()
                try:
                    response = self._client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=gen_config,
                    )
                except Exception as exc:  # transport / API / quota
                    elapsed = time.monotonic() - start
                    last_error = exc
                    info = describe_api_error(exc)
                    status = info["http_status"]
                    err_name = str(info["error"])
                    log_api_error(log, "GEMINI", exc, elapsed=elapsed)

                    is_quota = status == 429 or "RESOURCE_EXHAUSTED" in err_name.upper()
                    is_missing = status == 404 or "NOT_FOUND" in err_name.upper()

                    if is_quota or is_missing:
                        # Do NOT burn per-model retries on an exhausted / absent
                        # model — mark it done for this request and fall back.
                        log.info("[GEMINI] %s %s", status or ("429" if is_quota else "404"), err_name)
                        if next_model:
                            log.info("[GEMINI] FALLBACK -> %s", next_model)
                        break

                    # 503 / timeout / network / unknown transient: keep the
                    # existing per-model retry behavior, then fall back.
                    if attempt < per_model_retries - 1:
                        delay = GEMINI_RETRY_DELAY_SECONDS * (attempt + 1)
                        log.info(
                            "[GEMINI] transient (status=%s) retry attempt=%s (sleep=%.1fs)",
                            status if status is not None else "n/a",
                            attempt + 2,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    log.info("[GEMINI] retries exhausted on %s (status=%s)", model, status)
                    if next_model:
                        log.info("[GEMINI] FALLBACK -> %s", next_model)
                    break

                elapsed = time.monotonic() - start
                text = response.text
                log.info("[GEMINI] elapsed=%.2fs", elapsed)
                log.info("[GEMINI] response_chars=%s", len(text) if text else 0)
                if not text:
                    last_error = ValueError("Empty response from Gemini")
                    log.info("[GEMINI] request FAILED")
                    log.info("[GEMINI] error=EmptyResponse")
                    if attempt < per_model_retries - 1:
                        delay = GEMINI_RETRY_DELAY_SECONDS * (attempt + 1)
                        log.info("[GEMINI] retry attempt=%s (sleep=%.1fs)", attempt + 2, delay)
                        time.sleep(delay)
                        continue
                    if next_model:
                        log.info("[GEMINI] FALLBACK -> %s", next_model)
                    break

                self.last_model_used = model
                if model != primary_model:
                    self.fell_back = True
                    self.fallback_reason = (
                        f"primary model {primary_model!r} unavailable "
                        f"({type(last_error).__name__ if last_error else 'unknown'}); served by {model!r}"
                    )
                log.info("[GEMINI] SUCCESS")
                return json.loads(text)

        log.info("[GEMINI] all %s model(s) exhausted", len(chain))
        raise GeminiModelsExhausted(
            f"Gemini request failed across {len(chain)} model(s) "
            f"[{', '.join(chain)}]: {last_error}"
        )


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
