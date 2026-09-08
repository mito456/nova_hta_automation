"""Embedding providers (NOVA hardening FIX 3.1).

A clean abstraction with two concrete implementations:

* ``HashingEmbeddingProvider`` — the existing local SHA-256 token-hash vector.
  Deterministic, offline, needs no model or network. It is **not** a semantic
  embedding and reports ``is_semantic = False`` so callers/metadata never claim
  otherwise.
* ``GeminiEmbeddingProvider`` — genuine semantic embeddings via the already
  installed ``google-genai`` (``text-embedding-004``). Opt-in, needs
  ``GEMINI_API_KEY``. Used when ``NOVA_EMBEDDINGS=gemini`` (or
  ``prefer_semantic=True``) and a key is present; otherwise the hashing
  provider is used and clearly labelled.

The provider is chosen once and cached per process so a model/client is not
re-created per request.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Protocol

from hta_predictor.config import RETRIEVAL_EMBEDDING_DIMENSIONS

from .lancedb_store import hashing_embedding


class EmbeddingProvider(Protocol):
    name: str
    is_semantic: bool
    dimensions: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbeddingProvider:
    is_semantic = False

    def __init__(self, dimensions: int = RETRIEVAL_EMBEDDING_DIMENSIONS):
        self.dimensions = dimensions
        self.name = f"hashing-v1[{dimensions}d]"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [hashing_embedding(t, self.dimensions) for t in texts]


class GeminiEmbeddingProvider:
    is_semantic = True
    name = "gemini:text-embedding-004"
    dimensions = 768

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("GeminiEmbeddingProvider requires GEMINI_API_KEY")
        from google import genai  # google-genai, already a dependency

        self._client = genai.Client(api_key=self.api_key)
        self._model = "text-embedding-004"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        # google-genai caps batch size; chunk conservatively.
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            resp = self._client.models.embed_content(model=self._model, contents=batch)
            out.extend(list(e.values) for e in resp.embeddings)
        return out


def _want_semantic(prefer_semantic: bool | None) -> bool:
    if prefer_semantic is not None:
        return prefer_semantic
    return os.environ.get("NOVA_EMBEDDINGS", "").strip().lower() in {"gemini", "semantic", "real"}


@lru_cache(maxsize=4)
def _cached_provider(semantic: bool) -> EmbeddingProvider:
    if semantic and os.environ.get("GEMINI_API_KEY"):
        try:
            return GeminiEmbeddingProvider()
        except Exception:  # pragma: no cover - fall back rather than break retrieval
            pass
    return HashingEmbeddingProvider()


def get_embedding_provider(prefer_semantic: bool | None = None) -> EmbeddingProvider:
    """Return the active embedding provider (process-cached).

    Falls back to the labelled hashing provider whenever a genuine semantic
    provider is not available — it never silently pretends the fallback is
    semantic.
    """
    return _cached_provider(_want_semantic(prefer_semantic))
