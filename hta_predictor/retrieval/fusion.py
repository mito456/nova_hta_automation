"""Rank-based result fusion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from typing import Any


def rrf_score(result_lists: Sequence[Iterable[Any]], k: int = 60, key: str | None = None) -> dict[Hashable, float]:
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: defaultdict[Hashable, float] = defaultdict(float)
    for results in result_lists:
        for rank, result in enumerate(results, 1):
            identity = result.get(key) if key and isinstance(result, dict) else getattr(result, key) if key else result
            scores[identity] += 1.0 / (k + rank)
    return dict(scores)


def fuse_results(result_lists: Sequence[Iterable[Any]], k: int = 60, key: str = "chunk_id") -> list[Any]:
    combined: dict[Hashable, Any] = {}
    scores = rrf_score(result_lists, k=k, key=key)
    for results in result_lists:
        for result in results:
            identity = result.get(key) if isinstance(result, dict) else getattr(result, key)
            combined.setdefault(identity, result)
    return sorted(combined.values(), key=lambda result: (-scores[result.get(key) if isinstance(result, dict) else getattr(result, key)], str(result.get(key) if isinstance(result, dict) else getattr(result, key))))