"""Store protocol and deterministic fixture-backed implementation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
import math
import re
from typing import Any, Protocol

from .keyword import BM25Index
from .models import EvidencePassage


class RetrievalStore(Protocol):
    def find_cases(self, filters: Mapping[str, Any], limit: int = 50) -> list[dict[str, Any]]: ...
    def search_evidence(self, query: str, filters: Mapping[str, Any], top_k: int = 10, mode: str = "hybrid") -> list[EvidencePassage]: ...


def hashing_embedding(text: str, dimensions: int = 128) -> list[float]:
    """Create a stable, local vector without a model download or network.

    NOTE: this is a SHA-256 token-hash vector, not a semantic embedding. It is
    deterministic and offline-safe; callers must report it as
    ``embedding_provider = "hashing-v1"`` and ``semantic_retrieval_used = False``
    (NOVA hardening FIX 3.1 / 3.4).
    """
    vector = [0.0] * dimensions
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += -1.0 if digest[4] & 1 else 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def rank_passages(
    rows: list[dict[str, Any]],
    query: str,
    *,
    mode: str = "hybrid",
    top_k: int = 10,
    embed_provider=None,
    rrf_k: int = 60,
) -> list[tuple[dict[str, Any], float, dict[str, Any]]]:
    """Rank candidate passage rows for a query.

    * keyword component: genuine Okapi BM25 (``bm25-okapi``), never token overlap.
    * vector component: cosine/dot in the active embedding provider's space; the
      provider says whether that space is semantic.
    * hybrid: Reciprocal Rank Fusion of the two rankings.

    Returns ``[(row, fused_score, meta)]`` where ``meta`` honestly records what
    ran (methods, per-signal scores, embedding provider + whether it is
    semantic).
    """
    if not rows:
        return []

    from .embeddings import get_embedding_provider

    provider = embed_provider or get_embedding_provider()
    want_keyword = mode in {"keyword", "fts", "bm25", "hybrid"}
    want_vector = mode in {"vector", "semantic", "embedding", "hybrid"}

    bm25 = BM25Index.build([(str(i), r.get("text", "")) for i, r in enumerate(rows)]) if want_keyword else None
    bm25_scores = [bm25.score(query, i) if bm25 else 0.0 for i in range(len(rows))]

    vector_scores = [0.0] * len(rows)
    embeddings_semantic = False
    if want_vector:
        try:
            qv = provider.embed([query])[0]
        except Exception:  # pragma: no cover - never break retrieval on embed failure
            qv = hashing_embedding(query)
            provider = None
        for i, row in enumerate(rows):
            if provider is not None and provider.is_semantic:
                rv = row.get("vector_semantic")
                if rv is None:
                    continue  # index has no semantic vectors for this row
                embeddings_semantic = True
            else:
                rv = row.get("vector") or hashing_embedding(row.get("text", ""))
            vector_scores[i] = _dot(qv, rv)

    keyword_used = want_keyword and any(s > 0 for s in bm25_scores)
    vector_used = want_vector and any(s != 0 for s in vector_scores)

    def _ranking(scores: list[float]) -> dict[int, int]:
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return {idx: rank for rank, idx in enumerate(order, 1) if scores[idx] != 0}

    kw_rank = _ranking(bm25_scores) if want_keyword else {}
    vec_rank = _ranking(vector_scores) if want_vector else {}

    fused: list[tuple[float, int]] = []
    for i in range(len(rows)):
        score = 0.0
        if i in kw_rank:
            score += 1.0 / (rrf_k + kw_rank[i])
        if i in vec_rank:
            score += 1.0 / (rrf_k + vec_rank[i])
        if score > 0:
            fused.append((score, i))
    fused.sort(key=lambda item: (-item[0], str(rows[item[1]].get("chunk_id", item[1]))))

    methods: list[str] = []
    if want_vector and vector_used:
        methods.append("semantic" if embeddings_semantic else "vector-hash")
    if want_keyword and keyword_used:
        methods.append("bm25")

    provider_name = getattr(provider, "name", "hashing-v1") if provider is not None else "hashing-v1"
    out: list[tuple[dict[str, Any], float, dict[str, Any]]] = []
    for fused_score, i in fused[:top_k]:
        out.append((
            rows[i],
            fused_score,
            {
                "mode": mode,
                "methods": list(methods),
                "bm25_score": bm25_scores[i],
                "vector_score": vector_scores[i],
                "keyword_algorithm": "bm25-okapi" if want_keyword else "none",
                "embedding_provider": provider_name,
                "embedding_is_semantic": bool(embeddings_semantic),
                "fusion_method": "rrf" if (want_keyword and want_vector) else "single",
            },
        ))
    return out


class MockRetrievalStore:
    def __init__(self, cases: Iterable[Mapping[str, Any]] = (), passages: Iterable[Mapping[str, Any] | EvidencePassage] = ()):
        self.cases = [dict(case) for case in cases]
        self.passages = [passage if isinstance(passage, EvidencePassage) else EvidencePassage.from_mapping(dict(passage)) for passage in passages]

    @staticmethod
    def _matches(row: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
        for field, expected in filters.items():
            actual = row.get({"case_ids": "case_id", "source_roles": "source_role"}.get(field, field))
            if actual is None:
                continue
            if field == "case_ids" and actual not in expected:
                return False
            if field == "source_roles" and actual not in expected:
                return False
            if field not in {"case_ids", "source_roles"} and actual != expected:
                return False
        return True

    def find_cases(self, filters: Mapping[str, Any], limit: int = 50) -> list[dict[str, Any]]:
        return [case for case in self.cases if self._matches(case, filters)][:limit]

    def search_evidence(self, query: str, filters: Mapping[str, Any], top_k: int = 10, mode: str = "hybrid") -> list[EvidencePassage]:
        rows = [dict(p.__dict__) for p in self.passages if self._matches(p.__dict__, filters)]
        ranked = rank_passages(rows, query, mode=mode, top_k=top_k)
        return [
            EvidencePassage.from_mapping({**row, "score": score, "retrieval": meta})
            for row, score, meta in ranked
        ]


class LanceRetrievalStore(MockRetrievalStore):
    """LanceDB-backed store with the same protocol and deterministic fallback."""
    def __init__(self, uri: str, cases: Iterable[Mapping[str, Any]] = (), passages: Iterable[Mapping[str, Any] | EvidencePassage] = ()):
        super().__init__(cases, passages)
        self.uri = uri
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError("LanceRetrievalStore requires the optional 'lancedb' dependency") from exc
        self._db = lancedb.connect(uri)
        self._tables = {name: self._db.open_table(name) for name in ("appraisal_cases", "evidence_chunks") if name in self._db.table_names()}

    def _rows(self, table: str) -> list[dict[str, Any]]:
        if table not in self._tables:
            return []
        return self._tables[table].to_arrow().to_pylist()

    def table_rows(self, table: str) -> list[dict[str, Any]]:
        """Return a table as plain Python rows through the single LanceDB adapter."""
        return self._rows(table)

    @staticmethod
    def _decode_case_row(row: dict[str, Any]) -> dict[str, Any]:
        """Undo the JSON-string encoding applied to variable-length list
        columns at index-build time (NOVA hardening FIX 1.3)."""
        for field in ("restriction_labels", "restriction_components"):
            value = row.get(field)
            if isinstance(value, str):
                try:
                    row[field] = json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    row[field] = []
        return row

    def find_cases(self, filters: Mapping[str, Any], limit: int = 50) -> list[dict[str, Any]]:
        rows = [self._decode_case_row(dict(row)) for row in self._rows("appraisal_cases")]
        return [row for row in rows if self._matches(row, filters)][:limit] or super().find_cases(filters, limit)

    def search_evidence(self, query: str, filters: Mapping[str, Any], top_k: int = 10, mode: str = "hybrid") -> list[EvidencePassage]:
        rows = self._rows("evidence_chunks")
        if not rows:
            return super().search_evidence(query, filters, top_k, mode)
        candidates: list[dict[str, Any]] = []
        for row in rows:
            if isinstance(row.get("retrieval"), str):
                try:
                    row["retrieval"] = json.loads(row["retrieval"])
                except (json.JSONDecodeError, TypeError):
                    row["retrieval"] = {}
            if self._matches(row, filters):
                candidates.append(row)

        ranked = rank_passages(candidates, query, mode=mode, top_k=top_k)
        return [
            EvidencePassage.from_mapping({**row, "score": score, "retrieval": meta})
            for row, score, meta in ranked
        ]
