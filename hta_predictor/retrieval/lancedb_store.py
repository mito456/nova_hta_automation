"""Store protocol and deterministic fixture-backed implementation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import math
import re
from typing import Any, Protocol

from .models import EvidencePassage


class RetrievalStore(Protocol):
    def find_cases(self, filters: Mapping[str, Any], limit: int = 50) -> list[dict[str, Any]]: ...
    def search_evidence(self, query: str, filters: Mapping[str, Any], top_k: int = 10, mode: str = "hybrid") -> list[EvidencePassage]: ...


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
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        matches = []
        for passage in self.passages:
            if not self._matches(passage.__dict__, filters):
                continue
            score = len(terms & set(re.findall(r"[a-z0-9]+", passage.text.lower())))
            if score or not terms:
                matches.append(EvidencePassage(**{**passage.__dict__, "score": float(score), "retrieval": {"mode": mode, "keyword_score": score}}))
        return sorted(matches, key=lambda item: (-item.score, item.chunk_id))[:top_k]


def hashing_embedding(text: str, dimensions: int = 128) -> list[float]:
    """Create a stable, local embedding without a model download or network."""
    vector = [0.0] * dimensions
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += -1.0 if digest[4] & 1 else 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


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

    def find_cases(self, filters: Mapping[str, Any], limit: int = 50) -> list[dict[str, Any]]:
        rows = self._rows("appraisal_cases")
        return [row for row in rows if self._matches(row, filters)][:limit] or super().find_cases(filters, limit)

    def search_evidence(self, query: str, filters: Mapping[str, Any], top_k: int = 10, mode: str = "hybrid") -> list[EvidencePassage]:
        rows = self._rows("evidence_chunks")
        if not rows:
            return super().search_evidence(query, filters, top_k, mode)
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        query_vector = hashing_embedding(query)
        for row in rows:
            if isinstance(row.get("retrieval"), str):
                import json
                try:
                    row["retrieval"] = json.loads(row["retrieval"])
                except (json.JSONDecodeError, TypeError):
                    row["retrieval"] = {}

            if not self._matches(row, filters):
                continue
            text = row.get("text", "")
            keyword = len(terms & set(re.findall(r"[a-z0-9]+", text.lower())))
            embedding = row.get("vector") or hashing_embedding(text)
            vector = sum(a * b for a, b in zip(query_vector, embedding))
            if mode in {"keyword", "fts"}:
                combined = float(keyword)
                methods = ["fts"]
            elif mode == "vector":
                combined = float(vector)
                methods = ["vector"]
            else:
                combined = float(vector + keyword * 0.05)
                methods = ["vector", "fts"]
            if combined or not terms:
                scored.append((-combined, row, vector, keyword, methods))
        result = []
        for score, row, vector, keyword, methods in sorted(scored, key=lambda item: (item[0], item[1].get("chunk_id", "")))[:top_k]:
            result.append(
                EvidencePassage.from_mapping(
                    {
                        **row,
                        "score": -score,
                        "retrieval": {
                            "mode": mode,
                            "methods": methods,
                            "vector_score": vector,
                            "keyword_score": keyword,
                        },
                    }
                )
            )
        return result
