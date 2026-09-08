"""Genuine keyword ranking — Okapi BM25 (NOVA hardening FIX 3.2).

Small, dependency-free, deterministic implementation. Replaces the previous
token-set-intersection count, which was *not* BM25 and was mislabelled "fts".

BM25 term weight for a document D and query term q:

    idf(q) * f(q,D) * (k1 + 1) / ( f(q,D) + k1 * (1 - b + b * |D| / avgdl) )

with the Robertson/Sparck-Jones idf:

    idf(q) = ln( (N - n(q) + 0.5) / (n(q) + 0.5) + 1 )
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"[a-z0-9]+")

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


@dataclass
class BM25Index:
    """An in-memory BM25 index over a fixed corpus. Deterministic and cheap to
    rebuild for the corpus sizes NOVA works with."""

    doc_ids: list[str]
    _docs_tokens: list[list[str]] = field(default_factory=list)
    _doc_len: list[int] = field(default_factory=list)
    _term_freq: list[dict[str, int]] = field(default_factory=list)
    _doc_freq: dict[str, int] = field(default_factory=dict)
    _avgdl: float = 0.0
    algorithm: str = "bm25-okapi"

    @classmethod
    def build(cls, documents: list[tuple[str, str]]) -> "BM25Index":
        """documents: list of (doc_id, text)."""
        doc_ids = [doc_id for doc_id, _ in documents]
        idx = cls(doc_ids=doc_ids)
        for _doc_id, text in documents:
            tokens = tokenize(text)
            idx._docs_tokens.append(tokens)
            idx._doc_len.append(len(tokens))
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            idx._term_freq.append(tf)
            for tok in tf:
                idx._doc_freq[tok] = idx._doc_freq.get(tok, 0) + 1
        idx._avgdl = (sum(idx._doc_len) / len(idx._doc_len)) if idx._doc_len else 0.0
        return idx

    def _idf(self, term: str) -> float:
        n_q = self._doc_freq.get(term, 0)
        n = len(self.doc_ids)
        return math.log((n - n_q + 0.5) / (n_q + 0.5) + 1.0)

    def score(self, query: str, doc_index: int) -> float:
        if not self._doc_len:
            return 0.0
        tf = self._term_freq[doc_index]
        dl = self._doc_len[doc_index]
        total = 0.0
        for term in set(tokenize(query)):
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + K1 * (1.0 - B + B * dl / (self._avgdl or 1.0))
            total += self._idf(term) * (f * (K1 + 1.0)) / denom
        return total

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float, int]]:
        """Return [(doc_id, score, rank)] for the best ``top_k`` docs, score>0."""
        scored = []
        for i, doc_id in enumerate(self.doc_ids):
            s = self.score(query, i)
            if s > 0:
                scored.append((s, doc_id, i))
        scored.sort(key=lambda item: (-item[0], str(item[1])))
        return [(doc_id, score, rank) for rank, (score, doc_id, _i) in enumerate(scored[:top_k], 1)]
