"""Single source of truth for what counts as a *system/pipeline diagnostic*
versus a genuine *HTA evidence gap*.

Rationale (NOVA hardening, FIX 1.1): internal retrieval observability —
excluded-passage counts, retrieval statistics, query counts, index/embedding
status, fallback events, filtering/deduplication events — must never travel in
``EvidencePacket.retrieval_warnings`` and must never become a driver, an
evidence gap, a restriction or a recommended action. Those belong in
``RetrievalDiagnostics`` (observability only).

``retrieval_warnings`` is reserved for statements about the *input asset's*
evidence base that a committee would legitimately treat as a gap, e.g.
"Stopping rule is not reported for the input asset".

Both the retrieval orchestrator (which routes) and the reasoning layer (which
defensively re-checks, in case a malformed packet slips a diagnostic through)
import from here so the two never drift apart.
"""

from __future__ import annotations

import re

#: Warning codes that are pipeline diagnostics, not HTA evidence gaps. Kept
#: explicit so routing is auditable rather than pattern-guessed.
DIAGNOSTIC_CODES: frozenset[str] = frozenset(
    {
        "POST_DECISION_CONTENT_EXCLUDED",
        "NO_RELEVANT_PASSAGES",
        "NO_PRE_DECISION_PASSAGES",
        "RETRIEVAL_FALLBACK",
        "EMBEDDING_FALLBACK",
        "INDEX_EMPTY",
        "DEDUPLICATION_APPLIED",
        "DIVERSITY_RERANK_APPLIED",
        "HYBRID_SEARCH_DEGRADED",
    }
)

#: Backstop for diagnostics that arrive without a recognised code — phrasing
#: seen on internal retrieval messages. Conservative: only matches wording that
#: is unambiguously about the retrieval mechanism, never about the asset.
_DIAGNOSTIC_MESSAGE_RE = re.compile(
    r"""
    excluded\s+\d+\s+.*passages          # "Excluded 80 post-decision passages"
    | post[-\s]?decision\s+passages?
    | (?:no|zero)\s+(?:relevant\s+)?(?:pre[-\s]?decision\s+)?
        (?:evidence\s+)?passages?\s+(?:were\s+)?(?:retrieved|found|returned)
    | retrieval\s+(?:fell\s+back|fallback)
    | embedding\s+(?:model\s+)?fallback
    | (?:de[-\s]?dup(?:lication)?|diversity\s+re[-\s]?rank)\s+applied
    | index\s+(?:is\s+)?empty
    """,
    re.IGNORECASE | re.VERBOSE,
)


def is_diagnostic_warning(code: str | None, message: str | None = None) -> bool:
    """True when a (code, message) pair is a pipeline diagnostic rather than a
    genuine HTA evidence gap about the input asset."""
    if code and code.strip().upper() in DIAGNOSTIC_CODES:
        return True
    if message and _DIAGNOSTIC_MESSAGE_RE.search(message):
        return True
    return False
