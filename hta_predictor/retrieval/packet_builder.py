"""Validated immutable packet construction."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hta_predictor.config import EMBEDDING_MODEL, KNOWLEDGE_BASE_VERSION

from .contracts import (
    EvidencePacket,
    KnowledgeBase,
    Precedent,
    RetrievalDiagnostics,
    RetrievalQuality,
    RetrievalWarning,
    RetrievedEvidence,
    SourceReference,
)
from .diversity import diversify
from .fusion import fuse_results
from .models import AppraisalCase, EvidencePassage


def _source(passage: EvidencePassage) -> SourceReference:
    return SourceReference(source_file=passage.source_file, document_id=passage.document_id, document_type=passage.document_type, source_role=passage.source_role, section=passage.section, page_start=passage.page_start, page_end=passage.page_end, case_id=passage.case_id, chunk_id=passage.chunk_id)


def _build_diagnostics(
    supplied: dict[str, Any] | None,
    *,
    fused_count: int,
    final_count: int,
) -> RetrievalDiagnostics:
    """Every value here is runtime-derived from what actually ran — no
    hard-coded "complete"/"applied" claims (NOVA hardening FIX 3.4)."""
    data = dict(supplied or {})
    data.setdefault("final_passages_returned", final_count)
    data.setdefault("passages_dropped_by_dedup_diversity", max(0, fused_count - final_count))
    data.setdefault("diversity_reranking_applied", fused_count > 0)
    data.setdefault("fusion_method", "rrf" if fused_count else "none")
    data.setdefault("embedding_provider", EMBEDDING_MODEL)
    # Only keep keys the model actually declares; ignore anything unexpected.
    allowed = set(RetrievalDiagnostics.model_fields)
    return RetrievalDiagnostics(**{k: v for k, v in data.items() if k in allowed})


def _hybrid_status(diag: RetrievalDiagnostics) -> str:
    """Honest label for what the retrieval actually was (FIX 3.4)."""
    if not diag.final_passages_returned:
        return "no_results"
    fused = diag.fusion_method == "rrf"
    if diag.semantic_retrieval_used:
        return "hybrid_semantic_bm25" if fused else "semantic_only"
    if diag.keyword_retrieval_used and fused:
        # BM25 + non-semantic hash-vector, fused via RRF
        return "hybrid_bm25_hashvector_no_semantic"
    if diag.keyword_retrieval_used:
        return "bm25_only"
    return "hashvector_only"


def build_packet(
    request_id: str,
    asset: Any,
    queries: Iterable[Any],
    precedents: Iterable[Precedent],
    evidence_lists: Iterable[Iterable[EvidencePassage]],
    *,
    warnings: Iterable[RetrievalWarning] = (),
    knowledge_base: KnowledgeBase | None = None,
    excluded_post_decision: int = 0,
    diagnostics: dict[str, Any] | None = None,
) -> EvidencePacket:
    precedents = tuple(precedents)
    evidence_lists = [list(sub) for sub in evidence_lists] if evidence_lists else []
    fused = fuse_results(evidence_lists, key="chunk_id") if evidence_lists else []
    selected = diversify(fused)
    evidence = tuple(RetrievedEvidence(rank=index, chunk_id=item.chunk_id, case_id=item.case_id, text=item.text, source=_source(item), retrieval=item.retrieval, driver_tags=item.driver_tags) for index, item in enumerate(selected, 1))
    kb = knowledge_base or KnowledgeBase(version=KNOWLEDGE_BASE_VERSION, embedding_model=EMBEDDING_MODEL)

    diag = _build_diagnostics(diagnostics, fused_count=len(fused), final_count=len(evidence))
    # accurate unique count wins over the legacy positional arg
    excluded = diag.unique_passages_excluded_post_decision or excluded_post_decision

    return EvidencePacket(
        request_id=request_id,
        knowledge_base=kb,
        asset=asset,
        retrieval_queries=tuple(queries),
        precedents=precedents,
        retrieved_evidence=evidence,
        retrieval_warnings=tuple(warnings),
        retrieval_quality=RetrievalQuality(
            cases_returned=len(precedents),
            passages_returned=len(evidence),
            # runtime-derived, not hard-coded (FIX 3.4)
            case_diversity_applied=diag.diversity_reranking_applied,
            deduplication_applied=bool(fused),
            provenance_complete=all(item.source.document_id and item.source.page_start > 0 for item in evidence),
            hybrid_search_status=_hybrid_status(diag),
            excluded_post_decision=excluded,
        ),
        retrieval_diagnostics=diag,
    )
