"""Validated immutable packet construction."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hta_predictor.config import EMBEDDING_MODEL, KNOWLEDGE_BASE_VERSION

from .contracts import EvidencePacket, KnowledgeBase, Precedent, RetrievalQuality, RetrievalWarning, RetrievedEvidence, SourceReference
from .diversity import diversify
from .fusion import fuse_results
from .models import AppraisalCase, EvidencePassage


def _source(passage: EvidencePassage) -> SourceReference:
    return SourceReference(source_file=passage.source_file, document_id=passage.document_id, document_type=passage.document_type, source_role=passage.source_role, section=passage.section, page_start=passage.page_start, page_end=passage.page_end, case_id=passage.case_id, chunk_id=passage.chunk_id)


def build_packet(request_id: str, asset: Any, queries: Iterable[Any], precedents: Iterable[Precedent], evidence_lists: Iterable[Iterable[EvidencePassage]], *, warnings: Iterable[RetrievalWarning] = (), knowledge_base: KnowledgeBase | None = None, excluded_post_decision: int = 0) -> EvidencePacket:
    precedents = tuple(precedents)
    fused = fuse_results(evidence_lists, key="chunk_id") if evidence_lists else []
    selected = diversify(fused)
    evidence = tuple(RetrievedEvidence(rank=index, chunk_id=item.chunk_id, case_id=item.case_id, text=item.text, source=_source(item), retrieval=item.retrieval, driver_tags=item.driver_tags) for index, item in enumerate(selected, 1))
    kb = knowledge_base or KnowledgeBase(version=KNOWLEDGE_BASE_VERSION, embedding_model=EMBEDDING_MODEL)
    return EvidencePacket(request_id=request_id, knowledge_base=kb, asset=asset, retrieval_queries=tuple(queries), precedents=precedents, retrieved_evidence=evidence, retrieval_warnings=tuple(warnings), retrieval_quality=RetrievalQuality(cases_returned=len(precedents), passages_returned=len(evidence), case_diversity_applied=True, deduplication_applied=True, provenance_complete=all(item.source.document_id and item.source.page_start > 0 for item in evidence), hybrid_search_status="complete", excluded_post_decision=excluded_post_decision))
