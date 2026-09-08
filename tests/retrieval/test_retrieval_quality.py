"""NOVA hardening FIX 3.1-3.5 — real keyword ranking (BM25), an embedding-
provider abstraction, honest run metadata, dedup / diversity / provenance.
"""

from __future__ import annotations

import os

import pytest

from hta_predictor.retrieval.embeddings import (
    HashingEmbeddingProvider,
    get_embedding_provider,
)
from hta_predictor.retrieval.keyword import BM25Index
from hta_predictor.retrieval.lancedb_store import MockRetrievalStore, rank_passages
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.orchestrator import retrieve


# --------------------------------------------------------------------------
# BM25 keyword ranking
# --------------------------------------------------------------------------

def test_bm25_ranks_exact_terminology_above_unrelated_text():
    docs = [
        ("d1", "The incremental cost-effectiveness ratio ICER was above the threshold"),
        ("d2", "Patients received dietary advice and exercise counselling"),
        ("d3", "ICER ICER ICER cost effectiveness ratio uncertainty"),
    ]
    idx = BM25Index.build(docs)
    results = idx.search("ICER cost-effectiveness ratio", top_k=3)
    ranked_ids = [doc_id for doc_id, _score, _rank in results]
    assert ranked_ids[0] in {"d3", "d1"}
    assert "d2" not in ranked_ids  # no query term -> score 0 -> excluded
    assert idx.algorithm == "bm25-okapi"


def test_bm25_idf_downweights_common_terms():
    docs = [("d%d" % i, "common common common rare" if i == 0 else "common common common") for i in range(6)]
    idx = BM25Index.build(docs)
    # only d0 contains "rare"; a query for it must return d0 first
    results = idx.search("rare", top_k=6)
    assert results and results[0][0] == "d0"


def test_rank_passages_reports_honest_methods_and_provider():
    rows = [
        {"chunk_id": "c1", "text": "semaglutide weight loss efficacy in adults with obesity"},
        {"chunk_id": "c2", "text": "budget impact and service delivery considerations"},
    ]
    ranked = rank_passages(rows, "weight loss efficacy obesity", mode="hybrid", top_k=2)
    assert ranked
    _row, _score, meta = ranked[0]
    assert "bm25" in meta["methods"]
    assert meta["keyword_algorithm"] == "bm25-okapi"
    assert meta["embedding_is_semantic"] is False
    assert meta["embedding_provider"].startswith("hashing-v1")
    assert "fts" not in meta["methods"]  # the fictional label is gone


# --------------------------------------------------------------------------
# Embedding provider abstraction
# --------------------------------------------------------------------------

def test_default_provider_is_labelled_non_semantic():
    p = get_embedding_provider(prefer_semantic=False)
    assert p.is_semantic is False
    assert "hashing" in p.name
    vecs = p.embed(["hello world", "hello world"])
    assert vecs[0] == vecs[1]  # deterministic


@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY") or os.environ.get("NOVA_EMBEDDINGS", "").lower() not in {"gemini", "semantic", "real"},
    reason="semantic embeddings require GEMINI_API_KEY and NOVA_EMBEDDINGS=gemini",
)
def test_semantic_provider_finds_lexically_different_but_related_text():
    from hta_predictor.retrieval.embeddings import GeminiEmbeddingProvider

    provider = GeminiEmbeddingProvider()
    rows = [
        {"chunk_id": "a", "text": "long-term maintenance of weight reduction after therapy", "vector_semantic": None},
        {"chunk_id": "b", "text": "quarterly budget report and staffing rota", "vector_semantic": None},
    ]
    for r in rows:
        r["vector_semantic"] = provider.embed([r["text"]])[0]
    ranked = rank_passages(rows, "durability of slimming effect once treatment stops",
                           mode="vector", top_k=2, embed_provider=provider)
    assert ranked[0][0]["chunk_id"] == "a"
    assert ranked[0][2]["embedding_is_semantic"] is True


# --------------------------------------------------------------------------
# dedup / diversity / provenance through the orchestrator
# --------------------------------------------------------------------------

def _dup_store() -> MockRetrievalStore:
    case = {"case_id": "TA1", "asset_name": "P", "therapy_area": "obesity_weight_management",
            "recommendation_class": "recommended_with_restrictions", "restriction_labels": [], "source_quality": 0.9,
            "population_text": "Adults with obesity"}
    text = "weight loss efficacy in adults with obesity treated with a GLP-1 receptor agonist"
    passages = []
    # 6 identical-text chunks from ONE case/section + 2 from another section
    for i in range(6):
        passages.append({"chunk_id": f"dup{i}", "case_id": "TA1", "document_id": "doc1", "section": "submission",
                         "page_start": 3, "page_end": 3, "text": text, "is_pre_decision": True})
    for i in range(2):
        passages.append({"chunk_id": f"alt{i}", "case_id": "TA1", "document_id": "doc1", "section": "eag_assessment",
                         "page_start": 9, "page_end": 9, "text": text + f" scenario {i} comparator ICER", "is_pre_decision": True})
    return MockRetrievalStore([case], passages)


def test_duplicate_and_diversity_limits_applied():
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _dup_store())

    texts = [e.text for e in packet.retrieved_evidence]
    # identical-text chunks are not all repeated
    assert len(texts) == len(set(texts)) or len(packet.retrieved_evidence) <= 4
    # not dominated by a single (case, section)
    from collections import Counter
    per_section = Counter((e.case_id, e.source.section) for e in packet.retrieved_evidence)
    assert max(per_section.values()) <= 2
    assert packet.retrieval_quality.deduplication_applied is True
    assert packet.retrieval_quality.case_diversity_applied is True


def test_every_returned_item_keeps_provenance():
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _dup_store())
    assert packet.retrieved_evidence
    for e in packet.retrieved_evidence:
        assert e.chunk_id and e.case_id
        assert e.source.document_id
        assert e.source.chunk_id == e.chunk_id


def test_retrieval_quality_status_is_runtime_derived_not_fixed_string():
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _dup_store())
    status = packet.retrieval_quality.hybrid_search_status
    assert status != "complete"  # the old hard-coded value
    assert status in {
        "hybrid_semantic_bm25", "semantic_only", "hybrid_bm25_hashvector_no_semantic",
        "bm25_only", "hashvector_only", "no_results",
    }
    d = packet.retrieval_diagnostics
    assert d.keyword_algorithm == "bm25-okapi"
    assert d.embedding_provider.startswith("hashing-v1")
    assert d.semantic_retrieval_used is False
