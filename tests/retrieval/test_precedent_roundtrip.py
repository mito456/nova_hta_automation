"""NOVA hardening FIX 1.3 — historical precedent outcome data must survive the
main pipeline: extraction record -> materialise -> index -> retrieve -> Precedent
-> EvidencePacket, with provenance intact.
"""

from __future__ import annotations

import json

from hta_predictor.processing.materialization import materialize_rows, _historical_outcome
from hta_predictor.retrieval.lancedb_setup import build_lancedb_index
from hta_predictor.retrieval.lancedb_store import LanceRetrievalStore, MockRetrievalStore
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.orchestrator import retrieve


RECORD = {
    "appraisal": {"appraisal_id": "TA900", "technology_name": "Examplemab"},
    "core_parameters": {
        "mechanism": {
            "value": "GLP-1 receptor agonist",
            "provenance": {
                "source_document_id": "doc", "source_document_stage": "submission",
                "source_document_type": "company_submission", "page_number": 5,
                "asserted_by": "company", "is_pre_decision": True, "extraction_confidence": 0.9,
            },
        },
        "target_population": {
            "value": "Adults with obesity and at least one weight-related comorbidity",
            "provenance": {
                "source_document_id": "doc", "source_document_stage": "submission",
                "page_number": 5, "asserted_by": "company", "is_pre_decision": True,
            },
        },
    },
    "ground_truth": {
        "recommendation_class": {
            "value": "recommended_with_restrictions",
            "provenance": {
                "source_document_type": "published_guidance",
                "source_document_stage": "final_publication", "page_number": 4,
                "supporting_quote": "recommended as an option ... only if:",
                "asserted_by": "committee", "is_pre_decision": False,
            },
        },
        "recommendation_rationale": {"value": "cost-effective at the confidential price"},
        "restriction_components": ["stopping_rule_non_response", "maximum_treatment_duration", "bmi_floor"],
        "restriction_count": 3,
    },
}


def test_historical_outcome_extracted_from_ground_truth():
    out = _historical_outcome(RECORD)
    assert out["recommendation_class"] == "recommended_with_restrictions"
    assert out["recommendation_rationale"] == "cost-effective at the confidential price"
    assert "Stopping rule for non-response" in out["restriction_labels"]
    assert "Maximum treatment duration" in out["restriction_labels"]
    assert out["restriction_components"] == ("stopping_rule_non_response", "maximum_treatment_duration", "bmi_floor")


def test_materialize_carries_outcome_onto_appraisalcase():
    cases, _passages = materialize_rows([RECORD])
    assert len(cases) == 1
    case = cases[0]
    assert case.recommendation_class == "recommended_with_restrictions"
    assert case.recommendation_rationale == "cost-effective at the confidential price"
    assert "Stopping rule for non-response" in case.restriction_labels
    assert case.restriction_components == ("stopping_rule_non_response", "maximum_treatment_duration", "bmi_floor")


def test_roundtrip_through_lancedb_index(tmp_path):
    cases, passages = materialize_rows([RECORD])
    build_lancedb_index(tmp_path / "idx", cases, passages, dimensions=64)
    store = LanceRetrievalStore(str(tmp_path / "idx"))

    rows = store.find_cases({"therapy_area": "obesity_weight_management"}, 10)
    assert rows and rows[0]["recommendation_class"] == "recommended_with_restrictions"
    # JSON-encoded list column comes back as a real list, not a string
    assert isinstance(rows[0]["restriction_labels"], list)
    assert "Stopping rule for non-response" in rows[0]["restriction_labels"]

    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, store)
    prec = next(p for p in packet.precedents if p.case_id == "TA900")
    assert prec.recommendation_class == "recommended_with_restrictions"
    assert prec.recommendation_rationale == "cost-effective at the confidential price"
    assert "Maximum treatment duration" in prec.historical_restrictions
    # provenance on retrieved evidence is untouched
    for item in packet.retrieved_evidence:
        assert item.source.document_id
        assert item.chunk_id


def test_roundtrip_through_mock_store():
    cases, passages = materialize_rows([RECORD])
    store = MockRetrievalStore([cases[0].__dict__], passages)
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, store)
    prec = next(p for p in packet.precedents if p.case_id == "TA900")
    assert prec.recommendation_class == "recommended_with_restrictions"
    assert "Stopping rule for non-response" in prec.historical_restrictions


def test_precedent_comparison_exposes_historical_recommendation():
    from hta_predictor.reasoning import EvidencePacket as WS3Packet
    from hta_predictor.reasoning.precedent import build_precedent_comparison

    cases, passages = materialize_rows([RECORD])
    store = MockRetrievalStore([cases[0].__dict__], passages)
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, store)

    ws3 = WS3Packet.model_validate(packet.model_dump(mode="json"))
    pc = build_precedent_comparison(ws3)
    assert pc.historical_recommendation_class == "recommended_with_restrictions"
    assert pc.historical_recommendation_rationale == "cost-effective at the confidential price"
    assert pc.historical_restrictions  # non-empty


def test_canonical_records_still_populate_outcome():
    """The 5 shipped extraction records all carry a recommendation_class."""
    import glob
    from hta_predictor.config import PROJECT_ROOT

    paths = sorted(glob.glob(str(PROJECT_ROOT / "data" / "records" / "*_extraction.json")))
    assert paths
    for path in paths:
        record = json.load(open(path, encoding="utf-8"))
        out = _historical_outcome(record)
        assert out["recommendation_class"], f"{path} lost its recommendation_class"
