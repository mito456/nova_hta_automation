from hta_predictor.retrieval.lancedb_store import MockRetrievalStore
from hta_predictor.retrieval.materializer import materialize_rows
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.orchestrator import retrieve


def test_materializer_and_mock_orchestrator_are_deterministic():
    record = {"appraisal": {"appraisal_id": "TA1", "technology_name": "Example"}, "core_parameters": {"mechanism": {"value": "GLP-1 receptor agonist", "provenance": {"source_document_id": "doc", "source_document_stage": "submission", "source_document_type": "submission", "page_number": 2, "asserted_by": "company", "is_pre_decision": True, "extraction_confidence": 0.9}}, "target_population": {"value": "Adults with obesity", "provenance": {"source_document_id": "doc", "source_document_stage": "submission", "page_number": 2, "asserted_by": "company", "is_pre_decision": True}}}}
    classifications = [{"document_id": "doc", "appraisal_id": "TA1", "document_type": "company_submission", "document_role": "primary_evidence", "lifecycle_stage": "submission", "therapy_area": "obesity_weight_management"}]
    pages = [{"document_id": "doc", "page_number": 2, "text": "Adults with obesity received a GLP-1 receptor agonist.", "extraction_status": "complete"}]
    cases, passages = materialize_rows([record], classifications, pages)
    assert len(cases) == 1
    assert len(passages) == 3
    assert materialize_rows([record], classifications, pages)[1][0].chunk_id == passages[0].chunk_id
    packet = retrieve(normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}}), MockRetrievalStore([cases[0].__dict__], passages))
    assert packet.retrieved_evidence
    assert packet.model_dump_json()