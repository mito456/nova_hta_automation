from hta_predictor.retrieval.lancedb_store import MockRetrievalStore, LanceRetrievalStore
from hta_predictor.retrieval.models import AppraisalCase, EvidencePassage
from hta_predictor.retrieval.lancedb_setup import build_lancedb_index
from hta_predictor.retrieval.contracts import EvidencePacket
import tempfile
import shutil
from pathlib import Path


def test_mock_store_applies_case_and_predecision_filters():
    store = MockRetrievalStore(
        cases=[{"case_id": "A", "therapy_area": "Obesity"}, {"case_id": "B", "therapy_area": "Diabetes"}],
        passages=[
            {"chunk_id": "a1", "case_id": "A", "text": "ICER uncertainty", "therapy_area": "Obesity", "is_pre_decision": True},
            {"chunk_id": "a2", "case_id": "A", "text": "ICER uncertainty", "therapy_area": "Obesity", "is_pre_decision": False},
        ],
    )
    assert [case["case_id"] for case in store.find_cases({"therapy_area": "Obesity"})] == ["A"]
    results = store.search_evidence("ICER", {"case_ids": ["A"], "is_pre_decision": True})
    assert [result.chunk_id for result in results] == ["a1"]


def test_lancedb_arrow_stringarray_regression():
    """Regression test for Arrow StringArray failure (WORKSTREAM 2 LANCEDB FIX).
    
    This test reproduces the exact conditions that caused:
    "StringArray data should contain 2 buffers only (offsets and values)"
    
    The root cause was complex nested structures in AppraisalCase:
    - raw_record: deeply nested dict
    - restriction_labels: tuple with null elements
    - source_references: tuple of complex dicts
    
    All have been fixed by:
    - Removing unused complex fields from LanceDB storage
    - Serializing dict fields to JSON strings
    - Converting tuples to lists consistently
    """
    # Create temporary directory for test database
    temp_dir = Path(tempfile.mkdtemp())
    try:
        index_path = temp_dir / "test_index"
        
        # Create test data with fields that previously caused Arrow errors
        cases = [
            AppraisalCase(
                case_id="TEST-001",
                asset_name="Test Drug",
                therapy_area="obesity_weight_management",
                mechanism="GLP-1 receptor agonist",
                population_text="Adults with BMI ≥ 30",
                bmi_threshold=30.0,
                # These were problematic in old version:
                comorbidities=("type_2_diabetes", "hypertension"),  # tuple -> list conversion
                comparator=("diet",),  # tuple -> list conversion
                restriction_labels=(),  # empty tuple (previously caused null list items)
                source_references=(),  # empty tuple (previously complex nested dicts)
                source_quality=0.8,
                raw_record={},  # empty dict (previously caused nested structure issues)
            ),
            AppraisalCase(
                case_id="TEST-002",
                asset_name="Test Drug 2",
                therapy_area="obesity_weight_management",
                mechanism="GLP-1 receptor agonist",
                population_text="Adults with BMI ≥ 35",
                bmi_threshold=35.0,
                comorbidities=(),  # nullable tuple
                comparator=(),  # nullable tuple
                restriction_labels=(),
                source_references=(),
                source_quality=0.5,
                raw_record={},
            ),
        ]
        
        passages = [
            EvidencePassage(
                chunk_id="CHUNK-001",
                case_id="TEST-001",
                asset_name="Test Drug",
                therapy_area="obesity_weight_management",
                document_id="DOC-001",
                document_type="final_guidance",
                source_role="primary_decision",
                text="This is evidence text for testing.",
                driver_tags=("mechanism",),  # tuple -> list conversion
                retrieval={"field": "mechanism", "status": "available"},  # dict -> JSON string
                is_pre_decision=False,
            ),
            EvidencePassage(
                chunk_id="CHUNK-002",
                case_id="TEST-002",
                asset_name="Test Drug 2",
                therapy_area="obesity_weight_management",
                document_id="DOC-002",
                document_type="company_submission",
                source_role="marketing_authorisation",
                text="Another evidence passage.",
                driver_tags=(),  # nullable tuple
                retrieval={},  # empty dict
                is_pre_decision=True,
            ),
        ]
        
        # Build index with sanitization
        metadata = build_lancedb_index(index_path, cases, passages)
        assert metadata["schema_version"] == "1.0"
        assert metadata["embedding_model"] == "hashing-v1"
        
        # Test 1: LanceRetrievalStore can open tables without Arrow error
        store = LanceRetrievalStore(str(index_path))
        assert "appraisal_cases" in store._tables
        assert "evidence_chunks" in store._tables
        
        # Test 2: find_cases() works (this is where to_arrow() is called)
        cases_found = store.find_cases({"therapy_area": "obesity_weight_management"})
        assert len(cases_found) == 2
        assert cases_found[0]["case_id"] in ("TEST-001", "TEST-002")
        
        # Test 3: search_evidence() works
        evidence = store.search_evidence("evidence text", {"case_ids": ["TEST-001"]}, top_k=10)
        assert len(evidence) > 0
        assert all(isinstance(e, EvidencePassage) for e in evidence)
        
        # Test 4: retrieval dict is properly deserialized from JSON
        if evidence:
            assert isinstance(evidence[0].retrieval, dict)
        
        # Test 5: tuple fields are properly converted to lists in storage
        # (We verify this indirectly via successful retrieval)
        case_data = cases_found[0]
        assert isinstance(case_data.get("comorbidities"), (list, type(None)))
        assert isinstance(case_data.get("comparator"), (list, type(None)))
        assert isinstance(case_data.get("driver_tags"), (list, type(None)))
        
        # Test 6: Problematic fields are NOT in storage
        assert "raw_record" not in case_data
        assert "source_references" not in case_data
        
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir, ignore_errors=True)