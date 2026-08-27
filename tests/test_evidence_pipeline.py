"""Tests for evidence extraction pipeline orchestrator."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hta_predictor.classification import ClassifiedDocument
from hta_predictor.evidence_extraction import BatchResult, ExtractionResult
from hta_predictor.evidence_pipeline import (
    _filter_eligible_documents,
    _group_pages_by_document,
    _make_skipped_review_item,
    _read_classified_documents,
    _read_pages,
    run_extraction_pipeline,
)
from hta_predictor.models import EvidenceItem, EvidenceStatus, PageRecord


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_classified_docs():
    return [
        ClassifiedDocument(
            document_id="doc1",
            appraisal_id="TA664",
            asset_name="Liraglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="final_guidance",
            document_role="primary_decision",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.9,
        ),
        ClassifiedDocument(
            document_id="doc2",
            appraisal_id="TA664",
            asset_name="Liraglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="committee_papers",
            document_role="primary_evidence",
            version_status="draft",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.85,
        ),
        ClassifiedDocument(
            document_id="doc3",
            appraisal_id="TA494",
            asset_name="Naltrexone-bupropion",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="administrative",
            document_role="administrative",
            version_status="historical",
            confidentiality="public",
            relevance="exclude",
            classification_method="rule",
            classification_confidence=0.8,
        ),
        ClassifiedDocument(
            document_id="doc4",
            appraisal_id=None,
            asset_name=None,
            therapy_area="obesity_weight_management",
            lifecycle_stage="guideline",
            document_type="information_for_public",
            document_role="background",
            version_status="current",
            confidentiality="public",
            relevance="medium",
            classification_method="rule",
            classification_confidence=0.85,
        ),
        ClassifiedDocument(
            document_id="doc5",
            appraisal_id="TA875",
            asset_name="Semaglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="final_guidance",
            document_role="primary_decision",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="llm",
            classification_confidence=0.6,
            classification_status="llm_classified",
            needs_review=True,
        ),
    ]


@pytest.fixture
def sample_pages():
    return [
        PageRecord(
            document_id="doc1",
            page_number=1,
            text="Page 1 text",
            text_length=20,
            extraction_status="complete",
        ),
        PageRecord(
            document_id="doc1",
            page_number=2,
            text="Liraglutide is recommended as an option for treatment of obesity in adults.",
            text_length=74,
            extraction_status="complete",
        ),
        PageRecord(
            document_id="doc2",
            page_number=1,
            text="The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity.",
            text_length=91,
            extraction_status="complete",
        ),
        PageRecord(
            document_id="doc3",
            page_number=1,
            text="Admin page",
            text_length=15,
            extraction_status="complete",
        ),
    ]


# ---------------------------------------------------------------------------
# Tests for _read_classified_documents
# ---------------------------------------------------------------------------

class TestReadClassifiedDocuments:
    def test_reads_valid_jsonl(self, sample_classified_docs, tmp_path):
        file_path = tmp_path / "classified.jsonl"
        with open(file_path, "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")

        result = _read_classified_documents(str(file_path))
        assert len(result) == 5
        assert result[0].document_id == "doc1"
        assert result[0].appraisal_id == "TA664"

    def test_skips_empty_lines(self, sample_classified_docs, tmp_path):
        file_path = tmp_path / "classified.jsonl"
        with open(file_path, "w") as fh:
            fh.write("\n")
            fh.write(json.dumps(sample_classified_docs[0].as_json()) + "\n")
            fh.write("\n\n")
            fh.write(json.dumps(sample_classified_docs[1].as_json()) + "\n")

        result = _read_classified_documents(str(file_path))
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Tests for _read_pages
# ---------------------------------------------------------------------------

class TestReadPages:
    def test_reads_valid_jsonl(self, sample_pages, tmp_path):
        file_path = tmp_path / "pages.jsonl"
        with open(file_path, "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        result = _read_pages(str(file_path))
        assert len(result) == 4
        assert result[0].document_id == "doc1"
        assert result[0].page_number == 1


# ---------------------------------------------------------------------------
# Tests for _group_pages_by_document
# ---------------------------------------------------------------------------

class TestGroupPagesByDocument:
    def test_groups_correctly(self, sample_pages):
        grouped = _group_pages_by_document(sample_pages)
        assert len(grouped) == 3
        assert len(grouped["doc1"]) == 2
        assert len(grouped["doc2"]) == 1
        assert len(grouped["doc3"]) == 1

    def test_sorts_pages_by_number(self, sample_pages):
        # Add pages out of order
        pages = sample_pages + [
            PageRecord(document_id="doc1", page_number=5, text="Page 5", text_length=10, extraction_status="complete"),
            PageRecord(document_id="doc1", page_number=3, text="Page 3", text_length=10, extraction_status="complete"),
        ]
        grouped = _group_pages_by_document(pages)
        page_nums = [p.page_number for p in grouped["doc1"]]
        assert page_nums == [1, 2, 3, 5]


# ---------------------------------------------------------------------------
# Tests for _filter_eligible_documents
# ---------------------------------------------------------------------------

class TestFilterEligibleDocuments:
    def test_filters_correctly(self, sample_classified_docs):
        eligible, skipped = _filter_eligible_documents(sample_classified_docs)

        # doc1: final_guidance, primary_decision, high -> eligible
        # doc2: committee_papers, primary_evidence, high -> eligible
        # doc3: administrative, administrative, exclude -> skipped (relevance)
        # doc4: information_for_public, background, medium -> skipped (role)
        # doc5: llm_classified + needs_review -> skipped

        assert len(eligible) == 2
        assert len(skipped) == 3

        eligible_ids = {d.document_id for d in eligible}
        assert "doc1" in eligible_ids
        assert "doc2" in eligible_ids

        skipped_ids = {d.document_id for d in skipped}
        assert "doc3" in skipped_ids
        assert "doc4" in skipped_ids
        assert "doc5" in skipped_ids


# ---------------------------------------------------------------------------
# Tests for _make_skipped_review_item
# ---------------------------------------------------------------------------

class TestMakeSkippedReviewItem:
    def test_creates_review_item(self, sample_classified_docs):
        doc = sample_classified_docs[2]  # Administrative, excluded
        item = _make_skipped_review_item(doc)

        assert isinstance(item, EvidenceItem)
        assert item.document_id == "doc3"
        assert item.field == "skipped"
        assert item.status == "skipped"
        assert item.verification_status == "skipped"
        assert "administrative" in item.verification_note
        assert "exclude" in item.verification_note


# ---------------------------------------------------------------------------
# Tests for run_extraction_pipeline (integration with mocks)
# ---------------------------------------------------------------------------

def _make_batch_result(doc_ids, results, batch_id=1, model="test-model"):
    """Helper to create a BatchResult."""
    return BatchResult(
        batch_id=batch_id,
        document_ids=doc_ids,
        model=model,
        attempt=1,
        status="success",
        results=results,
    )


class TestRunExtractionPipeline:
    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_full_pipeline(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        # Set up input files
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        # Mock orchestrator
        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]

        doc1_result = ExtractionResult(
            document_id="doc1",
            evidence_items=[
                EvidenceItem(
                    document_id="doc1", field="recommendation", value="Liraglutide recommended",
                    page=2, quote="Liraglutide is recommended as an option",
                    confidence=0.9, status=EvidenceStatus.VERIFIED.value,
                ),
            ],
        )
        doc2_result = ExtractionResult(
            document_id="doc2",
            evidence_items=[
                EvidenceItem(
                    document_id="doc2", field="recommendation", value="Liraglutide recommended",
                    page=1, quote="The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity.",
                    confidence=0.9, status=EvidenceStatus.VERIFIED.value,
                ),
            ],
        )
        mock_orch.extract_batch.return_value = _make_batch_result(
            ["doc1", "doc2"], [doc1_result, doc2_result]
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir), force=True,
        )

        assert report.total_documents_processed == 5
        assert report.documents_skipped == 3
        assert report.documents_with_evidence == 2
        assert report.total_evidence_items == 2
        assert report.verified_items == 2
        assert mock_orch.extract_batch.call_count == 1

        assert (output_dir / "extracted_evidence.jsonl").exists()
        assert (output_dir / "evidence_review.jsonl").exists()
        assert (output_dir / "extraction_report.json").exists()

        with open(output_dir / "extracted_evidence.jsonl") as fh:
            evidence_lines = [json.loads(line) for line in fh if line.strip()]
        assert len(evidence_lines) == 2

        with open(output_dir / "evidence_review.jsonl") as fh:
            review_lines = [json.loads(line) for line in fh if line.strip()]
        skipped_in_review = [r for r in review_lines if r.get("status") == "skipped"]
        assert len(skipped_in_review) == 3

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_batch_size_one_processes_individually(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]

        doc1_result = ExtractionResult(
            document_id="doc1",
            evidence_items=[
                EvidenceItem(document_id="doc1", field="recommendation", value="val",
                            page=2, quote="Liraglutide is recommended as an option",
                            confidence=0.9, status=EvidenceStatus.VERIFIED.value),
            ],
        )
        doc2_result = ExtractionResult(
            document_id="doc2",
            evidence_items=[
                EvidenceItem(document_id="doc2", field="recommendation", value="val",
                            page=1, quote="The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity.",
                            confidence=0.9, status=EvidenceStatus.VERIFIED.value),
            ],
        )
        mock_orch.extract_batch.side_effect = [
            _make_batch_result(["doc1"], [doc1_result], batch_id=1),
            _make_batch_result(["doc2"], [doc2_result], batch_id=2),
        ]

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir),
            force=True, batch_size=1,
        )

        assert mock_orch.extract_batch.call_count == 2
        assert report.documents_with_evidence == 2
        assert report.total_evidence_items == 2

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_batch_size_larger_than_eligible(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]

        doc1_result = ExtractionResult(
            document_id="doc1",
            evidence_items=[
                EvidenceItem(document_id="doc1", field="rec", value="val",
                            page=2, quote="Liraglutide is recommended as an option",
                            confidence=0.9, status=EvidenceStatus.VERIFIED.value),
            ],
        )
        doc2_result = ExtractionResult(
            document_id="doc2",
            evidence_items=[
                EvidenceItem(document_id="doc2", field="rec", value="val",
                            page=1, quote="The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity.",
                            confidence=0.9, status=EvidenceStatus.VERIFIED.value),
            ],
        )
        mock_orch.extract_batch.return_value = _make_batch_result(
            ["doc1", "doc2"], [doc1_result, doc2_result]
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir),
            force=True, batch_size=10,
        )

        assert mock_orch.extract_batch.call_count == 1
        assert report.documents_with_evidence == 2

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_batch_failure_marks_all_docs_failed(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]
        mock_orch.extract_batch.return_value = BatchResult(
            batch_id=1, document_ids=["doc1", "doc2"],
            model="exhausted", attempt=0, status="failed",
            error="All models exhausted",
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir), force=True,
        )

        assert report.documents_failed == 2
        assert report.documents_with_evidence == 0
        assert len(report.failures) == 2

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_partial_batch_failure(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]

        doc1_result = ExtractionResult(
            document_id="doc1",
            evidence_items=[
                EvidenceItem(document_id="doc1", field="rec", value="val",
                            page=2, quote="Liraglutide is recommended as an option",
                            confidence=0.9, status=EvidenceStatus.VERIFIED.value),
            ],
        )
        doc2_result = ExtractionResult(
            document_id="doc2",
            errors=["No evidence returned for document doc2"],
        )
        mock_orch.extract_batch.return_value = _make_batch_result(
            ["doc1", "doc2"], [doc1_result, doc2_result]
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir), force=True,
        )

        assert report.documents_with_evidence == 1
        assert report.documents_no_evidence == 1
        assert report.total_evidence_items == 1
        assert len(report.failures) == 1
        assert report.failures[0]["document_id"] == "doc2"

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_metadata_includes_batch_size(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]
        mock_orch.extract_batch.return_value = BatchResult(
            batch_id=1, document_ids=[], model="test-model",
            attempt=1, status="success", results=[],
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir),
            force=True, batch_size=5,
        )

        assert report.metadata.get("batch_size") == 5

        with open(output_dir / "extraction_report.json") as fh:
            written_report = json.load(fh)
        assert written_report["metadata"]["batch_size"] == 5

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_resume_skips_processed_docs(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        # Simulate doc1 already processed
        processed_path = output_dir / "processed_documents.jsonl"
        with open(processed_path, "w") as fh:
            fh.write(json.dumps({"document_id": "doc1", "status": "processed", "model": "old-model", "timestamp": "2026-01-01", "evidence_count": 5}) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]

        doc2_result = ExtractionResult(
            document_id="doc2",
            evidence_items=[
                EvidenceItem(document_id="doc2", field="rec", value="val",
                            page=1, quote="The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity.",
                            confidence=0.9, status=EvidenceStatus.VERIFIED.value),
            ],
        )
        mock_orch.extract_batch.return_value = BatchResult(
            batch_id=1, document_ids=["doc2"], model="test-model",
            attempt=1, status="success", results=[doc2_result],
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir),
            force=False, batch_size=2,
        )

        # doc1 should be skipped (already processed), only doc2 processed
        assert mock_orch.extract_batch.call_count == 1
        assert report.documents_with_evidence == 1
        # doc1 is in skipped (processed previously), doc3/4/5 are role/exclude skipped
        assert report.metadata.get("resumed") is True
        assert report.metadata.get("previously_processed") == 1

    @patch("hta_predictor.evidence_pipeline.ModelOrchestrator")
    def test_force_clears_state(self, mock_orch_class, sample_classified_docs, sample_pages, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with open(input_dir / "classified_documents.jsonl", "w") as fh:
            for doc in sample_classified_docs:
                fh.write(json.dumps(doc.as_json()) + "\n")
        with open(input_dir / "pages.jsonl", "w") as fh:
            for page in sample_pages:
                fh.write(json.dumps(page.as_json()) + "\n")

        # Create old processed state
        processed_path = output_dir / "processed_documents.jsonl"
        with open(processed_path, "w") as fh:
            fh.write(json.dumps({"document_id": "doc1", "status": "processed", "model": "old", "timestamp": "2026-01-01", "evidence_count": 5}) + "\n")

        mock_orch = MagicMock()
        mock_orch_class.return_value = mock_orch
        mock_orch.get_available_models.return_value = ["test-model"]

        doc1_result = ExtractionResult(document_id="doc1", evidence_items=[
            EvidenceItem(document_id="doc1", field="rec", value="v", page=2,
                        quote="Liraglutide is recommended as an option", confidence=0.9,
                        status=EvidenceStatus.VERIFIED.value),
        ])
        doc2_result = ExtractionResult(document_id="doc2", evidence_items=[
            EvidenceItem(document_id="doc2", field="rec", value="v", page=1,
                        quote="The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity.",
                        confidence=0.9, status=EvidenceStatus.VERIFIED.value),
        ])
        mock_orch.extract_batch.return_value = BatchResult(
            batch_id=1, document_ids=["doc1", "doc2"], model="test-model",
            attempt=1, status="success", results=[doc1_result, doc2_result],
        )

        report = run_extraction_pipeline(
            input_dir=str(input_dir), output_dir=str(output_dir),
            force=True, batch_size=2,
        )

        # force=True should reprocess all docs including doc1
        assert mock_orch.extract_batch.call_count == 1
        assert report.documents_with_evidence == 2
        assert report.metadata.get("resumed") is False

    def test_missing_input_files(self, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"

        with pytest.raises(FileNotFoundError, match="classified_documents.jsonl not found"):
            run_extraction_pipeline(
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                force=True,
            )


# ---------------------------------------------------------------------------
# Test EvidenceItem serialization
# ---------------------------------------------------------------------------

class TestEvidenceItemSerialization:
    def test_as_json_includes_all_fields(self):
        item = EvidenceItem(
            document_id="doc123",
            field="recommendation",
            value="Liraglutide recommended",
            page=4,
            quote="Liraglutide is recommended",
            confidence=0.95,
            appraisal_id="TA664",
            asset_name="Liraglutide",
            document_type="final_guidance",
            document_role="primary_decision",
            extraction_method="llm_structured",
            status="verified",
            conflict_flag=False,
            verification_status="verified",
            verification_note="Verified at position 10",
        )

        data = item.as_json()
        assert data["document_id"] == "doc123"
        assert data["field"] == "recommendation"
        assert data["value"] == "Liraglutide recommended"
        assert data["page"] == 4
        assert data["quote"] == "Liraglutide is recommended"
        assert data["confidence"] == 0.95
        assert data["appraisal_id"] == "TA664"
        assert data["asset_name"] == "Liraglutide"
        assert data["document_type"] == "final_guidance"
        assert data["document_role"] == "primary_decision"
        assert data["extraction_method"] == "llm_structured"
        assert data["status"] == "verified"
        assert data["conflict_flag"] is False
        assert data["verification_status"] == "verified"
        assert data["verification_note"] == "Verified at position 10"