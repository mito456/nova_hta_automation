"""Tests for evidence extraction with mocked LLM."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from hta_predictor.classification import ClassifiedDocument
from hta_predictor.evidence_extraction import (
    BatchResult,
    ExtractionResult,
    GeminiExtractor,
    ModelCooldown,
    ModelOrchestrator,
    build_batch_extraction_prompt,
    build_extraction_prompt,
    detect_conflicts,
    extract_evidence_from_batch,
    extract_evidence_from_document,
    select_pages_for_extraction,
    validate_and_verify_evidence,
)
from hta_predictor.evidence_utils import QuoteVerificationResult
from hta_predictor.models import EvidenceItem, EvidenceStatus, PageRecord


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_classified_doc():
    return ClassifiedDocument(
        document_id="doc123",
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
    )


@pytest.fixture
def sample_pages():
    return [
        PageRecord(
            document_id="doc123",
            page_number=1,
            text="Liraglutide for managing overweight and obesity. Technology appraisal guidance. Published: 9 December 2020.",
            text_length=100,
            extraction_status="complete",
        ),
        PageRecord(
            document_id="doc123",
            page_number=4,
            text="1 Recommendations\n1.1 Liraglutide is recommended as an option for managing overweight and obesity alongside a reduced-calorie diet and increased physical activity in adults, only if they have a body mass index (BMI) of at least 35 kg/m2.",
            text_length=250,
            extraction_status="complete",
        ),
        PageRecord(
            document_id="doc123",
            page_number=6,
            text="2 Information about liraglutide\nMarketing authorisation\n2.1 Liraglutide (Saxenda, Novo Nordisk) is indicated as an adjunct to a reduced-calorie diet and increased physical activity for weight management in adult patients with an initial BMI of 30 kg/m2 or more.",
            text_length=280,
            extraction_status="complete",
        ),
        PageRecord(
            document_id="doc123",
            page_number=14,
            text="Cost-effectiveness results\n3.13 The company's base-case ICER for liraglutide plus diet and exercise compared with diet and exercise alone was £11,293 per QALY gained.",
            text_length=200,
            extraction_status="complete",
        ),
    ]


@pytest.fixture
def mock_gemini_response():
    """Mock response from Gemini for final_guidance document."""
    return [
        {
            "field": "recommendation",
            "value": "Liraglutide is recommended as an option for managing overweight and obesity alongside a reduced-calorie diet and increased physical activity in adults",
            "page": 4,
            "quote": "Liraglutide is recommended as an option for managing overweight and obesity alongside a reduced-calorie diet and increased physical activity in adults",
            "confidence": 0.95,
        },
        {
            "field": "patient_population",
            "value": "Adults with BMI of at least 35 kg/m2",
            "page": 4,
            "quote": "only if they have a body mass index (BMI) of at least 35 kg/m2",
            "confidence": 0.9,
        },
        {
            "field": "intervention",
            "value": "Liraglutide (Saxenda) plus reduced-calorie diet and increased physical activity",
            "page": 6,
            "quote": "Liraglutide (Saxenda, Novo Nordisk) is indicated as an adjunct to a reduced-calorie diet and increased physical activity for weight management",
            "confidence": 0.9,
        },
        {
            "field": "icer",
            "value": "£11,293 per QALY gained",
            "page": 14,
            "quote": "The company's base-case ICER for liraglutide plus diet and exercise compared with diet and exercise alone was £11,293 per QALY gained",
            "confidence": 0.95,
        },
    ]


# ---------------------------------------------------------------------------
# Tests for select_pages_for_extraction
# ---------------------------------------------------------------------------

class TestPageSelection:
    def test_selects_all_when_under_limit(self, sample_pages):
        selected = select_pages_for_extraction(sample_pages, sample_pages[0].document_id, max_pages=10)
        assert len(selected) == 4

    def test_respects_max_pages(self, sample_pages):
        selected = select_pages_for_extraction(sample_pages, sample_pages[0].document_id, max_pages=2)
        assert len(selected) == 2

    def test_prioritizes_relevant_pages(self, sample_pages):
        # Page 1 gets first+last page boost (8), Page 14 has many keywords (4)
        # Page 4 has "recommendation" (1), Page 6 has "intervention" (1)
        selected = select_pages_for_extraction(sample_pages, sample_pages[0].document_id, max_pages=2)
        page_nums = [p.page_number for p in selected]
        # Page 1 gets boost, page 14 has "icer", "cost", "qaly", "cost-effective"
        assert 1 in page_nums  # First page boost
        assert 14 in page_nums  # High keyword score

    def test_skips_empty_pages(self, sample_pages):
        pages_with_empty = sample_pages + [
            PageRecord(
                document_id="doc123",
                page_number=5,
                text="",
                text_length=0,
                extraction_status="complete",
                empty=True,
            )
        ]
        selected = select_pages_for_extraction(pages_with_empty, sample_pages[0].document_id, max_pages=10)
        assert len(selected) == 4  # Empty page excluded


# ---------------------------------------------------------------------------
# Tests for build_extraction_prompt
# ---------------------------------------------------------------------------

class TestBuildExtractionPrompt:
    def test_prompt_contains_metadata(self, sample_classified_doc, sample_pages):
        prompt = build_extraction_prompt(sample_classified_doc, sample_pages[:2], ["recommendation", "icer"])
        assert "doc123" in prompt
        assert "TA664" in prompt
        assert "Liraglutide" in prompt
        assert "final_guidance" in prompt
        assert "primary_decision" in prompt
        assert "recommendation" in prompt
        assert "icer" in prompt

    def test_prompt_contains_page_text(self, sample_classified_doc, sample_pages):
        prompt = build_extraction_prompt(sample_classified_doc, sample_pages[:1], ["recommendation"])
        assert "PAGE 1" in prompt
        assert "Liraglutide for managing" in prompt


# ---------------------------------------------------------------------------
# Tests for validate_and_verify_evidence
# ---------------------------------------------------------------------------

class TestValidateAndVerifyEvidence:
    def test_validates_good_items(self, sample_classified_doc, sample_pages, mock_gemini_response):
        verified, review = validate_and_verify_evidence(
            mock_gemini_response, sample_pages, sample_classified_doc, verify_quotes=True
        )
        assert len(verified) == 4
        assert len(review) == 0
        for item in verified:
            assert item.status == EvidenceStatus.VERIFIED.value
            assert item.verification_status == "verified"

    def test_rejects_low_confidence(self, sample_classified_doc, sample_pages):
        items = [{
            "field": "recommendation",
            "value": "Some value",
            "page": 4,
            "quote": "Liraglutide is recommended as an option for managing overweight",
            "confidence": 0.3,  # Below default threshold of 0.5
        }]
        verified, review = validate_and_verify_evidence(items, sample_pages, sample_classified_doc)
        assert len(verified) == 0
        assert len(review) == 1
        assert "below threshold" in review[0].verification_note

    def test_rejects_missing_fields(self, sample_classified_doc, sample_pages):
        items = [{
            "field": "",  # Missing field
            "value": "Some value",
            "page": 4,
            "quote": "Some quote",
            "confidence": 0.9,
        }]
        verified, review = validate_and_verify_evidence(items, sample_pages, sample_classified_doc)
        assert len(verified) == 0
        assert len(review) == 1

    def test_rejects_nonexistent_page(self, sample_classified_doc, sample_pages):
        items = [{
            "field": "recommendation",
            "value": "Some value",
            "page": 999,  # Page doesn't exist
            "quote": "Some quote",
            "confidence": 0.9,
        }]
        verified, review = validate_and_verify_evidence(items, sample_pages, sample_classified_doc)
        assert len(verified) == 0
        assert len(review) == 1
        assert "not found" in review[0].verification_note

    def test_rejects_unverifiable_quote(self, sample_classified_doc, sample_pages):
        items = [{
            "field": "recommendation",
            "value": "Some value",
            "page": 4,
            "quote": "This quote does not exist in the page text at all",
            "confidence": 0.9,
        }]
        verified, review = validate_and_verify_evidence(items, sample_pages, sample_classified_doc, verify_quotes=True)
        assert len(verified) == 0
        assert len(review) == 1
        assert "verification failed" in review[0].verification_note.lower()

    def test_skips_verification_when_disabled(self, sample_classified_doc, sample_pages):
        items = [{
            "field": "recommendation",
            "value": "Some value",
            "page": 4,
            "quote": "This quote does not exist in the page text at all",
            "confidence": 0.9,
        }]
        verified, review = validate_and_verify_evidence(items, sample_pages, sample_classified_doc, verify_quotes=False)
        # Without verification, it passes (but quote may not be meaningful)
        assert len(verified) == 1


# ---------------------------------------------------------------------------
# Tests for detect_conflicts
# ---------------------------------------------------------------------------

class TestDetectConflicts:
    def test_no_conflict_single_value(self, sample_classified_doc):
        items = [
            EvidenceItem(
                document_id="doc123",
                field="recommendation",
                value="Liraglutide is recommended",
                page=4,
                quote="Liraglutide is recommended",
                confidence=0.9,
                status=EvidenceStatus.VERIFIED.value,
            ),
        ]
        result = detect_conflicts(items)
        assert not result[0].conflict_flag
        assert result[0].status == EvidenceStatus.VERIFIED.value

    def test_conflict_different_values(self, sample_classified_doc):
        items = [
            EvidenceItem(
                document_id="doc123",
                field="recommendation",
                value="Liraglutide is recommended for BMI >= 35",
                page=4,
                quote="Liraglutide is recommended for BMI >= 35",
                confidence=0.9,
                status=EvidenceStatus.VERIFIED.value,
            ),
            EvidenceItem(
                document_id="doc123",
                field="recommendation",
                value="Liraglutide is contraindicated and not recommended",  # Materially different - contraindicated
                page=6,
                quote="Liraglutide is contraindicated and not recommended",
                confidence=0.9,
                status=EvidenceStatus.VERIFIED.value,
            ),
        ]
        result = detect_conflicts(items)
        assert result[0].conflict_flag
        assert result[1].conflict_flag
        assert result[0].status == EvidenceStatus.CONFLICT.value

    def test_no_conflict_substring(self, sample_classified_doc):
        items = [
            EvidenceItem(
                document_id="doc123",
                field="population",
                value="Adults with BMI >= 35 kg/m2",
                page=4,
                quote="Adults with BMI >= 35 kg/m2",
                confidence=0.9,
                status=EvidenceStatus.VERIFIED.value,
            ),
            EvidenceItem(
                document_id="doc123",
                field="population",
                value="Adults with BMI >= 35 kg/m2 and non-diabetic hyperglycaemia",
                page=5,
                quote="Adults with BMI >= 35 kg/m2 and non-diabetic hyperglycaemia",
                confidence=0.9,
                status=EvidenceStatus.VERIFIED.value,
            ),
        ]
        result = detect_conflicts(items)
        # One is substring of other - not a material conflict
        assert not result[0].conflict_flag
        assert not result[1].conflict_flag


# ---------------------------------------------------------------------------
# Tests for extract_evidence_from_document (with mocked LLM)
# ---------------------------------------------------------------------------

class TestExtractEvidenceFromDocument:
    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_successful_extraction(self, mock_extractor_class, sample_classified_doc, sample_pages, mock_gemini_response):
        mock_extractor = MagicMock()
        mock_extractor.extract.return_value = mock_gemini_response
        mock_extractor_class.return_value = mock_extractor

        result = extract_evidence_from_document(sample_classified_doc, sample_pages, mock_extractor)

        assert isinstance(result, ExtractionResult)
        assert result.document_id == "doc123"
        assert len(result.evidence_items) == 4
        assert result.llm_calls == 1
        assert result.pages_processed == 4

        # Check evidence items have correct metadata
        for item in result.evidence_items:
            assert item.document_id == "doc123"
            assert item.appraisal_id == "TA664"
            assert item.asset_name == "Liraglutide"
            assert item.document_type == "final_guidance"
            assert item.document_role == "primary_decision"

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_llm_failure_handled(self, mock_extractor_class, sample_classified_doc, sample_pages):
        mock_extractor = MagicMock()
        mock_extractor.extract.side_effect = RuntimeError("API error")
        mock_extractor_class.return_value = mock_extractor

        result = extract_evidence_from_document(sample_classified_doc, sample_pages, mock_extractor)

        assert len(result.evidence_items) == 0
        assert len(result.errors) == 1
        assert "API error" in result.errors[0]

    def test_no_target_fields_returns_empty(self):
        doc = ClassifiedDocument(
            document_id="doc123",
            document_type="administrative",  # No fields defined
            document_role="administrative",
            relevance="exclude",
        )
        result = extract_evidence_from_document(doc, sample_pages)
        assert len(result.evidence_items) == 0
        assert "No target fields defined" in result.errors[0]


# ---------------------------------------------------------------------------
# Tests for GeminiExtractor (mocked)
# ---------------------------------------------------------------------------

class TestGeminiExtractor:
    @patch("hta_predictor.evidence_extraction.genai")
    @patch("hta_predictor.evidence_extraction.validate_gemini_config")
    def test_initialization(self, mock_validate, mock_genai):
        """Test extractor initialization with mocked genai."""
        mock_validate.return_value = (True, None)
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model
        
        extractor = GeminiExtractor()
        assert extractor is not None
        mock_genai.configure.assert_called_once()
        mock_genai.GenerativeModel.assert_called_once()

    @patch("hta_predictor.evidence_extraction.genai")
    @patch("hta_predictor.evidence_extraction.validate_gemini_config")
    def test_extract_with_retry(self, mock_validate, mock_genai):
        mock_validate.return_value = (True, None)
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model

        # First two calls fail, third succeeds
        mock_response1 = MagicMock()
        mock_response1.text = None  # Empty response
        mock_response2 = MagicMock()
        mock_response2.text = 'not json'
        mock_response3 = MagicMock()
        mock_response3.text = '[{"field": "test", "value": "val", "page": 1, "quote": "quote", "confidence": 0.9}]'

        mock_model.generate_content.side_effect = [
            mock_response1,
            mock_response2,
            mock_response3,
        ]

        extractor = GeminiExtractor()
        result = extractor.extract("test prompt")

        assert len(result) == 1
        assert result[0]["field"] == "test"
        assert mock_model.generate_content.call_count == 3

    @patch("hta_predictor.evidence_extraction.genai")
    @patch("hta_predictor.evidence_extraction.validate_gemini_config")
    def test_extract_all_retries_exhausted(self, mock_validate, mock_genai):
        mock_validate.return_value = (True, None)
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model
        mock_model.generate_content.side_effect = Exception("API down")

        extractor = GeminiExtractor()
        with pytest.raises(RuntimeError, match="failed after 3 attempts"):
            extractor.extract("test prompt")

    @patch("hta_predictor.evidence_extraction.genai")
    @patch("hta_predictor.evidence_extraction.validate_gemini_config")
    def test_extract_batch_returns_dict(self, mock_validate, mock_genai):
        mock_validate.return_value = (True, None)
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model

        batch_response = {
            "doc_a": [{"field": "recommendation", "value": "val", "page": 1, "quote": "test quote text here for meaning", "confidence": 0.9}],
            "doc_b": [{"field": "icer", "value": "£5000", "page": 3, "quote": "another meaningful quote text here for testing", "confidence": 0.85}],
        }
        mock_response = MagicMock()
        mock_response.text = json.dumps(batch_response)
        mock_model.generate_content.return_value = mock_response

        extractor = GeminiExtractor()
        result = extractor.extract_batch("test prompt")

        assert isinstance(result, dict)
        assert "doc_a" in result
        assert "doc_b" in result
        assert len(result["doc_a"]) == 1
        assert len(result["doc_b"]) == 1


# ---------------------------------------------------------------------------
# Tests for build_batch_extraction_prompt
# ---------------------------------------------------------------------------

class TestBuildBatchExtractionPrompt:
    def test_contains_both_documents(self, sample_classified_doc, sample_pages):
        doc2 = ClassifiedDocument(
            document_id="doc456",
            appraisal_id="TA875",
            asset_name="Semaglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="committee_papers",
            document_role="primary_evidence",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.9,
        )
        pages2 = [
            PageRecord(
                document_id="doc456",
                page_number=1,
                text="Semaglutide clinical trial results for obesity.",
                text_length=50,
                extraction_status="complete",
            ),
        ]

        docs = [
            (sample_classified_doc, sample_pages[:2], ["recommendation"]),
            (doc2, pages2, ["clinical_effectiveness"]),
        ]
        prompt = build_batch_extraction_prompt(docs)

        assert "doc123" in prompt
        assert "doc456" in prompt
        assert "TA664" in prompt
        assert "TA875" in prompt
        assert "Liraglutide" in prompt
        assert "Semaglutide" in prompt
        assert "recommendation" in prompt
        assert "clinical_effectiveness" in prompt

    def test_separates_documents_clearly(self, sample_classified_doc, sample_pages):
        doc2 = ClassifiedDocument(
            document_id="doc789",
            appraisal_id="TA494",
            asset_name="Naltrexone-bupropion",
            document_type="evidence_review",
            document_role="supporting_evidence",
        )
        pages2 = [
            PageRecord(document_id="doc789", page_number=1, text="Review text.", text_length=11, extraction_status="complete"),
        ]

        docs = [
            (sample_classified_doc, sample_pages[:1], ["recommendation"]),
            (doc2, pages2, ["clinical_effectiveness"]),
        ]
        prompt = build_batch_extraction_prompt(docs)

        # Verify document separator format
        assert "=== DOCUMENT doc123 ===" in prompt
        assert "=== DOCUMENT doc789 ===" in prompt


# ---------------------------------------------------------------------------
# Tests for extract_evidence_from_batch
# ---------------------------------------------------------------------------

class TestExtractEvidenceFromBatch:
    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_batch_separation_two_documents(self, mock_extractor_class, sample_classified_doc, sample_pages):
        doc2 = ClassifiedDocument(
            document_id="doc456",
            appraisal_id="TA875",
            asset_name="Semaglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="committee_papers",
            document_role="primary_evidence",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.9,
        )
        pages2 = [
            PageRecord(
                document_id="doc456",
                page_number=1,
                text="The committee reviewed the clinical evidence for semaglutide treatment in adults with obesity.",
                text_length=91,
                extraction_status="complete",
            ),
        ]

        mock_extractor = MagicMock()
        batch_response = {
            "doc123": [
                {
                    "field": "recommendation",
                    "value": "Liraglutide recommended",
                    "page": 4,
                    "quote": "Liraglutide is recommended as an option for managing overweight and obesity alongside a reduced-calorie diet and increased physical activity in adults",
                    "confidence": 0.95,
                }
            ],
            "doc456": [
                {
                    "field": "clinical_effectiveness",
                    "value": "Semaglutide shows efficacy",
                    "page": 1,
                    "quote": "The committee reviewed the clinical evidence for semaglutide treatment in adults with obesity.",
                    "confidence": 0.9,
                }
            ],
        }
        mock_extractor.extract_batch.return_value = batch_response
        mock_extractor_class.return_value = mock_extractor

        results = extract_evidence_from_batch(
            [(sample_classified_doc, sample_pages), (doc2, pages2)],
            mock_extractor,
        )

        assert len(results) == 2
        assert results[0].document_id == "doc123"
        assert results[1].document_id == "doc456"
        assert results[0].llm_calls == 1
        assert results[1].llm_calls == 1
        assert len(results[0].evidence_items) == 1
        assert len(results[1].evidence_items) == 1

        # Verify no cross-document contamination
        assert results[0].evidence_items[0].document_id == "doc123"
        assert results[1].evidence_items[0].document_id == "doc456"

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_atomic_evidence_multiple_claims(self, mock_extractor_class, sample_classified_doc, sample_pages):
        mock_extractor = MagicMock()
        batch_response = {
            "doc123": [
                {
                    "field": "recommendation",
                    "value": "Liraglutide recommended for BMI >= 35",
                    "page": 4,
                    "quote": "Liraglutide is recommended as an option for managing overweight and obesity alongside a reduced-calorie diet and increased physical activity in adults",
                    "confidence": 0.95,
                },
                {
                    "field": "icer",
                    "value": "£11,293 per QALY gained",
                    "page": 14,
                    "quote": "The company's base-case ICER for liraglutide plus diet and exercise compared with diet and exercise alone was £11,293 per QALY gained",
                    "confidence": 0.95,
                },
                {
                    "field": "patient_population",
                    "value": "Adults with BMI >= 35 kg/m2",
                    "page": 4,
                    "quote": "only if they have a body mass index (BMI) of at least 35 kg/m2",
                    "confidence": 0.9,
                },
            ],
        }
        mock_extractor.extract_batch.return_value = batch_response
        mock_extractor_class.return_value = mock_extractor

        results = extract_evidence_from_batch(
            [(sample_classified_doc, sample_pages)],
            mock_extractor,
        )

        assert len(results) == 1
        assert len(results[0].evidence_items) == 3
        # Each evidence item should be independent
        fields = [item.field for item in results[0].evidence_items]
        assert "recommendation" in fields
        assert "icer" in fields
        assert "patient_population" in fields

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_document_isolation_no_cross_contamination(self, mock_extractor_class, sample_classified_doc, sample_pages):
        doc2 = ClassifiedDocument(
            document_id="doc456",
            appraisal_id="TA875",
            asset_name="Semaglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="committee_papers",
            document_role="primary_evidence",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.9,
        )
        pages2 = [
            PageRecord(
                document_id="doc456",
                page_number=1,
                text="Semaglutide clinical trial results for obesity management.",
                text_length=55,
                extraction_status="complete",
            ),
        ]

        mock_extractor = MagicMock()
        # Deliberately assign wrong document's evidence to doc123
        batch_response = {
            "doc123": [
                {
                    "field": "recommendation",
                    "value": "Semaglutide recommended",  # This belongs to doc456's domain
                    "page": 1,
                    "quote": "Semaglutide clinical trial results for obesity management.",  # From doc456's pages
                    "confidence": 0.9,
                }
            ],
            "doc456": [],
        }
        mock_extractor.extract_batch.return_value = batch_response
        mock_extractor_class.return_value = mock_extractor

        results = extract_evidence_from_batch(
            [(sample_classified_doc, sample_pages), (doc2, pages2)],
            mock_extractor,
        )

        # doc123 gets its result, doc456 gets empty
        assert results[0].document_id == "doc123"
        assert results[1].document_id == "doc456"
        # Even if Gemini returns bad data, document_ids on results are correct
        assert results[0].document_id == "doc123"
        assert results[1].document_id == "doc456"

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_batch_llm_failure_handled(self, mock_extractor_class, sample_classified_doc, sample_pages):
        mock_extractor = MagicMock()
        mock_extractor.extract_batch.side_effect = RuntimeError("API error")

        results = extract_evidence_from_batch(
            [(sample_classified_doc, sample_pages)],
            mock_extractor,
        )

        assert len(results) == 1
        assert len(results[0].evidence_items) == 0
        assert len(results[0].errors) == 1
        assert "API error" in results[0].errors[0]

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_batch_missing_document_in_response(self, mock_extractor_class, sample_classified_doc, sample_pages):
        doc2 = ClassifiedDocument(
            document_id="doc456",
            appraisal_id="TA875",
            asset_name="Semaglutide",
            therapy_area="obesity_weight_management",
            lifecycle_stage="published",
            document_type="committee_papers",
            document_role="primary_evidence",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.9,
        )
        pages2 = [
            PageRecord(
                document_id="doc456",
                page_number=1,
                text="Semaglutide clinical evidence review.",
                text_length=35,
                extraction_status="complete",
            ),
        ]

        mock_extractor = MagicMock()
        # Only doc123 in response, doc456 missing
        batch_response = {
            "doc123": [
                {
                    "field": "recommendation",
                    "value": "Liraglutide recommended",
                    "page": 4,
                    "quote": "Liraglutide is recommended as an option for managing overweight and obesity alongside a reduced-calorie diet and increased physical activity in adults",
                    "confidence": 0.95,
                }
            ],
        }
        mock_extractor.extract_batch.return_value = batch_response
        mock_extractor_class.return_value = mock_extractor

        results = extract_evidence_from_batch(
            [(sample_classified_doc, sample_pages), (doc2, pages2)],
            mock_extractor,
        )

        assert len(results) == 2
        # doc123 has evidence
        assert len(results[0].evidence_items) == 1
        assert results[0].document_id == "doc123"
        # doc456 is missing from response - should have error
        assert results[1].document_id == "doc456"
        assert len(results[1].evidence_items) == 0
        assert any("No evidence returned" in e for e in results[1].errors)

    def test_batch_no_target_fields(self):
        doc = ClassifiedDocument(
            document_id="doc_admin",
            document_type="administrative",
            document_role="administrative",
            relevance="exclude",
        )
        pages = [
            PageRecord(document_id="doc_admin", page_number=1, text="Admin page.", text_length=10, extraction_status="complete"),
        ]
        results = extract_evidence_from_batch([(doc, pages)])
        assert len(results) == 1
        assert "No target fields defined" in results[0].errors[0]

    def test_batch_empty_input(self):
        results = extract_evidence_from_batch([])
        assert results == []


# ---------------------------------------------------------------------------
# Tests for ModelOrchestrator
# ---------------------------------------------------------------------------

class TestModelCooldown:
    def test_fresh_cooldown_is_available(self):
        cooldown = ModelCooldown(model_name="test-model")
        assert cooldown.is_available

    def test_mark_limited_makes_unavailable(self):
        cooldown = ModelCooldown(model_name="test-model")
        cooldown.mark_limited(cooldown_seconds=9999)
        assert not cooldown.is_available
        assert cooldown.consecutive_failures == 1

    def test_mark_success_resets_failures(self):
        cooldown = ModelCooldown(model_name="test-model")
        cooldown.mark_limited(cooldown_seconds=9999)
        cooldown.mark_success()
        assert cooldown.consecutive_failures == 0
        assert cooldown.is_available

    def test_permanent_unavailability(self):
        cooldown = ModelCooldown(model_name="test-model")
        cooldown.mark_permanently_unavailable()
        assert not cooldown.is_available


class TestModelOrchestrator:
    def test_init_default_models(self):
        orch = ModelOrchestrator()
        assert len(orch.model_priority) > 0
        assert len(orch.model_fallbacks) > 0
        assert "gemini-2.0-flash" in orch._unavailable_models

    def test_init_custom_models(self):
        orch = ModelOrchestrator(
            model_priority=["model-a", "model-b"],
            model_fallbacks=["model-c"],
        )
        assert orch.model_priority == ["model-a", "model-b"]
        assert orch.model_fallbacks == ["model-c"]

    def test_available_models_excludes_excluded(self):
        orch = ModelOrchestrator()
        available = orch.get_available_models()
        assert "gemini-2.0-flash" not in available
        assert "gemini-2.0-flash-lite" not in available

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_extract_batch_success(self, mock_extractor_class):
        mock_extractor = MagicMock()
        batch_response = {
            "doc_a": [{"field": "recommendation", "value": "val", "page": 1, "quote": "test quote text here for meaning", "confidence": 0.9}],
        }
        mock_extractor.extract_batch.return_value = batch_response
        mock_extractor_class.return_value = mock_extractor

        orch = ModelOrchestrator(model_priority=["test-model"], model_fallbacks=[])
        doc = ClassifiedDocument(
            document_id="doc_a",
            document_type="final_guidance",
            document_role="primary_decision",
            therapy_area="obesity_weight_management",
        )
        pages = [PageRecord(document_id="doc_a", page_number=1, text="test quote text here for meaning", text_length=30, extraction_status="complete")]

        result = orch.extract_batch([(doc, pages)], batch_id=1)

        assert result.status == "success"
        assert result.model == "test-model"
        assert result.batch_id == 1
        assert len(result.results) == 1

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_extract_batch_failover_on_404(self, mock_extractor_class):
        call_count = {"n": 0}

        def side_effect(model_name=None):
            n = call_count["n"]
            call_count["n"] += 1
            mock = MagicMock()
            if n == 0:  # First model fails with 404
                mock.extract_batch.side_effect = Exception("404 Not Found")
            else:  # Second model succeeds
                mock.extract_batch.return_value = {
                    "doc_a": [{"field": "rec", "value": "v", "page": 1, "quote": "test meaningful quote text here", "confidence": 0.9}],
                }
            return mock

        mock_extractor_class.side_effect = side_effect

        orch = ModelOrchestrator(
            model_priority=["bad-model", "good-model"],
            model_fallbacks=[],
        )
        doc = ClassifiedDocument(
            document_id="doc_a",
            document_type="final_guidance",
            document_role="primary_decision",
            therapy_area="obesity_weight_management",
        )
        pages = [PageRecord(document_id="doc_a", page_number=1, text="test meaningful quote text here", text_length=30, extraction_status="complete")]

        result = orch.extract_batch([(doc, pages)], batch_id=1)

        assert result.status == "success"
        assert result.model == "good-model"
        assert "bad-model" not in orch.get_available_models()

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_extract_batch_auth_error_stops_cascade(self, mock_extractor_class):
        mock_extractor = MagicMock()
        mock_extractor.extract_batch.side_effect = Exception("401 Unauthorized: invalid API key")
        mock_extractor_class.return_value = mock_extractor

        orch = ModelOrchestrator(
            model_priority=["model-a", "model-b"],
            model_fallbacks=["model-c"],
        )
        doc = ClassifiedDocument(
            document_id="doc_a",
            document_type="final_guidance",
            document_role="primary_decision",
            therapy_area="obesity_weight_management",
        )
        pages = [PageRecord(document_id="doc_a", page_number=1, text="test page", text_length=9, extraction_status="complete")]

        result = orch.extract_batch([(doc, pages)], batch_id=1)

        assert result.status == "failed"
        # All models should be marked unavailable after auth error
        assert "model-a" in orch._unavailable_models

    @patch("hta_predictor.evidence_extraction.GeminiExtractor")
    def test_extract_batch_all_models_exhausted(self, mock_extractor_class):
        mock_extractor = MagicMock()
        mock_extractor.extract_batch.side_effect = Exception("API down")
        mock_extractor_class.return_value = mock_extractor

        orch = ModelOrchestrator(
            model_priority=["model-a"],
            model_fallbacks=["model-b"],
        )
        doc = ClassifiedDocument(
            document_id="doc_a",
            document_type="final_guidance",
            document_role="primary_decision",
            therapy_area="obesity_weight_management",
        )
        pages = [PageRecord(document_id="doc_a", page_number=1, text="test page", text_length=9, extraction_status="complete")]

        result = orch.extract_batch([(doc, pages)], batch_id=1)

        assert result.status == "failed"
        assert "exhausted" in (result.error or "").lower() or result.model == "exhausted"

    def test_classify_error_rate_limit(self):
        orch = ModelOrchestrator()
        assert orch._classify_error(Exception("429 Too Many Requests")) == "rate_limit"
        assert orch._classify_error(Exception("Rate limit exceeded")) == "rate_limit"

    def test_classify_error_unavailable(self):
        orch = ModelOrchestrator()
        assert orch._classify_error(Exception("404 Not Found")) == "unavailable"
        assert orch._classify_error(Exception("503 Service Unavailable")) == "unavailable"

    def test_classify_error_auth(self):
        orch = ModelOrchestrator()
        assert orch._classify_error(Exception("401 Unauthorized")) == "auth_error"
        assert orch._classify_error(Exception("invalid API key")) == "auth_error"