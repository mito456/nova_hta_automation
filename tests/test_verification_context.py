"""Tests for Milestone 2.5 verification context selection and prompts."""

from __future__ import annotations

import json

import pytest

from hta_predictor.verification_context import (
    build_judge_prompt,
    build_verification_prompt,
    build_verification_context,
    render_context_block,
    select_pages_for_verification,
)
from hta_predictor.verification_models import (
    CONTROLLED_VOCABULARIES,
    VERIFIED_FIELDS,
    FieldVerificationResult,
    GeminiVerificationResponse,
    ModelFieldVerdict,
    VerificationFailure,
)


def make_page(n, text):
    return {"document_id": "doc1", "page_number": n, "text": text}


class TestPageSelection:
    def test_first_meaningful_page_always_selected(self):
        pages = [
            make_page(1, "   \n "),  # empty -> skipped
            make_page(2, "NICE guidance title"),
            make_page(3, "recommendations"),
        ]
        selected = select_pages_for_verification(pages, max_pages=2)
        assert selected[0].page_number == 2
        assert "first_meaningful_page" in selected[0].selection_reasons

    def test_empty_pages_excluded(self):
        pages = [make_page(1, ""), make_page(2, "   ")]
        assert select_pages_for_verification(pages) == []

    def test_appraisal_id_page_boosted(self):
        pages = [
            make_page(1, "plain text nothing special"),
            make_page(2, "The committee agreed TA875 is recommended"),
        ]
        selected = select_pages_for_verification(pages, appraisal_id="TA875", max_pages=2)
        # First page gets +10 first_meaningful_page boost, always selected first.
        assert selected[0].page_number == 1
        # Page 2 gets appraisal_id_match boost and is included within budget.
        assert len(selected) == 2
        page2 = next(p for p in selected if p.page_number == 2)
        assert any("appraisal_id_match" in r for r in page2.selection_reasons)

    def test_max_pages_respected(self):
        pages = [make_page(i, f"page {i} recommendation guidance") for i in range(1, 21)]
        selected = select_pages_for_verification(pages, max_pages=5)
        assert len(selected) == 5

    def test_deterministic_order_and_selection(self):
        pages = [make_page(i, f"guidance page {i} recommendations") for i in range(1, 11)]
        a = select_pages_for_verification(pages, max_pages=4)
        b = select_pages_for_verification(list(reversed(pages)), max_pages=4)
        assert [(p.page_number, p.text) for p in a] == [(p.page_number, p.text) for p in b]
        # Reading order restored.
        numbers = [p.page_number for p in a]
        assert numbers == sorted(numbers)

    def test_long_text_truncated(self):
        pages = [make_page(1, "x" * 5000)]
        selected = select_pages_for_verification(pages, max_chars_per_page=100)
        assert len(selected[0].text) <= 101 + 1  # 100 chars + ellipsis


class TestContextBuilder:
    def _doc_record(self):
        return {
            "document_id": "doc1",
            "relative_path": "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/final.pdf",
            "filename": "final.pdf",
            "file_type": "pdf",
            "page_count": 3,
        }

    def _classified(self):
        return {
            "document_id": "doc1",
            "appraisal_id": "TA875",
            "asset_name": "Semaglutide",
            "lifecycle_stage": "published",
            "document_type": "final_guidance",
            "document_role": "primary_decision",
            "version_status": "final",
            "relevance": "high",
        }

    def test_builds_full_context(self):
        pages = [make_page(1, "NICE guidance Semaglutide TA875")]
        ctx = build_verification_context(self._doc_record(), self._classified(), pages)
        assert ctx.document_id == "doc1"
        assert ctx.has_source_text
        assert ctx.fields_to_verify() == VERIFIED_FIELDS
        assert any("appraisal_id_match" in s for s in ctx.source_signals)

    def test_no_source_text_flagged(self):
        ctx = build_verification_context(self._doc_record(), self._classified(), [])
        assert not ctx.has_source_text
        assert ctx.pages == []

    def test_prompt_contains_audit_instructions_and_vocab(self):
        pages = [make_page(1, "Final guidance document")]
        ctx = build_verification_context(self._doc_record(), self._classified(), pages)
        prompt = build_verification_prompt(ctx)
        assert "independently auditing" in prompt
        assert "Do not assume the original classification is correct" in prompt
        assert "Do not use external knowledge" in prompt
        assert "insufficient_evidence" in prompt
        # Controlled vocabularies are embedded.
        assert "final_guidance" in prompt
        assert "primary_decision" in prompt
        # Original values shown.
        assert "'final_guidance'" in prompt
        # Compact JSON instruction present.
        assert '"fields"' in prompt

    def test_prompt_shows_path_metadata(self):
        ctx = build_verification_context(self._doc_record(), self._classified(), [])
        block = render_context_block(ctx)
        assert "Semaglutide (TA875)" in block
        assert "no extractable text available" in block

    def test_judge_prompt_lists_competing_interpretations(self):
        ctx = build_verification_context(self._doc_record(), self._classified(), [])
        disputes = [
            {
                "field": "document_type",
                "original_value": "final_guidance",
                "candidates": [
                    {"model": "m1", "verified_value": "final_guidance", "status": "agree", "reason": "title"},
                    {"model": "m2", "verified_value": "committee_papers", "status": "disagree", "reason": "layout"},
                ],
            }
        ]
        prompt = build_judge_prompt(ctx, disputes)
        assert "Do not simply choose the majority" in prompt
        assert "model m1" in prompt and "model m2" in prompt
        assert "committee_papers" in prompt


class TestPydanticModels:
    def test_valid_response_parses(self):
        data = {
            "fields": [
                {
                    "field": "Document_Type",
                    "original_value": "committee_papers",
                    "verified_value": "committee_papers",
                    "status": "agree",
                    "confidence": 0.95,
                    "reason": "Title says committee papers.",
                }
            ]
        }
        parsed = GeminiVerificationResponse.model_validate(data)
        assert parsed.fields[0].field == "document_type"

    def test_invalid_status_rejected(self):
        with pytest.raises(Exception):
            ModelFieldVerdict(field="document_type", status="maybe")

    def test_confidence_bounds_enforced(self):
        with pytest.raises(Exception):
            ModelFieldVerdict(field="relevance", status="agree", confidence=1.5)

    def test_unknown_field_names_allowed_but_filtered_by_engine(self):
        resp = GeminiVerificationResponse.model_validate(
            {"fields": [{"field": "made_up_field", "status": "agree"}]}
        )
        assert resp.fields[0].field == "made_up_field"

    def test_result_serialises_roundtrip(self):
        result = FieldVerificationResult(
            document_id="d1",
            appraisal_id="TA875",
            field="relevance",
            original_value="high",
            verified_value="medium",
            verification_status="disagree",
            verification_confidence=0.9,
            verification_strategy="tier2_multi",
            models_used=["a", "b"],
            reason="r",
            source_signals=["p1:title_or_heading"],
            needs_followup=True,
        )
        row = json.loads(json.dumps(result.model_dump()))
        assert FieldVerificationResult(**row) == result

    def test_failure_model_defaults(self):
        f = VerificationFailure(document_id="d", failure_type="timeout")
        assert f.attempts == 0 and f.field is None

    def test_controlled_vocabularies_complete(self):
        assert set(CONTROLLED_VOCABULARIES) == {
            "lifecycle_stage",
            "document_type",
            "document_role",
            "version_status",
            "relevance",
        }
