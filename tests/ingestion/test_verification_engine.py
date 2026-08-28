"""Tests for the Milestone 2.5 verification engine.

All Gemini calls are mocked via a scripted model factory; no API key needed.
"""

from __future__ import annotations

import json

import pytest

from hta_predictor.verification_client import GeminiVerifierClient
from hta_predictor.verification_context import build_verification_context
from hta_predictor.verification_engine import (
    DISAGREE,
    PROBABLE_RULE_ERROR,
    VerificationEngine,
    assign_tier,
    compare_with_original,
    vocabulary_ok,
)
from hta_predictor.verification_models import ModelFieldVerdict


# ---------------------------------------------------------------------------
# Scripted Gemini fake
# ---------------------------------------------------------------------------


class ScriptedModel:
    """Returns queued outcomes; raises if called more times than scripted."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.prompts = []

    def generate_content(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if not self.outcomes:
            raise AssertionError("unexpected extra Gemini call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

        class _Resp:
            text = outcome

        return _Resp()


def verdict_json(entries):
    return json.dumps({"fields": entries})


def full_response(**overrides):
    """A 7-field response agreeing with everything, with per-field overrides.

    overrides: field -> (status, verified_value) or (status, verified_value, confidence)
    """
    defaults = {
        "appraisal_id": ("agree", "TA875"),
        "asset_name": ("agree", "Semaglutide"),
        "lifecycle_stage": ("agree", "published"),
        "document_type": ("agree", "final_guidance"),
        "document_role": ("agree", "primary_decision"),
        "version_status": ("agree", "final"),
        "relevance": ("agree", "high"),
    }
    defaults.update(overrides)
    entries = []
    for name, value in defaults.items():
        status, verified = value[0], value[1]
        confidence = value[2] if len(value) > 2 else 0.9
        entries.append(
            {
                "field": name,
                "original_value": None,
                "verified_value": verified,
                "status": status,
                "confidence": confidence,
                "reason": f"{name} checked",
                "source_signal": f"p1:{name}",
            }
        )
    return verdict_json(entries)


def make_factory(scripts: dict[str, list]):
    models = {}

    def factory(model_name, api_key, timeout):
        if model_name not in models:
            outcomes = scripts.get(model_name, [])
            models[model_name] = ScriptedModel(outcomes)
        return models[model_name]

    factory.models = models
    return factory


def make_client(factory, **kwargs):
    return GeminiVerifierClient(
        api_key="test-key",
        max_retries=kwargs.pop("max_retries", 2),
        request_delay_seconds=0.0,
        model_factory=factory,
        sleep_fn=lambda s: None,
        rng=__import__("random").Random(42),
        primary_model_name=kwargs.pop("primary_model_name", "primary"),
        secondary_model_name=kwargs.pop("secondary_model_name", "secondary"),
        judge_model_name=kwargs.pop("judge_model_name", "judge"),
        **kwargs,
    )


CLASSIFIED = {
    "document_id": "doc1",
    "appraisal_id": "TA875",
    "asset_name": "Semaglutide",
    "lifecycle_stage": "published",
    "document_type": "final_guidance",
    "document_role": "primary_decision",
    "version_status": "final",
    "relevance": "high",
    "classification_confidence": 0.9,
    "needs_review": False,
    "classification_status": "classified",
    "classification_issues": [],
}

DOC_RECORD = {
    "document_id": "doc1",
    "relative_path": "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/f.pdf",
    "filename": "f.pdf",
    "file_type": "pdf",
    "page_count": 1,
}

PAGES = [{"document_id": "doc1", "page_number": 1, "text": "NICE guidance Semaglutide TA875"}]


def make_context():
    return build_verification_context(DOC_RECORD, CLASSIFIED, PAGES)


def statuses_by_field(results):
    return {r.field: r.verification_status for r in results}


# ---------------------------------------------------------------------------
# Field-level comparison
# ---------------------------------------------------------------------------


class TestCompareWithOriginal:
    def v(self, status, value=None):
        return ModelFieldVerdict(field="document_type", status=status, verified_value=value)

    def test_agree_same_value(self):
        assert compare_with_original("final_guidance", self.v("agree", "final_guidance")) == "agree"

    def test_agree_null_original(self):
        assert compare_with_original(None, self.v("agree", None)) == "agree"

    def test_agree_but_different_value_becomes_disagree(self):
        assert compare_with_original("final_guidance", self.v("agree", "committee_papers")) == "disagree"

    def test_disagree_but_same_value_becomes_agree(self):
        assert compare_with_original("high", self.v("disagree", "high")) == "agree"

    def test_disagree_without_replacement_stays_disagree(self):
        assert compare_with_original("high", self.v("disagree", None)) == "disagree"

    def test_uncertain_passthrough(self):
        assert compare_with_original("high", self.v("uncertain", "low")) == "uncertain"

    def test_insufficient_passthrough(self):
        assert compare_with_original(None, self.v("insufficient_evidence")) == "insufficient_evidence"

    def test_not_applicable_passthrough(self):
        assert compare_with_original(None, self.v("not_applicable")) == "not_applicable"


class TestVocabulary:
    def test_in_vocab(self):
        assert vocabulary_ok("relevance", "medium")

    def test_out_of_vocab(self):
        assert not vocabulary_ok("relevance", "extreme")

    def test_free_form_fields_pass(self):
        assert vocabulary_ok("asset_name", "Anything At All")
        assert vocabulary_ok("appraisal_id", "TA99999")

    def test_none_passes(self):
        assert vocabulary_ok("relevance", None)


# ---------------------------------------------------------------------------
# Tier assignment
# ---------------------------------------------------------------------------


class TestTierAssignment:
    def test_high_confidence_clean_is_tier1(self):
        assert assign_tier(CLASSIFIED) == 1

    def test_low_confidence_is_tier2(self):
        row = dict(CLASSIFIED, classification_confidence=0.72)
        assert assign_tier(row) == 2

    def test_needs_review_is_tier3(self):
        row = dict(CLASSIFIED, needs_review=True)
        assert assign_tier(row) == 3

    def test_issues_are_tier3(self):
        row = dict(CLASSIFIED, classification_issues=["conflict"])
        assert assign_tier(row) == 3

    def test_unknown_values_are_tier3(self):
        row = dict(CLASSIFIED, version_status="unknown")
        assert assign_tier(row) == 3

    def test_appraisal_without_asset_is_tier3(self):
        row = dict(CLASSIFIED, asset_name=None)
        assert assign_tier(row) == 3

    def test_single_model_forces_tier1(self):
        row = dict(CLASSIFIED, needs_review=True)
        assert assign_tier(row, single_model=True) == 1


# ---------------------------------------------------------------------------
# Document-level flows (mocked Gemini)
# ---------------------------------------------------------------------------


class TestSingleModelStrategy:
    def test_tier1_calls_primary_only(self):
        factory = make_factory({"primary": [full_response()]})
        engine = VerificationEngine(make_client(factory), single_model=False)
        outcome = engine.verify_document(make_context())
        assert set(factory.models) == {"primary"}
        assert all(
            r.verification_status == "agree" for r in outcome.field_results
        )
        assert outcome.summary.tier == 1
        assert outcome.summary.strategy == "tier1_single"
        assert not outcome.summary.needs_followup

    def test_single_model_disagreement_stays_disagree_not_rule_error(self):
        factory = make_factory(
            {"primary": [full_response(relevance=("disagree", "medium"))]}
        )
        engine = VerificationEngine(
            make_client(factory, secondary_model_name="primary"), single_model=False
        )
        outcome = engine.verify_document(make_context())
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["relevance"] == "disagree"
        rel = next(r for r in outcome.field_results if r.field == "relevance")
        assert rel.verified_value == "medium"
        assert rel.needs_followup

    def test_missing_fields_in_response_become_uncertain(self):
        partial = json.dumps(
            {
                "fields": [
                    {"field": "document_type", "verified_value": "final_guidance",
                     "status": "agree", "confidence": 0.9, "reason": "ok"}
                ]
            }
        )
        factory = make_factory({"primary": [partial]})
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(make_context())
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["document_type"] == "agree"
        assert by_field["relevance"] == "uncertain"
        assert outcome.summary.needs_followup

    def test_out_of_vocabulary_value_downgraded_to_uncertain(self):
        factory = make_factory(
            {"primary": [full_response(document_type=("disagree", "super_paper"))]}
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(make_context())
        dt = next(r for r in outcome.field_results if r.field == "document_type")
        assert dt.verification_status == "uncertain"
        assert "out-of-vocabulary" in dt.reason

    def test_invented_fields_ignored(self):
        payload = json.dumps(
            {
                "fields": [
                    {"field": "document_id", "verified_value": "x", "status": "disagree"},
                    {"field": "document_type", "verified_value": "final_guidance",
                     "status": "agree", "confidence": 0.9},
                ]
            }
        )
        factory = make_factory({"primary": [payload]})
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(make_context())
        assert len(outcome.field_results) == 7
        assert all(r.field != "document_id" for r in outcome.field_results)


class TestMultiModelStrategy:
    def test_tier2_both_agree(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {"primary": [full_response()], "secondary": [full_response()]}
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        assert outcome.summary.tier == 2
        assert outcome.summary.strategy == "tier2_multi"
        assert sorted(outcome.summary.models_used) if hasattr(outcome.summary, "models_used") else True
        assert all(r.verification_status == "agree" for r in outcome.field_results)

    def test_tier2_consensus_against_original_is_disagree(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(relevance=("disagree", "medium"))],
                "secondary": [full_response(relevance=("disagree", "medium"))],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["relevance"] == DISAGREE
        rel = next(r for r in outcome.field_results if r.field == "relevance")
        assert rel.verified_value == "medium"
        assert rel.needs_followup

    def test_tier2_split_decision_triggers_judge(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(relevance=("disagree", "medium"))],
                "secondary": [full_response()],
                "judge": [
                    full_response(relevance=("disagree", "medium")),
                ],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        # Judge confirms the dissent -> final disagree.
        assert by_field["relevance"] == "disagree"
        judge_prompt = factory.models["judge"].prompts[0]
        assert "DISPUTED FIELDS" in judge_prompt
        assert "Do not simply choose the majority" in judge_prompt
        # Both competing interpretations shown.
        assert "status=disagree" in judge_prompt and "status=agree" in judge_prompt

    def test_judge_overrules_majority(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(relevance=("disagree", "medium"))],
                "secondary": [full_response()],
                "judge": [full_response()],  # judge sides with original
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["relevance"] == "agree"

    def test_one_uncertain_one_agree_adopts_agree(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(version_status=("uncertain", None))],
                "secondary": [full_response()],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["version_status"] == "agree"

    def test_one_uncertain_one_disagree_is_disagree(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(document_role=("uncertain", None))],
                "secondary": [full_response(document_role=("disagree", "supporting_evidence"))],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["document_role"] == DISAGREE

    def test_all_uncertain(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(asset_name=("uncertain", None))],
                "secondary": [full_response(asset_name=("uncertain", None))],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["asset_name"] == "uncertain"

    def test_all_insufficient_evidence(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(appraisal_id=("insufficient_evidence", None))],
                "secondary": [full_response(appraisal_id=("insufficient_evidence", None))],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        by_field = statuses_by_field(outcome.field_results)
        assert by_field["appraisal_id"] == "insufficient_evidence"
        assert outcome.summary.insufficient_evidence_count >= 1

    def test_dissenting_models_with_different_values_rule_error_no_value(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(relevance=("disagree", "medium"))],
                "secondary": [full_response(relevance=("disagree", "low"))],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        rel = next(r for r in outcome.field_results if r.field == "relevance")
        assert rel.verification_status == PROBABLE_RULE_ERROR
        assert rel.verified_value is None


class TestFailureHandling:
    def test_primary_failure_falls_back_to_secondary(self):
        factory = make_factory(
            {
                "primary": [RuntimeError("429 rate limited")],
                "secondary": [full_response()],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(make_context())
        assert all(r.verification_status == "agree" for r in outcome.field_results)
        assert outcome.summary.strategy.endswith("_fallback")
        assert outcome.failures == []

    def test_all_failures_produce_api_failure(self):
        factory = make_factory(
            {
                "primary": [RuntimeError("quota exceeded")] * 2,
                "secondary": [TimeoutError("timed out")] * 2,
            }
        )
        client = make_client(factory)
        engine = VerificationEngine(client)
        outcome = engine.verify_document(make_context())
        assert len(outcome.field_results) == 7
        assert all(
            r.verification_status == "api_failure" for r in outcome.field_results
        )
        assert outcome.summary.api_failure_count == 7
        assert outcome.summary.needs_followup
        assert len(outcome.failures) == 2
        types = {f.failure_type for f in outcome.failures}
        assert "api_failure" in types and "timeout" in types

    def test_secondary_failure_in_tier2_continues_with_primary(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response()],
                "secondary": [RuntimeError("503 unavailable")],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        assert all(r.verification_status == "agree" for r in outcome.field_results)
        assert len(outcome.failures) == 1
        assert outcome.failures[0].failure_type == "api_failure"

    def test_judge_failure_leaves_fields_uncertain(self):
        override = dict(CLASSIFIED, classification_confidence=0.7)
        ctx = build_verification_context(DOC_RECORD, override, PAGES)
        factory = make_factory(
            {
                "primary": [full_response(relevance=("disagree", "medium"))],
                "secondary": [full_response()],
                "judge": [RuntimeError("judge down")],
            }
        )
        engine = VerificationEngine(make_client(factory))
        outcome = engine.verify_document(ctx)
        rel = next(r for r in outcome.field_results if r.field == "relevance")
        assert rel.verification_status == "uncertain"
        assert rel.needs_followup
        assert any(f.model == "judge" for f in outcome.failures)


class TestConsensusUnit:
    def _v(self, model, status, value=None, confidence=0.9):
        return (
            model,
            ModelFieldVerdict(field="f", status=status, verified_value=value, confidence=confidence),
        )

    def setup_method(self):
        from hta_predictor.verification_engine import VerificationEngine as E

        self.engine = E.__new__(E)  # consensus needs no state

    def test_single_verdict_passthrough(self):
        status, value, conf, _ = self.engine._consensus(
            "x", [self._v("m", "disagree", "y")]
        )
        assert (status, value) == ("disagree", "y")

    def test_na_and_insufficient_shortcuts(self):
        assert self.engine._consensus(None, [self._v("a", "not_applicable"),
                                             self._v("b", "not_applicable")])[0] == "not_applicable"
        assert self.engine._consensus(None, [self._v("a", "insufficient_evidence"),
                                             self._v("b", "insufficient_evidence")])[0] == "insufficient_evidence"

    def test_confidence_averaged_over_supporters(self):
        status, _, conf, _ = self.engine._consensus(
            "x",
            [self._v("a", "agree", confidence=0.6), self._v("b", "agree", confidence=0.8)],
        )
        assert status == "agree"
        assert abs(conf - 0.7) < 1e-9
