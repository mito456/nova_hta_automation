"""NOVA WS3 PART 4 — a restriction category must not be silently promoted to a
specific operative/numeric threshold no retrieved evidence carries."""

from __future__ import annotations

from hta_predictor.reasoning.output_normalisation import ground_restrictions, normalise_reasoning_output
from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.schema import (
    ConfidenceLevel,
    InferenceStatus,
    PreliminaryRecommendation,
    PrecedentComparison,
    ReasoningOutput,
    RecommendationCategory,
    SourceRef,
    SuggestedRestriction,
)

PACKET = WS3Packet.model_validate({
    "request_id": "REQ-1",
    "asset": {"asset_name": "X", "bmi_threshold": {"value": 30, "unit": "kg/m2"}},
    "precedents": [{
        "rank": 1, "case_id": "TA875", "asset_name": "Sema",
        "recommendation_class": "recommended_with_restrictions",
        "historical_restrictions": ["Stopping rule for non-response", "BMI floor threshold"],
    }],
    "retrieved_evidence": [{
        "chunk_id": "c1", "case_id": "TA494",
        "text": "Discontinue at 16 weeks if less than 5% of initial body weight is lost.",
        "source": {"source_role": "committee"},
        "driver_tags": ["treatment_duration"],
    }],
    "retrieval_warnings": [],
})


def _restr(text, status, basis="Applied in TA875", case_id="TA875"):
    return SuggestedRestriction(
        restriction=text, historical_basis=basis, inference_status=status,
        sources=[SourceRef(case_id=case_id)],
    )


def test_ungrounded_threshold_downgrades_directly_precedented():
    r = _restr("BMI floor threshold >= 42 kg/m2", InferenceStatus.DIRECTLY_PRECEDENTED)
    out, changed = ground_restrictions([r], PACKET)
    assert changed == ["BMI floor threshold >= 42 kg/m2"]
    assert out[0].inference_status == InferenceStatus.PATTERN_INFERRED
    assert "not directly evidenced" in out[0].historical_basis


def test_threshold_present_in_evidence_is_kept():
    # 16 and 5 both appear verbatim in the retrieved chunk
    r = _restr("Discontinue if <5% weight loss at 16 weeks", InferenceStatus.DIRECTLY_PRECEDENTED)
    out, changed = ground_restrictions([r], PACKET)
    assert changed == []
    assert out[0].inference_status == InferenceStatus.DIRECTLY_PRECEDENTED


def test_restriction_without_numbers_is_untouched():
    r = _restr("Prescribing restricted to specialist services", InferenceStatus.DIRECTLY_PRECEDENTED)
    out, changed = ground_restrictions([r], PACKET)
    assert changed == []
    assert out[0].inference_status == InferenceStatus.DIRECTLY_PRECEDENTED


def test_pattern_inferred_with_ungrounded_number_is_left_as_is():
    r = _restr("Stopping rule: <7% at 20 weeks", InferenceStatus.PATTERN_INFERRED)
    out, changed = ground_restrictions([r], PACKET)
    assert changed == []  # only 'directly_precedented' over-claims are corrected


def test_normalise_records_a_calibration_note_for_grounding():
    r = _restr("BMI floor threshold >= 42 kg/m2", InferenceStatus.DIRECTLY_PRECEDENTED)
    out = ReasoningOutput(
        request_id="REQ-1",
        precedent_comparison=PrecedentComparison(closest_precedent_case_id="TA875", similarity_score=0.5),
        suggested_restrictions=[r],
        preliminary_recommendation=PreliminaryRecommendation(
            category=RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS,
            rationale="x", confidence=ConfidenceLevel.MODERATE,
        ),
        reasoning_narrative="n",
    )
    norm = normalise_reasoning_output(out, PACKET)
    assert any("downgraded to pattern_inferred" in n for n in norm.calibration_notes)
    assert norm.suggested_restrictions[0].inference_status == InferenceStatus.PATTERN_INFERRED
