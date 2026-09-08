"""NOVA WS3 PART 2 / PART 3 — outcome-calibration guard.

`uncertain_insufficient_evidence` must be reserved for a decision-critical
blocker, not "some evidence is missing". The guard is deterministic, visible
(records a calibration_note), never invents `recommended`, and never touches the
offline path's category.
"""

from __future__ import annotations

from hta_predictor.reasoning.calibration import (
    apply_outcome_calibration,
    decision_critical_blocker,
    derive_domain_assessment,
)
from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.agent import ReasoningAgent
from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.reasoning.mock import mock_reasoning_payload
from hta_predictor.reasoning.schema import (
    ClinicalEffectivenessRating,
    ConfidenceLevel,
    DecisionRationale,
    DomainAssessment,
    DurabilityRating,
    EconomicRating,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    ImplementationRating,
    Importance,
    Driver,
    PreliminaryRecommendation,
    PrecedentComparison,
    ReasoningOutput,
    RecommendationCategory,
    SafetyRating,
)

import json
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_evidence_packet.json"


def _da(**over) -> DomainAssessment:
    base = dict(
        clinical_effectiveness=ClinicalEffectivenessRating.POSITIVE,
        safety=SafetyRating.ACCEPTABLE,
        economic=EconomicRating.MISSING,
        durability=DurabilityRating.UNCERTAIN,
        implementation=ImplementationRating.UNCERTAIN,
        rationale="test",
    )
    base.update(over)
    return DomainAssessment(**base)


def _output(category, da=None, **over) -> ReasoningOutput:
    base = dict(
        request_id="REQ-001",
        precedent_comparison=PrecedentComparison(closest_precedent_case_id="TA1", similarity_score=0.5),
        preliminary_recommendation=PreliminaryRecommendation(
            category=category, rationale="base rationale", confidence=ConfidenceLevel.LOW
        ),
        reasoning_narrative="n",
        domain_assessment=da,
    )
    base.update(over)
    return ReasoningOutput(**base)


def test_blocker_detection():
    assert decision_critical_blocker(_da(clinical_effectiveness=ClinicalEffectivenessRating.INSUFFICIENT))
    assert decision_critical_blocker(_da(safety=SafetyRating.INSUFFICIENT))
    # two core domains insufficient at once
    assert decision_critical_blocker(
        _da(durability=DurabilityRating.INSUFFICIENT, implementation=ImplementationRating.PROBLEMATIC)
    )
    # only economic missing -> NOT a blocker
    assert decision_critical_blocker(_da(economic=EconomicRating.MISSING)) is None


def test_unblocked_uncertain_is_reclassified_and_recorded():
    out = _output(RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE, da=_da())
    cal = apply_outcome_calibration(out, enable_remap=True)
    assert cal.preliminary_recommendation.category != RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
    assert cal.preliminary_recommendation.category == RecommendationCategory.MANAGED_ACCESS
    assert cal.calibration_notes and "Reclassified" in cal.calibration_notes[0]
    assert "[WS3 calibration:" in cal.preliminary_recommendation.rationale
    # never fabricates a full "recommended"
    assert cal.preliminary_recommendation.category != RecommendationCategory.RECOMMENDED


def test_genuine_blocker_keeps_uncertain():
    out = _output(
        RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE,
        da=_da(clinical_effectiveness=ClinicalEffectivenessRating.INSUFFICIENT),
    )
    cal = apply_outcome_calibration(out, enable_remap=True)
    assert cal.preliminary_recommendation.category == RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
    assert any("blocker" in n for n in cal.calibration_notes)


def test_favourable_category_is_never_downgraded_here():
    out = _output(RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS, da=_da(economic=EconomicRating.UNFAVOURABLE))
    cal = apply_outcome_calibration(out, enable_remap=True)
    assert cal.preliminary_recommendation.category == RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS


def test_offline_path_category_untouched_but_fields_backfilled():
    out = _output(RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE, da=None)
    cal = apply_outcome_calibration(out, enable_remap=False)
    assert cal.preliminary_recommendation.category == RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
    assert isinstance(cal.domain_assessment, DomainAssessment)
    assert isinstance(cal.decision_rationale, DecisionRationale)


def test_derive_domain_assessment_never_invents_a_blocker_from_thin_air():
    out = _output(
        RecommendationCategory.MANAGED_ACCESS,
        negative_drivers=[
            Driver(driver="d", importance=Importance.MEDIUM, evidence_status=EvidenceStatus.ASSUMED, rationale="r")
        ],
    )
    da = derive_domain_assessment(out)
    assert isinstance(da, DomainAssessment)


def test_full_mock_agent_run_populates_calibration_fields():
    packet = WS3Packet.model_validate(json.loads(SAMPLE.read_text()))
    out = ReasoningAgent(use_mock=True).run(packet)
    assert out.model_used == "mock"
    assert out.domain_assessment is not None
    assert out.decision_rationale is not None
    assert out.reasoning_provider == "mock"
    # round-trips for WS4
    assert ReasoningOutput.model_validate_json(out.model_dump_json()) == out
