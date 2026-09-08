"""NOVA WS4 PART 7 / 8 / 9 — regulatory/framework reference numbers must not
become false "unsupported numeric claim" criticals, while genuine fabricated
evidence-dependent numbers are still caught, and severity is tiered.
"""

from __future__ import annotations

from hta_predictor.reasoning_verification.deterministic import (
    _extract_numbers,
    _strip_framework_refs,
    run_deterministic_checks,
)
from hta_predictor.reasoning_verification.verifier import _classify_issues
from hta_predictor.reasoning_verification import ReasoningVerifier
from hta_predictor.reasoning.schema import (
    ConfidenceLevel,
    Driver,
    EvidenceStatus,
    Importance,
    PreliminaryRecommendation,
    PrecedentComparison,
    ReasoningOutput,
    RecommendationCategory,
    SeverityModifierAssessment,
    SeverityModifierWeight,
    SourceRef,
)
from hta_predictor.reasoning.schema import EvidencePacket as WS3Packet
from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.reasoning_verification.schema import OverallStatus

PACKET = WS3Packet.model_validate({
    "request_id": "REQ-1",
    "asset": {"asset_name": "X", "mean_weight_loss": {"value": 20.5, "unit": "percent"}},
    "precedents": [{"rank": 1, "case_id": "TA875", "asset_name": "Sema",
                    "recommendation_class": "recommended_with_restrictions"}],
    "retrieved_evidence": [{"chunk_id": "c1", "case_id": "TA875", "text": "Generally well tolerated.",
                            "source": {"source_role": "committee"}, "driver_tags": []}],
    "retrieval_warnings": [],
})


def _reasoning(narrative, sev_rationale, drivers=None) -> ReasoningOutput:
    return ReasoningOutput(
        request_id="REQ-1",
        precedent_comparison=build_precedent_comparison(PACKET),
        positive_drivers=drivers or [],
        preliminary_recommendation=PreliminaryRecommendation(
            category=RecommendationCategory.MANAGED_ACCESS,
            rationale="Plausible pending an economic model.",
            confidence=ConfidenceLevel.MODERATE,
            severity_modifier=SeverityModifierAssessment(
                weight=SeverityModifierWeight.NOT_ASSESSED, rationale=sev_rationale
            ),
        ),
        reasoning_narrative=narrative,
    )


def test_strip_framework_refs_removes_manual_and_multiplier_tokens():
    txt = "In line with PMG36 6.3 a severity weight of 1.2x or 1.7x may apply; see TA875."
    stripped = _strip_framework_refs(txt)
    assert "6.3" not in stripped and "1.2x" not in stripped and "1.7x" not in stripped
    assert _extract_numbers(txt) == []


def test_framework_numbers_do_not_produce_untraceable_number_findings():
    r = _reasoning(
        narrative="Comparable to Tirzepatide; per PMG36 Chapter 6 the committee may weigh comparative cost (PMG36 6.3).",
        sev_rationale="Insufficient data to judge a 1.2x or 1.7x severity weight per PMG36 Chapter 6.",
    )
    checks, findings = run_deterministic_checks(PACKET, r)
    num = next(c for c in checks if c.name == "numeric_claims_traceable")
    assert num.passed, num.detail
    assert findings.number_issues == []


def test_genuine_fabricated_evidence_number_is_still_flagged():
    r = _reasoning(
        narrative="The asset is competitive.",
        sev_rationale="Not assessed.",
        drivers=[Driver(
            driver="Efficacy", importance=Importance.HIGH, evidence_status=EvidenceStatus.REPORTED,
            rationale="The pivotal trial reported 88% responder rate at 52 weeks.",
            sources=[SourceRef(note="asset profile field: mean_weight_loss")],
        )],
    )
    checks, findings = run_deterministic_checks(PACKET, r)
    num = next(c for c in checks if c.name == "numeric_claims_traceable")
    assert not num.passed
    assert any("88" in n for ni in findings.number_issues for n in ni.numbers)


def test_full_ws4_mock_run_has_no_false_criticals_for_framework_numbers():
    r = _reasoning(
        narrative="Per PMG36 Chapter 6 (PMG36 6.3) a committee may weigh comparative cost.",
        sev_rationale="No basis to judge a 1.2x or 1.7x weight.",
    )
    out = ReasoningVerifier(use_mock=True).verify(PACKET, r)
    assert out.critical_issues == []
    assert out.overall_status in (OverallStatus.VERIFIED, OverallStatus.NEEDS_REVISION)
    # WS3 recommendation is echoed, never rewritten by WS4
    assert out.reasoning_model_used == r.model_used


def test_classify_issues_tiers_prose_only_number_as_minor():
    from hta_predictor.reasoning_verification.schema import ClaimCheck, ClaimType, SupportLevel, CheckOrigin
    from hta_predictor.reasoning_verification.llm_verifier import LLMVerificationPayload

    prose = ClaimCheck(
        claim="reasoning_narrative (reasoning narrative) states number(s): 6.3",
        claim_type=ClaimType.NUMERICAL_CLAIM, support_level=SupportLevel.UNSUPPORTED,
        reason="det", origin=CheckOrigin.DETERMINISTIC,
    )
    crit, major, minor = _classify_issues(
        LLMVerificationPayload(claim_checks=[], overall_assessment="", critical_issues=[]),
        [prose], [], None,
    )
    assert crit == [] and major == []
    assert minor and "narrative" in minor[0].lower()
