"""NOVA hardening FIX 4.1-4.5 — WS4 content-quality checks: duplication,
driver/gap overlap, generic actions, unsupported restrictions, claim support.
Existing structural/integrity checks are preserved (asserted in
test_ws4_deterministic.py).
"""

from __future__ import annotations

from hta_predictor.reasoning_verification.deterministic import run_deterministic_checks
from hta_predictor.reasoning.schema import (
    ConfidenceLevel,
    Driver,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    Importance,
    IssueLink,
    IssueRelation,
    PreliminaryRecommendation,
    PrecedentComparison,
    ReasoningOutput,
    RecommendationCategory,
    SourceRef,
    SuggestedRestriction,
)
from hta_predictor.reasoning.schema import EvidencePacket as WS3Packet


def _check(checks, name):
    return next(c for c in checks if c.name == name)


def _reasoning(**over) -> ReasoningOutput:
    base = dict(
        request_id="REQ-001",
        precedent_comparison=PrecedentComparison(closest_precedent_case_id=None, similarity_score=None),
        preliminary_recommendation=PreliminaryRecommendation(
            category=RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE,
            rationale="x", confidence=ConfidenceLevel.LOW,
        ),
        reasoning_narrative="narrative",
    )
    base.update(over)
    return ReasoningOutput(**base)


def _drv(t, note=None):
    return Driver(driver=t, importance=Importance.HIGH, evidence_status=EvidenceStatus.MISSING,
                  rationale="r", sources=[SourceRef(note=note)] if note else [])


def _gap(t, action="A specific, detailed corrective action for this gap.", note=None):
    return EvidenceGap(gap=t, status=GapStatus.MISSING, importance=Importance.HIGH,
                       likely_impact="i", recommended_action=action,
                       sources=[SourceRef(note=note)] if note else [])


PACKET = WS3Packet.model_validate({
    "request_id": "REQ-001",
    "asset": {"asset_name": "X"},
    "precedents": [{
        "rank": 1, "case_id": "TA875", "asset_name": "Semaglutide",
        "recommendation_class": "recommended_with_restrictions",
        "historical_restrictions": ["Specialist weight-management service", "Defined treatment duration"],
    }],
    "retrieved_evidence": [],
    "retrieval_warnings": [{"code": "UNVALIDATED_ICER", "message": "ICER not validated", "severity": "high"}],
})


def test_duplicate_driver_and_gap_and_action_are_flagged():
    r = _reasoning(
        negative_drivers=[_drv("Stopping rule is unclear"), _drv("stopping rule is unclear.")],
        evidence_gaps=[
            _gap("Durability is uncertain", action="Provide more evidence."),
            _gap("Comparator data missing", action="Provide more evidence."),
        ],
    )
    checks, _ = run_deterministic_checks(PACKET, r)
    assert _check(checks, "no_duplicate_drivers").passed is False
    assert _check(checks, "no_duplicate_recommended_actions").passed is False
    assert _check(checks, "recommended_actions_are_specific").passed is False


def test_driver_gap_overlap_needs_an_issue_link():
    text = "Cost-effectiveness is not independently validated"
    # overlap present but NOT declared -> flagged
    r1 = _reasoning(negative_drivers=[_drv(text)], evidence_gaps=[_gap(text)])
    checks1, _ = run_deterministic_checks(PACKET, r1)
    assert _check(checks1, "driver_gap_overlap_declared").passed is False

    # same content, declared via issue_links -> not flagged
    r2 = _reasoning(
        negative_drivers=[_drv(text)], evidence_gaps=[_gap(text)],
        issue_links=[IssueLink(driver=text, gap=text, relation=IssueRelation.SAME_ISSUE)],
    )
    checks2, _ = run_deterministic_checks(PACKET, r2)
    assert _check(checks2, "driver_gap_overlap_declared").passed is True


def test_unsupported_restriction_is_flagged_but_precedent_backed_one_is_not():
    r = _reasoning(suggested_restrictions=[
        SuggestedRestriction(
            restriction="Specialist weight-management service",
            historical_basis="Applied in TA875", inference_status=__import__(
                "hta_predictor.reasoning.schema", fromlist=["InferenceStatus"]
            ).InferenceStatus.PATTERN_INFERRED,
            sources=[SourceRef(case_id="TA875")],
        ),
        SuggestedRestriction(
            restriction="Mandatory genetic screening before initiation",
            historical_basis="none on record", inference_status=__import__(
                "hta_predictor.reasoning.schema", fromlist=["InferenceStatus"]
            ).InferenceStatus.SPECULATIVE,
            sources=[],
        ),
    ])
    checks, _ = run_deterministic_checks(PACKET, r)
    c = _check(checks, "restrictions_supported")
    assert c.passed is False
    assert c.offending_items == ["Mandatory genetic screening before initiation"]


def test_claim_evidence_support_tally_is_reported():
    r = _reasoning(
        negative_drivers=[_drv("ICER not validated", note="retrieval_warning: UNVALIDATED_ICER")],
        evidence_gaps=[_gap("ICER not validated", note="retrieval_warning: UNVALIDATED_ICER")],
    )
    checks, _ = run_deterministic_checks(PACKET, r)
    c = _check(checks, "claim_evidence_support")
    assert "SUPPORTED=" in c.detail
    assert "not clinical validation" in c.detail
    assert c.passed is True  # both cite a resolvable warning code


def test_existing_structural_checks_still_present():
    r = _reasoning()
    checks, _ = run_deterministic_checks(PACKET, r)
    names = {c.name for c in checks}
    for required in (
        "cited_sources_resolve", "numeric_claims_traceable",
        "precedent_comparison_consistent", "required_fields_present",
    ):
        assert required in names
