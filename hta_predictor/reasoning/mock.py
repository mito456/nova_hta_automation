"""
Deterministic, rule-based stand-in for the LLM reasoning step.

Used only when ReasoningAgent(use_mock=True). It is intentionally
simple and non-LLM: it derives drivers/gaps/restrictions from
retrieval_warnings and the closest precedent so the example script and
tests can run end-to-end without a Gemini API key, while still producing
output shaped like a real LLM run for downstream (Workstream 4) testing.
"""

from __future__ import annotations

from .llm_agent import LLMReasoningPayload
from .schema import (
    ConfidenceLevel,
    Driver,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    Importance,
    InferenceStatus,
    PreliminaryRecommendation,
    RecommendationCategory,
    SeverityModifierAssessment,
    SeverityModifierWeight,
    SourceRef,
    SuggestedRestriction,
)
from .schema import EvidencePacket, PrecedentComparison

_WARNING_TO_GAP_STATUS = {
    "high": GapStatus.MISSING,
    "medium": GapStatus.WEAK,
    "low": GapStatus.WEAK,
}
_WARNING_TO_IMPORTANCE = {
    "high": Importance.HIGH,
    "medium": Importance.MEDIUM,
    "low": Importance.LOW,
}


def mock_reasoning_payload(
    packet: EvidencePacket, precedent_comparison: PrecedentComparison
) -> LLMReasoningPayload:
    asset = packet.asset

    positive_drivers: list[Driver] = []
    negative_drivers: list[Driver] = []
    evidence_gaps: list[EvidenceGap] = []
    suggested_restrictions: list[SuggestedRestriction] = []

    # --- positive drivers: reported, present fields ---
    mwl = asset.mean_weight_loss
    if isinstance(mwl, dict) and mwl.get("value") is not None:
        positive_drivers.append(
            Driver(
                driver="Reported weight-loss efficacy",
                importance=Importance.HIGH,
                evidence_status=EvidenceStatus.REPORTED,
                rationale=(
                    f"Company-reported mean weight loss of {mwl.get('value')}{mwl.get('unit', '')} "
                    f"at {mwl.get('timepoint', 'an unspecified timepoint')}."
                ),
                sources=[SourceRef(note="asset profile field: mean_weight_loss")],
            )
        )

    if asset.specialist_service_requirement:
        positive_drivers.append(
            Driver(
                driver="Plausible specialist-service pathway proposed",
                importance=Importance.MEDIUM,
                evidence_status=EvidenceStatus.ASSUMED,
                rationale="Company has proposed delivery via a specialist weight-management service, mirroring accepted precedent pathways.",
                sources=[SourceRef(note="asset profile field: specialist_service_requirement")],
            )
        )

    # --- negative drivers: derived from retrieval warnings ---
    for w in packet.retrieval_warnings:
        negative_drivers.append(
            Driver(
                driver=w.message,
                importance=_WARNING_TO_IMPORTANCE.get(w.severity, Importance.MEDIUM),
                evidence_status=EvidenceStatus.MISSING,
                rationale=f"Retrieval layer flagged this gap ({w.code}) as a warning of severity '{w.severity}'.",
                sources=[SourceRef(note=f"retrieval_warning: {w.code}")],
            )
        )
        evidence_gaps.append(
            EvidenceGap(
                gap=w.message,
                status=_WARNING_TO_GAP_STATUS.get(w.severity, GapStatus.WEAK),
                importance=_WARNING_TO_IMPORTANCE.get(w.severity, Importance.MEDIUM),
                likely_impact="May increase uncertainty in the committee's cost-effectiveness judgement, as seen in comparable precedents.",
                recommended_action="Commission or supply the missing evidence before submission.",
                sources=[SourceRef(note=f"retrieval_warning: {w.code}")],
            )
        )

    icer = asset.icer
    if isinstance(icer, dict) and icer.get("status") == "not_available":
        negative_drivers.append(
            Driver(
                driver="No independently validated ICER available",
                importance=Importance.HIGH,
                evidence_status=EvidenceStatus.NOT_AVAILABLE,
                rationale="Without a validated ICER, cost-effectiveness cannot yet be assessed against the NICE threshold.",
                sources=[SourceRef(note="asset profile field: icer")],
            )
        )

    # --- suggested restrictions: from closest precedent's historical_restrictions ---
    for r in precedent_comparison.historical_restrictions:
        suggested_restrictions.append(
            SuggestedRestriction(
                restriction=r,
                historical_basis=f"Applied in {precedent_comparison.closest_precedent_case_id}",
                inference_status=InferenceStatus.PATTERN_INFERRED,
                sources=[SourceRef(case_id=precedent_comparison.closest_precedent_case_id)],
            )
        )

    category = (
        RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS
        if suggested_restrictions
        else RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
    )
    confidence = ConfidenceLevel.LOW_TO_MODERATE if evidence_gaps else ConfidenceLevel.MODERATE

    # --- severity modifier (PMG36 Ch.6) ---
    # The mock has no condition-severity / QALY-shortfall data to reason from,
    # so it always reports NOT_ASSESSED rather than guessing a weight. A real
    # LLM run should attempt a qualitative judgement per PMG36_ALIGNMENT_RULES.
    severity_modifier = SeverityModifierAssessment(
        weight=SeverityModifierWeight.NOT_ASSESSED,
        rationale=(
            "Mock reasoning path has no condition-severity or QALY-shortfall signal "
            "in the packet to judge a severity modifier; a real LLM run should assess "
            "this qualitatively per PMG36 Chapter 6."
        ),
    )

    recommendation = PreliminaryRecommendation(
        category=category,
        rationale=(
            f"Closest precedent {precedent_comparison.closest_precedent_case_id} was "
            f"'{category.value}'. Positive drivers ({len(positive_drivers)}) are offset by "
            f"open evidence gaps ({len(evidence_gaps)}), so restrictions mirroring precedent "
            "are suggested pending verification."
        ),
        confidence=confidence,
        severity_modifier=severity_modifier,
    )

    narrative = (
        f"The asset shows {len(positive_drivers)} positive driver(s) against "
        f"{len(negative_drivers)} negative driver(s)/gap(s), most closely resembling "
        f"{precedent_comparison.closest_precedent_case_id} "
        f"(similarity {precedent_comparison.similarity_score}). "
        "Suggested restrictions mirror that precedent's historical restrictions. "
        "This is a mock, rule-based interpretation for offline testing, not an LLM output."
    )

    return LLMReasoningPayload(
        positive_drivers=positive_drivers,
        negative_drivers=negative_drivers,
        evidence_gaps=evidence_gaps,
        suggested_restrictions=suggested_restrictions,
        preliminary_recommendation=recommendation,
        reasoning_narrative=narrative,
    )
