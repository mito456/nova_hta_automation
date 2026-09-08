"""
Deterministic, rule-based stand-in for the LLM reasoning step.

Used only when ReasoningAgent(use_mock=True). It is intentionally
simple and non-LLM: it derives drivers/gaps/restrictions from
retrieval_warnings and the closest precedent so the example script and
tests can run end-to-end without a Gemini API key, while still producing
output shaped like a real LLM run for downstream (Workstream 4) testing.
"""

from __future__ import annotations

from hta_predictor.retrieval.warning_kinds import is_diagnostic_warning

from .issue_strategies import strategy_for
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

_HIST_TO_CATEGORY = {
    "recommended": RecommendationCategory.RECOMMENDED,
    "recommended_with_restrictions": RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS,
    "recommended_only_in_research_or_with_special_arrangements": (
        RecommendationCategory.RECOMMENDED_ONLY_IN_RESEARCH_OR_SPECIAL_ARRANGEMENTS
    ),
    "managed_access": RecommendationCategory.MANAGED_ACCESS,
    "not_recommended": RecommendationCategory.NOT_RECOMMENDED,
}


def _field_missing(asset, name: str) -> bool:
    value = getattr(asset, name, None)
    if isinstance(value, dict):
        return value.get("value") is None or value.get("status") in {"not_available", "missing", None}
    return getattr(value, "value", value) is None


def _derive_recommendation(pc, positive_drivers, negative_drivers, evidence_gaps, asset):
    """Deterministic offline preliminary recommendation.

    Anchored on the closest precedent's *actual* historical NICE outcome (now
    preserved end-to-end, FIX 1.3), then adjusted by the real evidence picture
    for this asset. Every branch is driven by a concrete input — no arbitrary
    heuristic, and the result genuinely varies with the inputs (FIX 1.4).
    """
    high_gaps = [g for g in evidence_gaps if g.importance == Importance.HIGH]
    n_high, n_gaps, n_pos = len(high_gaps), len(evidence_gaps), len(positive_drivers)
    hist = (pc.historical_recommendation_class or "").strip().lower()
    base = _HIST_TO_CATEGORY.get(hist)
    icer_missing = _field_missing(asset, "icer")

    if pc.closest_precedent_case_id is None or base is None:
        category = RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
        anchor = "No comparable precedent with a recorded outcome was retrieved"
    else:
        category = base
        anchor = f"Closest precedent {pc.closest_precedent_case_id} was '{hist}'"

    adjust = ""
    if category != RecommendationCategory.NOT_RECOMMENDED:
        if n_high >= 3:
            category = RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
            adjust = (
                f"; downgraded because {n_high} high-importance evidence gaps make the "
                "precedent unsafe to lean on"
            )
        elif category == RecommendationCategory.RECOMMENDED and n_high >= 1:
            category = RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS
            adjust = f"; tightened to restrictions given {n_high} high-importance gap(s)"
        elif (
            category == RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS
            and icer_missing
            and n_high >= 2
        ):
            category = RecommendationCategory.MANAGED_ACCESS
            adjust = (
                "; routed to managed access because cost-effectiveness is unquantified "
                "and multiple high-importance gaps remain"
            )

    if n_high == 0 and n_pos >= 2:
        confidence = ConfidenceLevel.MODERATE_TO_HIGH
    elif n_high <= 1:
        confidence = ConfidenceLevel.MODERATE
    elif n_high == 2:
        confidence = ConfidenceLevel.LOW_TO_MODERATE
    else:
        confidence = ConfidenceLevel.LOW

    rationale = (
        f"{anchor}. {n_pos} positive driver(s) against {n_gaps} evidence gap(s) "
        f"({n_high} high-importance){adjust}. Deterministic offline interpretation, "
        "not a statistically validated probability."
    )
    return category, confidence, rationale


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

    # --- negative drivers / evidence gaps: issue-aware, from retrieval warnings ---
    # Each warning is mapped through an issue-specific strategy (FIX 2.1). A
    # warning becomes a driver, a gap, or both ONLY where the semantics justify
    # it (FIX 2.2) — never mechanically both — and each gap carries its own
    # distinct recommended action (FIX 2.4).
    # Defensive: pipeline diagnostics are already routed away from
    # retrieval_warnings, but a malformed/legacy packet must still never turn a
    # diagnostic into an HTA finding (FIX 1.1).
    for w in packet.retrieval_warnings:
        code = getattr(w, "code", None) or getattr(w, "category", None)
        if is_diagnostic_warning(code, w.message):
            continue
        strat = strategy_for(code, w.message)
        note = SourceRef(note=f"retrieval_warning: {code}") if code else SourceRef(note=f"retrieval_warning: {w.message}")
        if strat.as_driver:
            negative_drivers.append(
                Driver(
                    driver=strat.label,
                    importance=strat.importance,
                    evidence_status=EvidenceStatus.MISSING,
                    rationale=strat.likely_impact,
                    sources=[note],
                )
            )
        if strat.as_gap:
            evidence_gaps.append(
                EvidenceGap(
                    gap=strat.label,
                    status=strat.gap_status,
                    importance=strat.importance,
                    likely_impact=strat.likely_impact,
                    recommended_action=strat.recommended_action,
                    sources=[note],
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

    category, confidence, rec_rationale = _derive_recommendation(
        precedent_comparison, positive_drivers, negative_drivers, evidence_gaps, asset
    )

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
        rationale=rec_rationale,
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
