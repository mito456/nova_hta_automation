"""Deterministic WS3 outcome-calibration guard (NOVA WS3 PART 2 / PART 3).

Runs in ``ReasoningAgent.run`` for BOTH the live and mock paths, *after*
``normalise_reasoning_output`` and *before* the output leaves WS3. It is a
self-consistency step on WS3's own output — not a second opinion, and nothing
here is WS4's job (WS4 never changes the category; see PART 10).

Two responsibilities:

1. Guarantee a ``domain_assessment`` and ``decision_rationale`` exist. The live
   prompt asks for them; if the model omits one, a conservative version is
   derived from the drivers/gaps so downstream consumers always have the field.

2. Re-check ONE thing: if the LLM chose ``uncertain_insufficient_evidence`` but
   its *own* ``domain_assessment`` records no decision-critical blocker, the
   category is inconsistent with the model's own reading of the evidence. In
   that narrow case the category is re-mapped to the least-favourable class that
   IS consistent with those ratings (never ``recommended``; a downgrade of an
   already-favourable class never happens here). Every adjustment is recorded in
   ``calibration_notes`` and appended to the recommendation rationale — it is
   visible, not silent.

"Evidence incompleteness ≠ uncertain/insufficient." A missing ICER, incomplete
long-term data, an undefined stopping rule, unknown implementation detail or a
only-partially-similar precedent are explicitly NOT blockers on their own.
"""

from __future__ import annotations

from .schema import (
    ClinicalEffectivenessRating,
    ConfidenceLevel,
    DecisionRationale,
    DomainAssessment,
    DurabilityRating,
    EconomicRating,
    EvidenceStatus,
    ImplementationRating,
    Importance,
    ReasoningOutput,
    RecommendationCategory,
    SafetyRating,
)

_UIE = RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE


# ---------------------------------------------------------------------------
# Decision-critical blocker test — the only reason UIE is legitimate
# ---------------------------------------------------------------------------

def decision_critical_blocker(da: DomainAssessment) -> str | None:
    """Return a human-readable blocker reason, or ``None`` if the evidence is
    assessable. Mirrors the rule stated in the WS3 prompt."""
    if da.clinical_effectiveness == ClinicalEffectivenessRating.INSUFFICIENT:
        return "clinical effectiveness cannot be meaningfully assessed"
    if da.safety in (SafetyRating.INSUFFICIENT, SafetyRating.CONCERNING):
        return (
            "core safety evidence is absent or materially unresolved"
            if da.safety == SafetyRating.INSUFFICIENT
            else "a material safety concern is unresolved"
        )
    # multiple core domains insufficient/absent at once
    insufficient = [
        name
        for name, hit in (
            ("clinical effectiveness", da.clinical_effectiveness == ClinicalEffectivenessRating.INSUFFICIENT),
            ("safety", da.safety == SafetyRating.INSUFFICIENT),
            ("economic", da.economic == EconomicRating.MISSING),
            ("durability", da.durability == DurabilityRating.INSUFFICIENT),
            ("implementation", da.implementation == ImplementationRating.PROBLEMATIC),
        )
        if hit
    ]
    if len(insufficient) >= 2:
        return "multiple core assessment domains are insufficient simultaneously (" + ", ".join(insufficient) + ")"
    return None


# ---------------------------------------------------------------------------
# Fallbacks when the LLM omitted a structured field
# ---------------------------------------------------------------------------

_MISSING_STATUSES = {EvidenceStatus.MISSING, EvidenceStatus.NOT_AVAILABLE}


def _kw(text: str, *needles: str) -> bool:
    t = (text or "").lower()
    return any(n in t for n in needles)


def derive_domain_assessment(output: ReasoningOutput) -> DomainAssessment:
    """Conservative ``DomainAssessment`` from drivers/gaps when the model gave
    none. Deliberately cautious: it never invents a blocker, and it never rates
    a domain better than the driver/gap picture supports."""
    pos = list(output.positive_drivers)
    gaps = list(output.evidence_gaps)
    neg = list(output.negative_drivers)

    def gap_hits(*kw: str) -> list:
        return [g for g in gaps if _kw(f"{g.gap} {g.likely_impact}", *kw)]

    def pos_hits(*kw: str) -> list:
        return [d for d in pos if _kw(f"{d.driver} {d.rationale}", *kw)]

    # clinical effectiveness
    clin_pos = pos_hits("weight loss", "weight-loss", "efficacy", "clinical", "response")
    clin_gap = [g for g in gap_hits("efficacy", "clinical", "weight loss", "response") if g.importance == Importance.HIGH]
    if clin_pos and not clin_gap:
        clinical = ClinicalEffectivenessRating.POSITIVE
    elif clin_pos:
        clinical = ClinicalEffectivenessRating.MIXED
    elif clin_gap:
        clinical = ClinicalEffectivenessRating.INSUFFICIENT
    else:
        clinical = ClinicalEffectivenessRating.MIXED

    # safety
    safety_gap = gap_hits("safety", "adverse", "tolerab")
    safety_neg = [d for d in neg if _kw(f"{d.driver} {d.rationale}", "safety", "adverse", "tolerab")]
    if safety_neg:
        safety = SafetyRating.CONCERNING
    elif safety_gap:
        safety = SafetyRating.UNCERTAIN
    else:
        safety = SafetyRating.ACCEPTABLE

    # economic
    econ_gap = gap_hits("icer", "cost-effective", "cost effective", "economic", "price", "qaly")
    if econ_gap:
        economic = EconomicRating.MISSING if any(g.status.value == "missing" for g in econ_gap) else EconomicRating.UNCERTAIN
    else:
        economic = EconomicRating.UNCERTAIN

    # durability
    dur_gap = gap_hits("durab", "regain", "long-term", "long term", "maintenance", "follow-up")
    durability = DurabilityRating.UNCERTAIN if dur_gap else DurabilityRating.SUPPORTIVE

    # implementation
    impl_gap = gap_hits("service", "specialist", "stopping rule", "implementation", "pathway", "prescrib", "tier 3")
    implementation = ImplementationRating.UNCERTAIN if impl_gap else ImplementationRating.FEASIBLE

    return DomainAssessment(
        clinical_effectiveness=clinical,
        safety=safety,
        economic=economic,
        durability=durability,
        implementation=implementation,
        rationale="Derived deterministically from the drivers and evidence gaps (LLM omitted an explicit domain assessment).",
    )


def derive_decision_rationale(output: ReasoningOutput) -> DecisionRationale:
    pos = output.positive_drivers
    gaps = list(output.evidence_gaps)
    strongest = next((d.driver for d in pos if d.importance == Importance.HIGH), None) or (
        pos[0].driver if pos else "No clearly established positive driver was identified"
    )
    high_gaps = [g.gap for g in gaps if g.importance == Importance.HIGH] or [g.gap for g in gaps]
    limiting = "; ".join(high_gaps[:2]) if high_gaps else "No material limiting gap was identified"
    return DecisionRationale(
        why_this_outcome=f"Strongest supportive evidence: {strongest}.",
        what_prevents_stronger=f"Limiting evidence: {limiting}.",
        why_not_other_outcomes=(
            "Derived summary: a more favourable class would need the limiting gaps above resolved; "
            "uncertain_insufficient_evidence is not used unless a decision-critical domain is unassessable."
        ),
    )


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------

def _remap_unblocked_uie(da: DomainAssessment) -> RecommendationCategory:
    """Least-favourable category consistent with an *unblocked* domain read.

    Never returns ``recommended`` (that needs an affirmative economic case the
    calibration layer cannot assert) and never returns ``uncertain_insufficient_evidence``.
    """
    if da.economic == EconomicRating.UNFAVOURABLE:
        return RecommendationCategory.NOT_RECOMMENDED
    if da.economic == EconomicRating.MISSING:
        # assessable, plausibly cost-effective pending data -> managed access
        return RecommendationCategory.MANAGED_ACCESS
    if da.economic == EconomicRating.SUPPORTIVE and da.clinical_effectiveness in (
        ClinicalEffectivenessRating.POSITIVE,
        ClinicalEffectivenessRating.MIXED,
    ):
        return RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS
    # economic uncertain, but the evidence base IS assessable
    return RecommendationCategory.MANAGED_ACCESS


def apply_outcome_calibration(output: ReasoningOutput, *, enable_remap: bool = True) -> ReasoningOutput:
    """Return a calibrated copy of ``output`` (see module docstring).

    ``enable_remap`` gates only the category re-mapping. It is ``False`` for the
    offline/mock path (whose recommendation logic is already calibrated in
    ``mock._derive_recommendation`` and must not be altered — PART 12); the
    structured ``domain_assessment`` / ``decision_rationale`` are still
    back-filled so downstream consumers are consistent across paths."""
    notes = list(output.calibration_notes)

    da = output.domain_assessment or derive_domain_assessment(output)
    dr = output.decision_rationale or derive_decision_rationale(output)

    rec = output.preliminary_recommendation
    category = rec.category
    rationale = rec.rationale
    confidence = rec.confidence

    if enable_remap and category == _UIE:
        blocker = decision_critical_blocker(da)
        if blocker is None:
            new_category = _remap_unblocked_uie(da)
            note = (
                f"Reclassified from uncertain_insufficient_evidence to {new_category.value}: "
                f"the domain assessment records no decision-critical blocker "
                f"(clinical={da.clinical_effectiveness.value}, safety={da.safety.value}, "
                f"economic={da.economic.value}, durability={da.durability.value}, "
                f"implementation={da.implementation.value}). Missing ICER / incomplete long-term "
                f"data / undefined stopping rule are treated as resolvable gaps, not blockers."
            )
            notes.append(note)
            category = new_category
            rationale = f"{rationale.rstrip('. ')}. [WS3 calibration: {note}]"
            # keep confidence conservative after a calibration move
            if confidence in (ConfidenceLevel.MODERATE_TO_HIGH, ConfidenceLevel.HIGH):
                confidence = ConfidenceLevel.MODERATE
        else:
            notes.append(f"uncertain_insufficient_evidence retained — decision-critical blocker: {blocker}.")

    new_rec = rec.model_copy(update={"category": category, "rationale": rationale, "confidence": confidence})
    return output.model_copy(
        update={
            "preliminary_recommendation": new_rec,
            "domain_assessment": da,
            "decision_rationale": dr,
            "calibration_notes": notes,
        }
    )
