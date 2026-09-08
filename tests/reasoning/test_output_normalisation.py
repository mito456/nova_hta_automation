"""NOVA hardening FIX 2.3 / 2.5 — output normalisation layer."""

from __future__ import annotations

from hta_predictor.reasoning.output_normalisation import (
    _jaccard,
    _same_statement,
    normalise_reasoning_output,
)
from hta_predictor.reasoning.schema import (
    ConfidenceLevel,
    Driver,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    Importance,
    PreliminaryRecommendation,
    PrecedentComparison,
    ReasoningOutput,
    RecommendationCategory,
    SourceRef,
)


def _output(**over) -> ReasoningOutput:
    base = dict(
        request_id="R1",
        precedent_comparison=PrecedentComparison(closest_precedent_case_id="TA1", similarity_score=0.7),
        positive_drivers=[],
        negative_drivers=[],
        evidence_gaps=[],
        suggested_restrictions=[],
        preliminary_recommendation=PreliminaryRecommendation(
            category=RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE,
            rationale="x",
            confidence=ConfidenceLevel.LOW,
        ),
        reasoning_narrative="n",
    )
    base.update(over)
    return ReasoningOutput(**base)


def _drv(text, imp=Importance.MEDIUM, note="n1"):
    return Driver(driver=text, importance=imp, evidence_status=EvidenceStatus.MISSING,
                  rationale="r", sources=[SourceRef(note=note)])


def _gap(text, action="Do the specific thing.", note="n1"):
    return EvidenceGap(gap=text, status=GapStatus.MISSING, importance=Importance.MEDIUM,
                       likely_impact="i", recommended_action=action, sources=[SourceRef(note=note)])


def test_exact_duplicate_drivers_are_removed_and_sources_merged():
    out = _output(negative_drivers=[
        _drv("Stopping rule is unclear", note="a"),
        _drv("  stopping   rule is unclear.  ", note="b"),  # same, punctuation/space/case
    ])
    n = normalise_reasoning_output(out)
    assert len(n.negative_drivers) == 1
    notes = {s.note for s in n.negative_drivers[0].sources}
    assert notes == {"a", "b"}  # provenance preserved via union


def test_near_duplicate_removed_but_related_kept():
    out = _output(
        negative_drivers=[_drv("Long-term durability evidence is limited")],
        evidence_gaps=[_gap("No long-term extension study beyond 2 years")],
    )
    n = normalise_reasoning_output(out)
    # different lists, genuinely related but not duplicates -> both survive
    assert len(n.negative_drivers) == 1
    assert len(n.evidence_gaps) == 1

    # but a true duplicate within a list collapses (case / punctuation only)
    out2 = _output(negative_drivers=[
        _drv("Stopping rule is unclear for this asset."),
        _drv("stopping rule is unclear for this asset"),
    ])
    n2 = normalise_reasoning_output(out2)
    assert len(n2.negative_drivers) == 1

    # a one-word difference stays BELOW the conservative threshold and is kept
    out3 = _output(negative_drivers=[
        _drv("The stopping rule is unclear for this asset"),
        _drv("Stopping rule is unclear for the modelled asset population"),
    ])
    n3 = normalise_reasoning_output(out3)
    assert len(n3.negative_drivers) == 2


def test_stronger_importance_wins_on_merge():
    out = _output(negative_drivers=[
        _drv("ICER not validated", imp=Importance.LOW),
        _drv("icer not validated", imp=Importance.HIGH),
    ])
    n = normalise_reasoning_output(out)
    assert len(n.negative_drivers) == 1
    assert n.negative_drivers[0].importance == Importance.HIGH


def test_identical_action_across_different_gaps_is_disambiguated():
    out = _output(evidence_gaps=[
        _gap("Durability is uncertain", action="Provide more evidence."),
        _gap("Comparator is missing", action="Provide more evidence."),
    ])
    n = normalise_reasoning_output(out)
    actions = [g.recommended_action for g in n.evidence_gaps]
    assert len(actions) == len(set(actions)), actions
    assert any("specific to: Comparator is missing" in a for a in actions)


def test_precedent_comparison_is_never_touched():
    pc = PrecedentComparison(closest_precedent_case_id="TA9", similarity_score=0.42,
                             historical_restrictions=["A", "B"])
    out = _output(precedent_comparison=pc, negative_drivers=[_drv("x"), _drv("x")])
    n = normalise_reasoning_output(out)
    assert n.precedent_comparison == pc


def test_no_false_positive_on_distinct_statements():
    a, b = "icer is not validated", "stopping rule is not defined"
    assert _jaccard(a, b) < 0.9
    assert not _same_statement(a, b)
