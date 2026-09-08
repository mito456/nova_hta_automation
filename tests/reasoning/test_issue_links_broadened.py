"""NOVA WS3 PART 6 — one underlying issue surfacing as a driver + a gap + an
action must read as ONE issue. The audited Live run produced issue_links=[]
because the driver and gap used different wording and different citations; the
broadened matcher links them via shared asset-field references and topical
clusters.
"""

from __future__ import annotations

from hta_predictor.reasoning.output_normalisation import link_related_issues
from hta_predictor.reasoning.schema import (
    Driver,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    Importance,
    IssueRelation,
    SourceRef,
)


def _drv(text, rationale="", note=None, chunk=None, case=None):
    return Driver(
        driver=text, importance=Importance.HIGH, evidence_status=EvidenceStatus.ASSUMED,
        rationale=rationale,
        sources=[SourceRef(note=note, chunk_id=chunk, case_id=case)] if (note or chunk or case) else [],
    )


def _gap(text, impact="", action="do x", note=None, chunk=None, case=None):
    return EvidenceGap(
        gap=text, status=GapStatus.MISSING, importance=Importance.HIGH,
        likely_impact=impact, recommended_action=action,
        sources=[SourceRef(note=note, chunk_id=chunk, case_id=case)] if (note or chunk or case) else [],
    )


def test_shared_asset_field_reference_links_as_same_issue():
    d = _drv("Cost-effectiveness cannot yet be established",
             rationale="No price on record.", note="asset profile fields: annual_price, icer")
    g = _gap("Validated economic analysis / ICER unavailable",
             impact="Committee cannot judge value for money.",
             note="asset profile fields: icer, annual_price")
    links = link_related_issues([d], [], [g])
    assert links and links[0].relation == IssueRelation.SAME_ISSUE


def test_topical_cluster_plus_shared_source_links_as_related():
    d = _drv("Unestablished treatment duration",
             rationale="Impacts cost-effectiveness modelling.", chunk="c-econ", case="TA664")
    g = _gap("Missing stopping rule for non-response",
             impact="Increases economic uncertainty in the model.", chunk="c-econ", case="TA664")
    links = link_related_issues([d], [], [g])
    assert links
    assert links[0].relation in (IssueRelation.RELATED, IssueRelation.SAME_ISSUE)


def test_unrelated_driver_and_gap_are_not_linked():
    d = _drv("Strong reported weight-loss efficacy", rationale="20% at 68 weeks")
    g = _gap("Specialist service delivery model is unclear", impact="Implementation feasibility unknown")
    assert link_related_issues([d], [], [g]) == []
