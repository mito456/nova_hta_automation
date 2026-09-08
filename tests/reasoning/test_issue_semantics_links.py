"""NOVA hardening FIX 2.2 — driver / gap / restriction / action semantics and
the code-computed driver<->gap links that stop related pairs reading as
duplicates.
"""

from __future__ import annotations

from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.agent import ReasoningAgent
from hta_predictor.reasoning.output_normalisation import link_related_issues, normalise_reasoning_output
from hta_predictor.reasoning.schema import (
    ConfidenceLevel,
    Driver,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    Importance,
    IssueRelation,
    PreliminaryRecommendation,
    PrecedentComparison,
    ReasoningOutput,
    RecommendationCategory,
    SourceRef,
)
from hta_predictor.retrieval.lancedb_store import MockRetrievalStore
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.orchestrator import retrieve


def _out(neg, gaps):
    return ReasoningOutput(
        request_id="R",
        precedent_comparison=PrecedentComparison(closest_precedent_case_id="TA1", similarity_score=0.5),
        negative_drivers=neg,
        evidence_gaps=gaps,
        preliminary_recommendation=PreliminaryRecommendation(
            category=RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE,
            rationale="x", confidence=ConfidenceLevel.LOW,
        ),
        reasoning_narrative="n",
    )


def _drv(text, note=None):
    return Driver(driver=text, importance=Importance.HIGH, evidence_status=EvidenceStatus.MISSING,
                  rationale="r", sources=[SourceRef(note=note)] if note else [])


def _gap(text, note=None, action="A distinct action."):
    return EvidenceGap(gap=text, status=GapStatus.MISSING, importance=Importance.HIGH,
                       likely_impact="i", recommended_action=action,
                       sources=[SourceRef(note=note)] if note else [])


def test_shared_warning_code_links_as_same_issue():
    out = _out(
        [_drv("Long-term durability is uncertain", note="retrieval_warning: LIMITED_DURABILITY")],
        [_gap("Long-term durability is uncertain", note="retrieval_warning: LIMITED_DURABILITY")],
    )
    n = normalise_reasoning_output(out)
    assert len(n.issue_links) == 1
    assert n.issue_links[0].relation == IssueRelation.SAME_ISSUE
    # both entries still present — linked, not deleted
    assert n.negative_drivers and n.evidence_gaps


def test_subset_with_elaboration_links_as_related_not_duplicate():
    # the driver text is a subset of the (longer, elaborated) gap text: related,
    # not the same issue, and definitely not a duplicate to delete.
    out = _out(
        [_drv("Stopping rule is unclear")],
        [_gap("Stopping rule is unclear for non-responders and must be defined before submission")],
    )
    n = normalise_reasoning_output(out)
    rels = [l.relation for l in n.issue_links]
    assert rels == [IssueRelation.RELATED]
    assert n.negative_drivers and n.evidence_gaps  # both kept


def test_unrelated_driver_and_gap_are_not_linked():
    out = _out(
        [_drv("Cost-effectiveness is not validated")],
        [_gap("Specialist service pathway is undefined")],
    )
    n = normalise_reasoning_output(out)
    assert n.issue_links == []


def test_links_are_code_owned_and_survive_full_agent_run():
    case = {
        "case_id": "TA900", "asset_name": "P", "therapy_area": "obesity_weight_management",
        "recommendation_class": "recommended_with_restrictions",
        "restriction_labels": ["Stopping rule for non-response"], "source_quality": 0.9,
        "population_text": "Adults with obesity",
    }
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, MockRetrievalStore([case], []))
    ws3 = WS3Packet.model_validate(packet.model_dump(mode="json"))

    out = ReasoningAgent(use_mock=True).run(ws3)
    # LIMITED_DURABILITY is emitted as both a driver and a gap -> must be linked
    assert any(l.relation == IssueRelation.SAME_ISSUE for l in out.issue_links)
    linked_gaps = {l.gap for l in out.issue_links}
    assert "Long-term durability of treatment effect is uncertain" in linked_gaps


def test_link_helper_pure_function():
    links = link_related_issues(
        [_drv("icer not validated", note="retrieval_warning: UNVALIDATED_ICER")],
        [],
        [_gap("icer not validated", note="retrieval_warning: UNVALIDATED_ICER")],
    )
    assert len(links) == 1 and links[0].relation == IssueRelation.SAME_ISSUE
