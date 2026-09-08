"""NOVA hardening FIX 2.1 / 2.4 — offline reasoning must be issue-aware:
distinct actions per issue, and no mechanical driver+gap duplication.
"""

from __future__ import annotations

from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.issue_strategies import ISSUE_STRATEGIES, strategy_for
from hta_predictor.reasoning.mock import mock_reasoning_payload
from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.retrieval.lancedb_store import MockRetrievalStore
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.orchestrator import retrieve


def _run(asset_overrides: dict) -> WS3Packet:
    case = {
        "case_id": "TA900", "asset_name": "Prec", "therapy_area": "obesity_weight_management",
        "recommendation_class": "recommended_with_restrictions",
        "restriction_labels": ["Stopping rule for non-response"], "source_quality": 0.9,
        "population_text": "Adults with obesity",
    }
    asset = normalize_asset({"asset_name": "New", "target_population": {"value": "Adults with obesity"}, **asset_overrides})
    packet = retrieve(asset, MockRetrievalStore([case], []))
    return WS3Packet.model_validate(packet.model_dump(mode="json"))


def test_each_issue_gets_a_distinct_action():
    actions = [s.recommended_action for s in ISSUE_STRATEGIES.values()]
    assert len(actions) == len(set(actions)), "issue strategies must have distinct actions"
    for a in actions:
        assert "provide more evidence" not in a.lower()
        assert a.strip().endswith(".")


def test_offline_gaps_have_issue_specific_actions_not_one_generic_string():
    packet = _run({})  # bare asset -> several genuine gaps
    payload = mock_reasoning_payload(packet, build_precedent_comparison(packet))
    assert len(payload.evidence_gaps) >= 3
    actions = [g.recommended_action for g in payload.evidence_gaps]
    assert len(actions) == len(set(actions))
    # the old constant string must be gone
    assert not any("commission or supply the missing evidence before submission" in a.lower() for a in actions)


def test_issue_is_not_mechanically_both_driver_and_gap():
    packet = _run({})
    payload = mock_reasoning_payload(packet, build_precedent_comparison(packet))
    driver_labels = {d.driver for d in payload.negative_drivers}
    gap_labels = {g.gap for g in payload.evidence_gaps}
    # gaps outnumber drivers: not every issue is escalated to a driver
    assert len(gap_labels) > len(driver_labels)
    # MISSING_STOPPING_RULE is gap-only by strategy
    assert strategy_for("MISSING_STOPPING_RULE").as_gap
    assert not strategy_for("MISSING_STOPPING_RULE").as_driver
    assert "No treatment stopping / continuation rule is defined" in gap_labels
    assert "No treatment stopping / continuation rule is defined" not in driver_labels


def test_unknown_issue_code_still_gets_a_specific_action():
    s = strategy_for("SOME_NEW_CODE", "Long-term renal safety signal is unquantified")
    assert s.as_gap and not s.as_driver
    assert "renal safety signal is unquantified" in s.recommended_action
    assert s.recommended_action != strategy_for("ANOTHER_CODE", "Different missing thing").recommended_action


def test_durability_issue_produces_both_driver_and_gap_when_justified():
    # no weight_regain_assumption -> LIMITED_DURABILITY, which is both by design
    packet = _run({})
    codes = {w.category for w in packet.retrieval_warnings}
    assert "LIMITED_DURABILITY" in codes
    payload = mock_reasoning_payload(packet, build_precedent_comparison(packet))
    label = "Long-term durability of treatment effect is uncertain"
    assert any(d.driver == label for d in payload.negative_drivers)
    assert any(g.gap == label for g in payload.evidence_gaps)
