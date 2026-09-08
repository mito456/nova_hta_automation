"""NOVA hardening FIX 1.4 / 1.5 — offline preliminary recommendation must vary
with materially different inputs, and precedent differences must be
precedent-specific rather than one repeated generic line.
"""

from __future__ import annotations

from hta_predictor.reasoning import EvidencePacket as WS3Packet
from hta_predictor.reasoning.mock import mock_reasoning_payload, _derive_recommendation
from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.reasoning.schema import (
    ConfidenceLevel,
    Driver,
    EvidenceGap,
    EvidenceStatus,
    GapStatus,
    Importance,
    PrecedentComparison,
    RecommendationCategory,
)
from hta_predictor.retrieval.lancedb_store import MockRetrievalStore
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.orchestrator import retrieve


def _pc(hist_class: str | None) -> PrecedentComparison:
    return PrecedentComparison(
        closest_precedent_case_id="TA_X" if hist_class else None,
        closest_precedent_asset_name="Precedent X",
        similarity_score=0.7,
        historical_recommendation_class=hist_class,
        historical_restrictions=["Stopping rule for non-response"] if hist_class else [],
    )


def _gap(importance: Importance) -> EvidenceGap:
    return EvidenceGap(
        gap="x", status=GapStatus.MISSING, importance=importance,
        likely_impact="y", recommended_action="z",
    )


def _driver() -> Driver:
    return Driver(driver="d", importance=Importance.MEDIUM, evidence_status=EvidenceStatus.REPORTED, rationale="r")


def test_recommendation_varies_with_evidence_picture():
    asset_missing_icer = normalize_asset({"asset_name": "A"})  # icer not_available

    # Case A: strong evidence, few gaps -> follows precedent, higher confidence
    cat_a, conf_a, _ = _derive_recommendation(
        _pc("recommended_with_restrictions"), [_driver(), _driver()], [], [], asset_missing_icer
    )
    # Case B: moderate evidence, 2 high gaps, no ICER -> managed access
    cat_b, conf_b, _ = _derive_recommendation(
        _pc("recommended_with_restrictions"), [_driver()], [],
        [_gap(Importance.HIGH), _gap(Importance.HIGH)], asset_missing_icer
    )
    # Case C: major gaps -> uncertain / insufficient
    cat_c, conf_c, _ = _derive_recommendation(
        _pc("recommended_with_restrictions"), [], [],
        [_gap(Importance.HIGH), _gap(Importance.HIGH), _gap(Importance.HIGH)], asset_missing_icer
    )

    cats = {cat_a, cat_b, cat_c}
    assert len(cats) == 3, cats
    assert cat_a == RecommendationCategory.RECOMMENDED_WITH_RESTRICTIONS
    assert cat_b == RecommendationCategory.MANAGED_ACCESS
    assert cat_c == RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
    assert conf_a == ConfidenceLevel.MODERATE_TO_HIGH
    assert conf_c == ConfidenceLevel.LOW


def test_recommendation_respects_a_not_recommended_precedent():
    cat, _conf, rationale = _derive_recommendation(
        _pc("not_recommended"), [_driver()], [], [_gap(Importance.HIGH)], normalize_asset({"asset_name": "A"})
    )
    assert cat == RecommendationCategory.NOT_RECOMMENDED
    assert "not_recommended" in rationale


def test_recommendation_uncertain_when_no_precedent():
    cat, _conf, rationale = _derive_recommendation(
        _pc(None), [_driver()], [], [], normalize_asset({"asset_name": "A"})
    )
    assert cat == RecommendationCategory.UNCERTAIN_INSUFFICIENT_EVIDENCE
    assert "No comparable precedent" in rationale


def _store_two_precedents() -> MockRetrievalStore:
    """Two precedents with deliberately different feature profiles."""
    common = {"therapy_area": "obesity_weight_management", "source_quality": 0.9}
    near = {
        **common, "case_id": "TA_NEAR", "asset_name": "Near",
        "recommendation_class": "recommended_with_restrictions",
        "restriction_labels": ["Stopping rule for non-response"],
        "population_text": "Adults with obesity and type 2 diabetes",
        "mechanism": "GLP-1 receptor agonist", "comparator": ["Standard management"],
        "trial_follow_up_weeks": 72.0, "mean_weight_loss_percent": 15.0, "icer": 22000.0,
        "evidence_maturity": "Phase III",
    }
    far = {
        **common, "case_id": "TA_FAR", "asset_name": "Far",
        "recommendation_class": "not_recommended",
        "restriction_labels": [],
        "population_text": "Adolescents with severe obesity",
        "mechanism": "Lipase inhibitor", "comparator": [],
        "trial_follow_up_weeks": 12.0, "mean_weight_loss_percent": 3.0,
        "evidence_maturity": "Phase II",
    }
    return MockRetrievalStore([near, far], [])


def test_precedent_differences_are_precedent_specific():
    asset = normalize_asset({
        "asset_name": "New asset",
        "target_population": {"value": "Adults with obesity and type 2 diabetes"},
        "mechanism": {"value": "GLP-1 receptor agonist"},
        "comparator": {"value": "Standard management"},
        "mean_weight_loss": {"value": 16.0, "unit": "percent"},
        "trial_follow_up": {"value": 72.0, "unit": "weeks"},
    })
    packet = retrieve(asset, _store_two_precedents())
    by_id = {p.case_id: list(p.differences) for p in packet.precedents}

    assert set(by_id) == {"TA_NEAR", "TA_FAR"}
    # the two difference lists are not identical
    assert by_id["TA_NEAR"] != by_id["TA_FAR"]
    # the far precedent, with a 12-week trial vs the asset's 72, flags the gap
    assert any("follow-up differs" in d.lower() for d in by_id["TA_FAR"])
    assert not any("follow-up differs" in d.lower() for d in by_id["TA_NEAR"])


def test_full_offline_run_recommendation_is_grounded():
    asset = normalize_asset({
        "asset_name": "New asset",
        "target_population": {"value": "Adults with obesity"},
    })
    packet = retrieve(asset, _store_two_precedents())
    ws3 = WS3Packet.model_validate(packet.model_dump(mode="json"))
    payload = mock_reasoning_payload(ws3, build_precedent_comparison(ws3))
    rc = payload.preliminary_recommendation
    # rationale names the actual closest precedent it anchored on
    assert "TA_" in rc.rationale
    assert rc.category in set(RecommendationCategory)
