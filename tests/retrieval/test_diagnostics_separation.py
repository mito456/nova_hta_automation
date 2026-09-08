"""NOVA hardening FIX 1.1 / 1.2 — system diagnostics must never become HTA findings.

* Pipeline diagnostics (excluded-passage counts, "no passages retrieved",
  fallback events) must not appear in ``EvidencePacket.retrieval_warnings`` and
  must not surface as drivers / evidence gaps / restrictions / actions.
* A genuine HTA evidence gap ("Stopping rule is not reported") must still flow
  through into reasoning.
* The excluded-passage count must be an actual unique count, not
  ``queries x top_k``.
"""

from __future__ import annotations

import re

from hta_predictor.reasoning import EvidencePacket as WS3EvidencePacket
from hta_predictor.reasoning.mock import mock_reasoning_payload
from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.reasoning.schema import RetrievalWarning as WS3RetrievalWarning
from hta_predictor.retrieval.lancedb_store import MockRetrievalStore
from hta_predictor.retrieval.orchestrator import retrieve
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.warning_kinds import is_diagnostic_warning

_DIAG_RE = re.compile(r"excluded|post[-\s]?decision|passages?\s+(?:were\s+)?retrieved|fallback", re.I)


def _passage(chunk_id: str, case_id: str, *, pre_decision: bool, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "case_id": case_id,
        "document_id": "doc-1",
        "section": "submission",
        "page_start": 3,
        "page_end": 3,
        "text": text,
        "is_pre_decision": pre_decision,
    }


def _store() -> MockRetrievalStore:
    case = {
        "case_id": "TA999",
        "asset_name": "Precedent X",
        "therapy_area": "obesity_weight_management",
        "recommendation_class": "recommended_with_restrictions",
        "restriction_labels": ["Stopping or reassessment rule"],
        "source_quality": 0.9,
        "population_text": "Adults with obesity",
    }
    passages = [
        _passage("pre-1", "TA999", pre_decision=True, text="weight loss efficacy obesity adults semaglutide"),
        _passage("pre-2", "TA999", pre_decision=True, text="comparator standard management obesity"),
        # 3 post-decision passages -> the filter should report 3 unique excluded,
        # never (number_of_queries * evidence_per_query).
        _passage("post-1", "TA999", pre_decision=False, text="committee recommended obesity weight management"),
        _passage("post-2", "TA999", pre_decision=False, text="guidance published obesity adults"),
        _passage("post-3", "TA999", pre_decision=False, text="final recommendation obesity treatment"),
    ]
    return MockRetrievalStore([case], passages)


def test_retrieval_warnings_carry_no_pipeline_diagnostics():
    asset = normalize_asset({"asset_name": "New asset", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _store())

    for w in packet.retrieval_warnings:
        assert not is_diagnostic_warning(w.category, w.message), w
        assert not _DIAG_RE.search(w.message), f"diagnostic phrasing leaked into a warning: {w.message!r}"


def test_excluded_count_is_actual_unique_count_not_queries_times_topk():
    asset = normalize_asset({"asset_name": "New asset", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _store())

    diag = packet.retrieval_diagnostics
    assert diag.queries_executed >= 2
    # 3 distinct post-decision chunks exist; the count must be exactly 3 even
    # though queries_executed * evidence_per_query is much larger.
    assert diag.unique_passages_excluded_post_decision == 3
    assert diag.unique_passages_excluded_post_decision < diag.queries_executed * 10
    assert packet.retrieval_quality.excluded_post_decision == 3


def test_real_evidence_gap_still_reaches_reasoning():
    # Asset with no stopping rule / no icer -> genuine gaps, which the mock
    # reasoning layer should still turn into evidence gaps.
    asset = normalize_asset({"asset_name": "New asset", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _store())
    codes = {w.category for w in packet.retrieval_warnings}
    assert "MISSING_STOPPING_RULE" in codes

    ws3_packet = WS3EvidencePacket.model_validate(packet.model_dump(mode="json"))
    payload = mock_reasoning_payload(ws3_packet, build_precedent_comparison(ws3_packet))
    blob = " ".join(
        (g.gap + " " + g.recommended_action).lower() for g in payload.evidence_gaps
    )
    # the genuine stopping-rule gap survives (issue-aware wording, FIX 2.1)
    assert "stopping" in blob and "rule" in blob


def test_mock_reasoning_drops_a_diagnostic_that_slips_into_a_packet():
    """Even a malformed packet that puts a diagnostic in retrieval_warnings must
    not produce a driver or gap from it."""
    asset = normalize_asset({"asset_name": "New asset", "target_population": {"value": "Adults with obesity"}})
    packet = retrieve(asset, _store())
    data = packet.model_dump(mode="json")
    data["retrieval_warnings"].append(
        {"category": "POST_DECISION_CONTENT_EXCLUDED", "message": "Excluded 80 post-decision passages"}
    )
    ws3_packet = WS3EvidencePacket.model_validate(data)

    payload = mock_reasoning_payload(ws3_packet, build_precedent_comparison(ws3_packet))

    blob = " ".join(
        [d.driver.lower() for d in payload.negative_drivers]
        + [d.driver.lower() for d in payload.positive_drivers]
        + [g.gap.lower() for g in payload.evidence_gaps]
        + [r.restriction.lower() for r in payload.suggested_restrictions]
        + [g.recommended_action.lower() for g in payload.evidence_gaps]
    )
    assert "post-decision passages" not in blob
    assert "excluded 80" not in blob


def test_is_diagnostic_warning_classifier():
    assert is_diagnostic_warning("POST_DECISION_CONTENT_EXCLUDED", "Excluded 80 post-decision passages")
    assert is_diagnostic_warning("NO_RELEVANT_PASSAGES", "No relevant pre-decision evidence passages were retrieved")
    assert is_diagnostic_warning(None, "Excluded 12 post-decision passages")
    # genuine HTA gaps are NOT diagnostics
    assert not is_diagnostic_warning("MISSING_STOPPING_RULE", "Stopping rule is not reported for the input asset")
    assert not is_diagnostic_warning("UNVALIDATED_ICER", "ICER is unavailable or unvalidated for the input asset")
    assert not is_diagnostic_warning("LIMITED_DURABILITY", "Weight-regain or long-term durability information is not reported")
