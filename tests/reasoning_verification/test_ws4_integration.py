"""WS2 -> WS3 -> WS4 integration on the checked-in fixture, mock mode only."""

from __future__ import annotations

from hta_predictor.reasoning import EvidencePacket, ReasoningAgent
from hta_predictor.reasoning_verification import (
    OverallStatus,
    ReasoningVerifier,
    SupportLevel,
    VerificationOutput,
)
from pipeline.orchestrator import verify_reasoning


def _valid_ids(packet: EvidencePacket):
    chunks = {e.chunk_id for e in packet.retrieved_evidence}
    cases = {p.case_id for p in packet.precedents} | {
        e.case_id for e in packet.retrieved_evidence
    }
    return chunks, cases


def test_full_chain_clean_fixture(base_packet, base_reasoning):
    out = ReasoningVerifier(use_mock=True).verify(base_packet, base_reasoning)

    assert isinstance(out, VerificationOutput)
    assert out.overall_status is OverallStatus.VERIFIED
    assert out.claim_checks

    chunks, cases = _valid_ids(base_packet)
    for c in out.claim_checks:
        for ref in c.cited_sources + c.checked_against:
            assert ref.chunk_id is None or ref.chunk_id in chunks
            assert ref.case_id is None or ref.case_id in cases
    assert not any(c.support_level is SupportLevel.CONTRADICTED for c in out.claim_checks)
    assert not any(c.support_level is SupportLevel.UNSUPPORTED for c in out.claim_checks)


def test_full_chain_catches_injected_faults(base_packet):
    packet = base_packet
    reasoning = ReasoningAgent(use_mock=True).run(packet)
    d = reasoning.model_dump(mode="json")
    d["positive_drivers"][0]["sources"] = [{"chunk_id": "GHOST_C1", "case_id": None, "note": None}]
    d["negative_drivers"][0]["rationale"] += " Independent ICER came to 76543 per QALY."
    from hta_predictor.reasoning.schema import ReasoningOutput

    bad = ReasoningOutput.model_validate(d)

    out = ReasoningVerifier(use_mock=True).verify(packet, bad)

    assert out.overall_status is OverallStatus.NEEDS_REVISION
    kinds = {c.claim_type.value for c in out.claim_checks if not c.supported}
    assert "source_citation" in kinds
    assert "numerical_claim" in kinds
    assert out.critical_issues
    # authoritative layer untouched
    assert next(
        c for c in out.deterministic_checks if c.name == "precedent_comparison_not_mutated"
    ).passed


def test_orchestrator_verify_reasoning_matches_direct(base_packet, base_reasoning):
    direct = ReasoningVerifier(use_mock=True).verify(base_packet, base_reasoning)
    via_pipeline = verify_reasoning(
        base_packet.model_dump(mode="json"),
        base_reasoning.model_dump(mode="json"),
        use_mock=True,
    )
    assert via_pipeline.overall_status is direct.overall_status
    assert via_pipeline.support_level_counts == direct.support_level_counts
    assert {c.claim_type.value for c in via_pipeline.claim_checks} == {
        c.claim_type.value for c in direct.claim_checks
    }
