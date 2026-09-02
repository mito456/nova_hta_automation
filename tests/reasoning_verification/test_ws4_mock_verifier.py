"""ReasoningVerifier(use_mock=True) end-to-end behaviour."""

from __future__ import annotations

from hta_predictor.reasoning_verification import (
    OverallStatus,
    ReasoningVerifier,
    SupportLevel,
    VerificationOutput,
)


def _verify(packet, reasoning) -> VerificationOutput:
    return ReasoningVerifier(use_mock=True).verify(packet, reasoning)


def _by_type(out, claim_type_value):
    return [c for c in out.claim_checks if c.claim_type.value == claim_type_value]


def test_clean_fixture_verifies(base_packet, base_reasoning):
    out = _verify(base_packet, base_reasoning)
    assert out.overall_status is OverallStatus.VERIFIED
    assert out.verifier_model_used == "mock"
    assert out.reasoning_model_used == "mock"
    assert out.request_id == "REQ-001"
    # every cited source on every claim check resolves in the packet
    valid_chunks = {e.chunk_id for e in base_packet.retrieved_evidence}
    valid_cases = {p.case_id for p in base_packet.precedents} | {
        e.case_id for e in base_packet.retrieved_evidence
    }
    for c in out.claim_checks:
        for ref in c.cited_sources:
            assert ref.chunk_id is None or ref.chunk_id in valid_chunks
            assert ref.case_id is None or ref.case_id in valid_cases
    assert sum(out.support_level_counts.values()) == len(out.claim_checks)


def test_fully_supported_claim_marked_verified(base_packet, base_reasoning):
    out = _verify(base_packet, base_reasoning)
    gaps = _by_type(out, "evidence_gap")
    assert gaps and all(g.support_level is SupportLevel.VERIFIED for g in gaps)


def test_assumed_evidence_driver_is_partially_supported(base_packet, base_reasoning):
    out = _verify(base_packet, base_reasoning)
    # The mock WS3 emits a specialist-service driver with evidence_status "assumed".
    partial = [
        c
        for c in _by_type(out, "positive_driver")
        if c.support_level is SupportLevel.PARTIALLY_SUPPORTED
    ]
    assert partial


def test_invented_source_claim_is_unsupported(base_packet, reasoning_dict, rebuild_reasoning):
    reasoning_dict["positive_drivers"][0]["sources"] = [
        {"chunk_id": "NOPE_C1", "case_id": None, "note": None}
    ]
    out = _verify(base_packet, rebuild_reasoning(reasoning_dict))

    src_checks = _by_type(out, "source_citation")
    assert any(c.support_level is SupportLevel.UNSUPPORTED and c.required_revision for c in src_checks)
    driver = _by_type(out, "positive_driver")[0]
    assert driver.support_level is SupportLevel.UNSUPPORTED
    assert out.overall_status is OverallStatus.NEEDS_REVISION


def test_fabricated_number_claim_is_flagged(base_packet, reasoning_dict, rebuild_reasoning):
    reasoning_dict["negative_drivers"][0]["rationale"] += " The true ICER is 87654 per QALY."
    out = _verify(base_packet, rebuild_reasoning(reasoning_dict))

    num_checks = _by_type(out, "numerical_claim")
    assert any("87654" in c.claim for c in num_checks)
    assert all(c.support_level is SupportLevel.UNSUPPORTED for c in num_checks)
    assert out.overall_status is OverallStatus.NEEDS_REVISION


def test_directly_precedented_restriction_without_basis_is_contradicted(
    base_packet, reasoning_dict, rebuild_reasoning
):
    reasoning_dict["suggested_restrictions"][0]["restriction"] = "Mandatory inpatient admission"
    reasoning_dict["suggested_restrictions"][0]["inference_status"] = "directly_precedented"
    reasoning_dict["suggested_restrictions"][0]["sources"] = [
        {"chunk_id": None, "case_id": "TA875", "note": None}
    ]
    out = _verify(base_packet, rebuild_reasoning(reasoning_dict))

    restr = _by_type(out, "suggested_restriction")
    assert any(c.support_level is SupportLevel.CONTRADICTED for c in restr)
    assert any("direct precedent" in ci.lower() or "contradicted" in ci.lower() for ci in out.critical_issues)
    assert out.overall_status is OverallStatus.NEEDS_REVISION


def test_precedent_comparison_tamper_is_contradicted(base_packet, reasoning_dict, rebuild_reasoning):
    reasoning_dict["precedent_comparison"]["closest_precedent_case_id"] = "TA1026"
    out = _verify(base_packet, rebuild_reasoning(reasoning_dict))
    prec = _by_type(out, "precedent_claim")
    assert any(c.support_level is SupportLevel.CONTRADICTED for c in prec)


def test_verify_does_not_mutate_inputs(base_packet, base_reasoning):
    p_before = base_packet.model_dump(mode="json")
    r_before = base_reasoning.model_dump(mode="json")
    pc_before = base_reasoning.precedent_comparison.model_dump(mode="json")

    out = _verify(base_packet, base_reasoning)

    assert base_packet.model_dump(mode="json") == p_before
    assert base_reasoning.model_dump(mode="json") == r_before
    assert base_reasoning.precedent_comparison.model_dump(mode="json") == pc_before
    for name in (
        "evidence_packet_not_mutated",
        "reasoning_output_not_mutated",
        "precedent_comparison_not_mutated",
    ):
        assert next(c for c in out.deterministic_checks if c.name == name).passed


def test_output_json_round_trips(base_packet, base_reasoning):
    out = _verify(base_packet, base_reasoning)
    again = VerificationOutput.model_validate_json(out.model_dump_json())
    assert again == out
