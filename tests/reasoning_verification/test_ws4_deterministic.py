"""Deterministic (no-LLM) WS4 check tests."""

from __future__ import annotations

from hta_predictor.reasoning_verification.deterministic import run_deterministic_checks


def _check(checks, name):
    return next(c for c in checks if c.name == name)


def test_clean_fixture_passes_all_deterministic_checks(base_packet, base_reasoning):
    checks, findings = run_deterministic_checks(base_packet, base_reasoning)
    assert all(c.passed for c in checks), [(c.name, c.offending_items) for c in checks if not c.passed]
    assert not findings.has_invented_ids()
    assert not findings.number_issues
    assert findings.precedent_mismatch is None


def test_invented_chunk_id_is_flagged(base_packet, reasoning_dict, rebuild_reasoning):
    reasoning_dict["positive_drivers"][0]["sources"] = [
        {"chunk_id": "TA999_FAKE_C1", "case_id": None, "note": None}
    ]
    reasoning = rebuild_reasoning(reasoning_dict)
    checks, findings = run_deterministic_checks(base_packet, reasoning)

    src = _check(checks, "cited_sources_resolve")
    assert src.passed is False
    assert "TA999_FAKE_C1" in src.offending_items
    assert "TA999_FAKE_C1" in findings.invented_chunk_ids
    assert findings.source_issues and findings.source_issues[0].bad_ids


def test_numeric_claim_traceable_vs_fabricated(base_packet, reasoning_dict, rebuild_reasoning):
    # A real packet number (BMI 35) traces; a fabricated ICER does not.
    reasoning_dict["positive_drivers"][0]["rationale"] = "Eligibility mirrors a BMI of 35 kg/m2."
    reasoning_dict["negative_drivers"][0]["rationale"] = "Company puts the ICER at 91234 per QALY."
    reasoning = rebuild_reasoning(reasoning_dict)
    checks, findings = run_deterministic_checks(base_packet, reasoning)

    num = _check(checks, "numeric_claims_traceable")
    assert num.passed is False
    locators = {ni.locator for ni in findings.number_issues}
    assert "negative_drivers[0]" in locators
    assert "positive_drivers[0]" not in locators  # 35 is in the packet
    assert any("91234" in n for ni in findings.number_issues for n in ni.numbers)


def test_precedent_comparison_mismatch_is_flagged(base_packet, reasoning_dict, rebuild_reasoning):
    reasoning_dict["precedent_comparison"]["closest_precedent_case_id"] = "TA1026"
    reasoning_dict["precedent_comparison"]["historical_restrictions"] = ["something invented"]
    reasoning = rebuild_reasoning(reasoning_dict)
    checks, findings = run_deterministic_checks(base_packet, reasoning)

    prec = _check(checks, "precedent_comparison_consistent")
    assert prec.passed is False
    assert findings.precedent_mismatch


def test_run_does_not_mutate_inputs(base_packet, base_reasoning):
    p_before = base_packet.model_dump(mode="json")
    r_before = base_reasoning.model_dump(mode="json")
    run_deterministic_checks(base_packet, base_reasoning)
    assert base_packet.model_dump(mode="json") == p_before
    assert base_reasoning.model_dump(mode="json") == r_before
