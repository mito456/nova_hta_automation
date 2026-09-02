"""VerificationOutput / ClaimCheck contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hta_predictor.reasoning_verification.schema import (
    ClaimCheck,
    ClaimType,
    DeterministicCheck,
    OverallStatus,
    SourceRef,
    SupportLevel,
    VerificationOutput,
)


def _minimal_output(**overrides) -> VerificationOutput:
    base = dict(
        request_id="REQ-001",
        claim_checks=[],
        deterministic_checks=[],
        overall_status=OverallStatus.VERIFIED,
        verification_summary="ok",
        critical_issues=[],
        support_level_counts={},
        verified_at="2026-09-02T00:00:00+00:00",
    )
    base.update(overrides)
    return VerificationOutput(**base)


def test_minimal_output_validates():
    out = _minimal_output()
    assert out.request_id == "REQ-001"
    assert out.generated_by == "reasoning_verification.ReasoningVerifier"


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        _minimal_output(surprise="nope")


def test_supported_flag_is_derived_not_trusted():
    # support_level drives `supported`; an input `supported` is overridden.
    c = ClaimCheck(
        claim="x",
        claim_type=ClaimType.POSITIVE_DRIVER,
        support_level=SupportLevel.UNSUPPORTED,
        supported=True,  # lie
        reason="r",
    )
    assert c.supported is False

    c2 = ClaimCheck(
        claim="x",
        claim_type=ClaimType.EVIDENCE_GAP,
        support_level=SupportLevel.PARTIALLY_SUPPORTED,
        reason="r",
    )
    assert c2.supported is True


def test_enum_round_trip_via_json():
    out = _minimal_output(
        overall_status=OverallStatus.NEEDS_REVISION,
        claim_checks=[
            ClaimCheck(
                claim="Closest precedent is TA875",
                claim_type=ClaimType.PRECEDENT_CLAIM,
                support_level=SupportLevel.VERIFIED,
                cited_sources=[SourceRef(case_id="TA875")],
                checked_against=[SourceRef(case_id="TA875")],
                reason="matches recompute",
            )
        ],
        deterministic_checks=[
            DeterministicCheck(name="cited_sources_resolve", passed=True, detail="ok")
        ],
        support_level_counts={"verified": 1},
    )
    round_tripped = VerificationOutput.model_validate_json(out.model_dump_json())
    assert round_tripped == out
    assert round_tripped.claim_checks[0].claim_type is ClaimType.PRECEDENT_CLAIM
    assert round_tripped.overall_status is OverallStatus.NEEDS_REVISION


def test_invalid_enum_value_rejected():
    with pytest.raises(ValidationError):
        ClaimCheck(
            claim="x",
            claim_type=ClaimType.POSITIVE_DRIVER,
            support_level="mostly_ok",  # not a SupportLevel
            reason="r",
        )
