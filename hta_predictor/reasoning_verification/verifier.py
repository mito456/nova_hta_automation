"""
ReasoningVerifier — the public entry point for Workstream 4.

    packet    = EvidencePacket.model_validate(evidence_packet_json)   # from WS2
    reasoning = ReasoningOutput.model_validate(reasoning_output_json)  # from WS3
    verifier  = ReasoningVerifier()            # reads GEMINI_API_KEY from env
    result    = verifier.verify(packet, reasoning)   # -> VerificationOutput

Pipeline:

    (EvidencePacket, ReasoningOutput)
        -> deterministic checks + findings          (deterministic.py)
        -> LLM critic  OR  deterministic mock critic (llm_verifier.py / mock.py)
        -> merge: LLM verdicts + deterministic overrides + synthetic finding checks
        -> immutability re-check (packet / reasoning / precedent_comparison)
        -> overall_status + summary
        -> VerificationOutput

Neither the EvidencePacket nor the ReasoningOutput is mutated, and the
deterministic ``precedent_comparison`` is never rewritten — only reported on.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from hta_predictor.reasoning.schema import EvidencePacket, ReasoningOutput, SourceRef

from .deterministic import DeterministicFindings, run_deterministic_checks
from .llm_verifier import GeminiCriticClient, LLMClaimCheck, LLMVerificationPayload
from .mock import mock_verification_payload
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .schema import (
    CheckOrigin,
    ClaimCheck,
    ClaimType,
    DeterministicCheck,
    IssueSeverity,
    OverallStatus,
    SupportLevel,
    VerificationOutput,
)

_INTEGRITY_CHECKS = {
    "evidence_packet_not_mutated",
    "reasoning_output_not_mutated",
    "precedent_comparison_not_mutated",
}
_ALL_SUPPORT_LEVELS = [lvl.value for lvl in SupportLevel]


class ReasoningVerifier:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_mock: bool = False,
    ):
        self.use_mock = use_mock
        self._client: Optional[GeminiCriticClient] = None
        self._model_name = "mock" if use_mock else model
        if not use_mock:
            self._client = GeminiCriticClient(api_key=api_key, model=model)
            self._model_name = self._client.model

    # ------------------------------------------------------------------
    def verify(self, packet: EvidencePacket, reasoning: ReasoningOutput) -> VerificationOutput:
        # Snapshots for the immutability guarantee.
        packet_before = packet.model_dump(mode="json")
        reasoning_before = reasoning.model_dump(mode="json")
        pc_before = reasoning.precedent_comparison.model_dump(mode="json")

        det_checks, findings = run_deterministic_checks(packet, reasoning)

        llm_failed = False
        llm_error: Optional[str] = None
        if self.use_mock:
            payload = mock_verification_payload(packet, reasoning, findings)
        else:
            try:
                payload = self._client.generate(
                    SYSTEM_PROMPT, build_user_prompt(packet, reasoning, findings)
                )
                # Report the model that actually answered — may be a fallback.
                self._model_name = (
                    getattr(self._client, "last_model_used", None) or self._model_name
                )
            except RuntimeError as exc:
                llm_failed = True
                llm_error = str(exc)
                payload = LLMVerificationPayload(
                    claim_checks=[],
                    overall_assessment="Verifier LLM did not return a usable response.",
                    critical_issues=[
                        "WS4 critic LLM failed after retries; verification could not be completed."
                    ],
                )

        claim_checks = _assemble_claim_checks(payload, findings)

        # Immutability re-check — nothing above should have touched the inputs.
        det_checks.extend(
            _integrity_checks(
                packet, reasoning, packet_before, reasoning_before, pc_before
            )
        )

        critical_issues, major_issues, minor_issues = _classify_issues(
            payload, claim_checks, det_checks, llm_error
        )
        overall = _derive_overall_status(
            claim_checks, det_checks, llm_failed, bool(critical_issues), bool(major_issues)
        )

        counts = Counter(c.support_level.value for c in claim_checks)
        support_level_counts = {lvl: counts.get(lvl, 0) for lvl in _ALL_SUPPORT_LEVELS}

        summary = _build_summary(overall, claim_checks, det_checks, critical_issues)

        inner = getattr(self._client, "_client", None)
        fallback_used = bool(getattr(inner, "fell_back", False))
        fallback_reason = getattr(inner, "fallback_reason", "") or None

        return VerificationOutput(
            request_id=reasoning.request_id or packet.request_id,
            claim_checks=claim_checks,
            deterministic_checks=det_checks,
            overall_status=overall,
            verification_summary=summary,
            critical_issues=critical_issues,
            major_issues=major_issues,
            minor_issues=minor_issues,
            support_level_counts=support_level_counts,
            verified_at=datetime.now(timezone.utc).isoformat(),
            verifier_model_used=self._model_name,
            reasoning_model_used=reasoning.model_used,
            verifier_provider=("mock" if self.use_mock else "gemini"),
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )


# ----------------------------------------------------------------------
# Assembly helpers
# ----------------------------------------------------------------------

_DOWNGRADE = {
    SupportLevel.VERIFIED: SupportLevel.UNSUPPORTED,
    SupportLevel.PARTIALLY_SUPPORTED: SupportLevel.UNSUPPORTED,
    SupportLevel.UNVERIFIABLE: SupportLevel.UNSUPPORTED,
}


def _copy_ref(ref: SourceRef) -> SourceRef:
    return SourceRef(chunk_id=ref.chunk_id, case_id=ref.case_id, note=ref.note)


def _assemble_claim_checks(
    payload: LLMVerificationPayload, findings: DeterministicFindings
) -> list[ClaimCheck]:
    checks: list[ClaimCheck] = []

    for lc in payload.claim_checks:
        cited = [_copy_ref(s) for s in lc.cited_sources]
        checked = [_copy_ref(s) for s in lc.cited_sources if findings.source_ref_ok(s)]
        level = lc.support_level
        reason = lc.reason
        revision = lc.required_revision
        origin = CheckOrigin.LLM

        # Deterministic override: a claim that leans on an invented source
        # cannot be "verified"/"partially_supported" no matter what the critic said.
        invented = [s for s in lc.cited_sources if not findings.source_ref_ok(s)]
        if invented and level in _DOWNGRADE:
            level = _DOWNGRADE[level]
            bad = ", ".join(
                filter(
                    None,
                    (
                        s.chunk_id or s.case_id or (s.note or "")
                        for s in invented
                    ),
                )
            )
            reason = f"{reason} [WS4 deterministic override: cited source(s) {bad} are not in the EvidencePacket.]"
            revision = revision or f"Replace or remove the invalid citation(s): {bad}."
            origin = CheckOrigin.COMBINED

        checks.append(
            ClaimCheck(
                claim=lc.claim,
                claim_type=lc.claim_type,
                support_level=level,
                cited_sources=cited,
                checked_against=checked,
                reason=reason,
                required_revision=revision,
                origin=origin,
            )
        )

    checks.extend(_synthetic_finding_checks(findings))
    return checks


def _synthetic_finding_checks(findings: DeterministicFindings) -> list[ClaimCheck]:
    out: list[ClaimCheck] = []

    for si in findings.source_issues:
        out.append(
            ClaimCheck(
                claim=f"{si.locator} ({si.claim_text}) cites {', '.join(si.bad_ids)}",
                claim_type=ClaimType.SOURCE_CITATION,
                support_level=SupportLevel.UNSUPPORTED,
                cited_sources=[],
                checked_against=[],
                reason="Cited id(s) do not exist in the EvidencePacket (deterministic check).",
                required_revision="Cite only chunk_id / case_id / retrieval-warning codes present in the packet.",
                origin=CheckOrigin.DETERMINISTIC,
            )
        )

    for ni in findings.number_issues:
        out.append(
            ClaimCheck(
                claim=f"{ni.locator} ({ni.claim_text}) states number(s): {', '.join(ni.numbers)}",
                claim_type=ClaimType.NUMERICAL_CLAIM,
                support_level=SupportLevel.UNSUPPORTED,
                cited_sources=[],
                checked_against=[],
                reason="Number(s) could not be traced to any value in the EvidencePacket (deterministic check).",
                required_revision="Remove the number or cite the packet value it is derived from.",
                origin=CheckOrigin.DETERMINISTIC,
            )
        )

    if findings.precedent_mismatch:
        out.append(
            ClaimCheck(
                claim="precedent_comparison matches the packet-derived closest precedent",
                claim_type=ClaimType.PRECEDENT_CLAIM,
                support_level=SupportLevel.CONTRADICTED,
                cited_sources=[],
                checked_against=[],
                reason=f"Deterministic recompute disagrees with the ReasoningOutput: {findings.precedent_mismatch}",
                required_revision=(
                    "precedent_comparison is deterministic and authoritative; restore it to the "
                    "value recomputed from the EvidencePacket."
                ),
                origin=CheckOrigin.DETERMINISTIC,
            )
        )

    return out


def _integrity_checks(
    packet: EvidencePacket,
    reasoning: ReasoningOutput,
    packet_before: dict,
    reasoning_before: dict,
    pc_before: dict,
) -> list[DeterministicCheck]:
    packet_ok = packet.model_dump(mode="json") == packet_before
    reasoning_ok = reasoning.model_dump(mode="json") == reasoning_before
    pc_ok = reasoning.precedent_comparison.model_dump(mode="json") == pc_before
    return [
        DeterministicCheck(
            name="evidence_packet_not_mutated",
            passed=packet_ok,
            detail="EvidencePacket is unchanged after verification."
            if packet_ok
            else "EvidencePacket was mutated during verification.",
        ),
        DeterministicCheck(
            name="reasoning_output_not_mutated",
            passed=reasoning_ok,
            detail="ReasoningOutput is unchanged after verification."
            if reasoning_ok
            else "ReasoningOutput was mutated during verification.",
        ),
        DeterministicCheck(
            name="precedent_comparison_not_mutated",
            passed=pc_ok,
            detail="Authoritative precedent_comparison is unchanged."
            if pc_ok
            else "precedent_comparison was mutated during verification.",
        ),
    ]


# Claim locators whose numbers/citations are decision-material vs. prose-only.
_PROSE_LOCATOR_PREFIXES = ("preliminary_recommendation.severity_modifier", "reasoning_narrative")
# Deterministic content checks and how serious a failure is (NOVA WS4 PART 9).
_DET_CHECK_SEVERITY: dict[str, IssueSeverity] = {
    "no_duplicate_drivers": IssueSeverity.MAJOR,
    "no_duplicate_evidence_gaps": IssueSeverity.MAJOR,
    "no_duplicate_recommended_actions": IssueSeverity.MAJOR,
    "restrictions_supported": IssueSeverity.MAJOR,
    "claim_evidence_support": IssueSeverity.MAJOR,
    "driver_gap_overlap_declared": IssueSeverity.MINOR,
    "recommended_actions_are_specific": IssueSeverity.MINOR,
    "numeric_claims_traceable": IssueSeverity.MINOR,  # surfaced per-claim already
    "cited_sources_resolve": IssueSeverity.CRITICAL,
    "precedent_comparison_consistent": IssueSeverity.CRITICAL,
    "required_fields_present": IssueSeverity.MAJOR,
}
_LLM_CRITICAL_KEYWORDS = (
    "invent", "fabricat", "contradict", "does not exist", "not in the packet",
    "no source", "unsafe", "safety", "recommendation is wrong",
)


def _numeric_claim_is_prose_only(claim: str) -> bool:
    return any(claim.startswith(p) for p in _PROSE_LOCATOR_PREFIXES)


def _classify_issues(
    payload: LLMVerificationPayload,
    claim_checks: list[ClaimCheck],
    det_checks: list[DeterministicCheck],
    llm_error: Optional[str],
) -> tuple[list[str], list[str], list[str]]:
    """Split verification findings into CRITICAL / MAJOR / MINOR (PART 9).

    CRITICAL is reserved for things that could materially invalidate the
    recommendation, a safety/clinical conclusion, a major restriction, or the
    integrity of the pipeline. A stray framework/reference number or a
    narrative-only wording issue is never CRITICAL.
    """
    critical: list[str] = []
    major: list[str] = []
    minor: list[str] = []
    seen: set[str] = set()

    def _add(bucket: list[str], msg: str) -> None:
        if msg and msg not in seen:
            seen.add(msg)
            bucket.append(msg)

    if llm_error:
        _add(critical, f"Verifier LLM failure: {llm_error}")

    for d in det_checks:
        if d.passed:
            continue
        if d.name in _INTEGRITY_CHECKS:
            _add(critical, f"Integrity check failed - {d.name}: {d.detail}")
        else:
            sev = _DET_CHECK_SEVERITY.get(d.name, IssueSeverity.MAJOR)
            bucket = {IssueSeverity.CRITICAL: critical, IssueSeverity.MAJOR: major}.get(sev, minor)
            _add(bucket, f"{d.name}: {d.detail}")

    for c in claim_checks:
        label = f"{c.claim_type.value}: {c.claim}"
        if c.support_level == SupportLevel.CONTRADICTED:
            _add(critical, f"Contradicted - {label}")
        elif c.support_level == SupportLevel.UNSUPPORTED and c.origin != CheckOrigin.LLM:
            if c.claim_type == ClaimType.SOURCE_CITATION:
                _add(critical, f"Invented citation - {label}")
            elif c.claim_type == ClaimType.NUMERICAL_CLAIM and _numeric_claim_is_prose_only(c.claim):
                _add(minor, f"Untraceable number in narrative/severity text - {label}")
            else:
                _add(major, f"Unsupported - {label}")

    for msg in payload.critical_issues:
        low = msg.lower()
        if any(k in low for k in _LLM_CRITICAL_KEYWORDS):
            _add(critical, msg)
        else:
            _add(major, msg)

    return critical, major, minor


def _derive_overall_status(
    claim_checks: list[ClaimCheck],
    det_checks: list[DeterministicCheck],
    llm_failed: bool,
    has_critical: bool,
    has_major: bool,
) -> OverallStatus:
    integrity_failed = llm_failed or any(
        (not d.passed) and d.name in _INTEGRITY_CHECKS for d in det_checks
    )
    if integrity_failed:
        return OverallStatus.FAILED

    # has_critical/has_major already fold in the deterministic + non-LLM claim
    # findings. Also honour the LLM critic's own unsupported/contradicted verdicts.
    # Findings classified MINOR (e.g. a narrative-only untraceable number) do not
    # by themselves force a revision (NOVA WS4 PART 9 — meaningful, not noisy).
    needs_revision = (
        has_critical
        or has_major
        or any(
            c.origin == CheckOrigin.LLM
            and c.support_level in (SupportLevel.UNSUPPORTED, SupportLevel.CONTRADICTED)
            for c in claim_checks
        )
    )
    return OverallStatus.NEEDS_REVISION if needs_revision else OverallStatus.VERIFIED


def _build_summary(
    overall: OverallStatus,
    claim_checks: list[ClaimCheck],
    det_checks: list[DeterministicCheck],
    critical_issues: list[str],
) -> str:
    counts = Counter(c.support_level.value for c in claim_checks)
    det_passed = sum(1 for d in det_checks if d.passed)
    parts = [
        f"Automated verification checks — status: {overall.value}.",
        "Scope: evidence-integrity and internal-consistency checks "
        "(claim-to-source resolution, numeric traceability, precedent consistency, "
        "duplication / generic-action / unsupported-restriction detection); "
        "not independent clinical or factual validation.",
        f"{len(claim_checks)} claim checks ("
        + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        + ").",
        f"Deterministic checks: {det_passed}/{len(det_checks)} passed.",
        f"{len(critical_issues)} critical issue(s).",
    ]
    return " ".join(parts)
