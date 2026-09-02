"""
Deterministic, rule-based stand-in for the WS4 LLM critic.

Used when ``ReasoningVerifier(use_mock=True)`` — for offline tests and
environments without a ``GEMINI_API_KEY``. It is intentionally NOT an LLM: it
assigns a ``support_level`` to each real WS3 element from simple, reproducible
rules (do the cited sources resolve? is the evidence_status an inference? does a
"directly precedented" restriction actually appear in the cited precedent? does
the precedent_comparison still match the packet?). Synthetic per-finding checks
(invented ids, untraceable numbers) are added by ``verifier.py`` for both the
mock and live paths, so they are not duplicated here.
"""

from __future__ import annotations

from hta_predictor.reasoning.schema import (
    EvidencePacket,
    EvidenceStatus,
    InferenceStatus,
    ReasoningOutput,
)

from .deterministic import DeterministicFindings
from .llm_verifier import LLMClaimCheck, LLMVerificationPayload
from .schema import ClaimType, SupportLevel

_INFERENCE_STATUSES = {
    EvidenceStatus.ASSUMED,
    EvidenceStatus.MISSING,
    EvidenceStatus.NOT_AVAILABLE,
    EvidenceStatus.ESTIMATED,
    EvidenceStatus.PLANNED,
}


def _source_class(sources, findings: DeterministicFindings) -> str:
    if not sources:
        return "none"
    if any(not findings.source_ref_ok(s) for s in sources):
        return "invented"
    return "ok"


def _number_locators(findings: DeterministicFindings) -> set[str]:
    return {ni.locator for ni in findings.number_issues}


def _numbers_for(locator: str, findings: DeterministicFindings) -> list[str]:
    for ni in findings.number_issues:
        if ni.locator == locator:
            return ni.numbers
    return []


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def mock_verification_payload(
    packet: EvidencePacket,
    reasoning: ReasoningOutput,
    findings: DeterministicFindings,
) -> LLMVerificationPayload:
    checks: list[LLMClaimCheck] = []
    critical: list[str] = []
    num_locators = _number_locators(findings)

    # ---- drivers ----------------------------------------------------
    for kind, claim_type, drivers in (
        ("positive", ClaimType.POSITIVE_DRIVER, reasoning.positive_drivers),
        ("negative", ClaimType.NEGATIVE_DRIVER, reasoning.negative_drivers),
    ):
        for i, d in enumerate(drivers):
            locator = f"{kind}_drivers[{i}]"
            sclass = _source_class(d.sources, findings)
            if sclass == "invented":
                level = SupportLevel.UNSUPPORTED
                reason = "One or more cited sources are not in the EvidencePacket."
                revision = "Replace the invented citation with a real packet chunk_id/case_id, or drop the driver."
            elif sclass == "none":
                level = SupportLevel.UNVERIFIABLE
                reason = "No source is cited for this driver, so it cannot be checked against the packet."
                revision = "Cite the packet source this driver is drawn from."
            else:
                if d.evidence_status in _INFERENCE_STATUSES:
                    level = SupportLevel.PARTIALLY_SUPPORTED
                    reason = (
                        f"Cited source(s) resolve, but evidence_status is "
                        f"'{d.evidence_status.value}' — this is an inference/gap, not established evidence."
                    )
                    revision = None
                else:
                    level = SupportLevel.VERIFIED
                    reason = "Cited packet source(s) resolve and support the stated driver."
                    revision = None
            if locator in num_locators and level in (SupportLevel.VERIFIED, SupportLevel.PARTIALLY_SUPPORTED):
                level = SupportLevel.PARTIALLY_SUPPORTED
                nums = ", ".join(_numbers_for(locator, findings))
                reason += f" Rationale cites number(s) not found in the packet: {nums}."
                revision = revision or f"Remove or ground the unsupported number(s) {nums}."
            checks.append(
                LLMClaimCheck(
                    claim=d.driver,
                    claim_type=claim_type,
                    support_level=level,
                    cited_sources=[s for s in d.sources if findings.source_ref_ok(s)],
                    reason=reason,
                    required_revision=revision,
                )
            )

    # ---- evidence gaps -------------------------------------------
    for i, g in enumerate(reasoning.evidence_gaps):
        locator = f"evidence_gaps[{i}]"
        sclass = _source_class(g.sources, findings)
        if sclass == "invented":
            level, reason = SupportLevel.UNSUPPORTED, "Cited source for this gap is not in the packet."
            revision = "Cite the retrieval warning / packet source this gap comes from."
        elif sclass == "none":
            level, reason = SupportLevel.UNVERIFIABLE, "No source cited for this evidence gap."
            revision = "Cite the packet basis for this gap."
        else:
            level, reason = SupportLevel.VERIFIED, "Gap is grounded in a resolvable packet source (retrieval warning / evidence)."
            revision = None
        if locator in num_locators and level != SupportLevel.UNSUPPORTED:
            level = SupportLevel.PARTIALLY_SUPPORTED
            nums = ", ".join(_numbers_for(locator, findings))
            reason += f" Contains number(s) with no packet trace: {nums}."
            revision = revision or f"Ground or remove the number(s) {nums}."
        checks.append(
            LLMClaimCheck(
                claim=g.gap,
                claim_type=ClaimType.EVIDENCE_GAP,
                support_level=level,
                cited_sources=[s for s in g.sources if findings.source_ref_ok(s)],
                reason=reason,
                required_revision=revision,
            )
        )

    # ---- suggested restrictions --------------------------------
    for i, r in enumerate(reasoning.suggested_restrictions):
        locator = f"suggested_restrictions[{i}]"
        sclass = _source_class(r.sources, findings)
        cited_case_ids = [s.case_id for s in r.sources if s.case_id]
        hist: list[str] = []
        for p in packet.precedents:
            if p.case_id in cited_case_ids:
                hist.extend(p.historical_restrictions)
        matched = any(
            _norm(r.restriction) in _norm(h) or _norm(h) in _norm(r.restriction)
            for h in hist
            if h
        )
        if sclass == "invented":
            level, reason = SupportLevel.UNSUPPORTED, "Cited precedent for this restriction is not in the packet."
            revision = "Cite a precedent that exists in the packet, or mark the restriction speculative."
        elif r.inference_status == InferenceStatus.DIRECTLY_PRECEDENTED and cited_case_ids and not matched:
            level = SupportLevel.CONTRADICTED
            reason = (
                f"inference_status is 'directly_precedented' but none of the cited precedents "
                f"({', '.join(cited_case_ids)}) list this restriction in historical_restrictions."
            )
            revision = "Downgrade inference_status to 'pattern_inferred', or cite a precedent that applied this restriction."
            critical.append(f"suggested_restrictions[{i}]: claims direct precedent the packet does not support.")
        elif r.inference_status == InferenceStatus.DIRECTLY_PRECEDENTED and matched:
            level, reason, revision = SupportLevel.VERIFIED, "A cited precedent applied a matching historical restriction.", None
        elif sclass == "none":
            level, reason = SupportLevel.UNVERIFIABLE, "No precedent/source cited for this restriction."
            revision = "Cite the precedent or pattern this restriction is drawn from."
        else:
            level = SupportLevel.PARTIALLY_SUPPORTED
            reason = (
                f"Reasonable inference (inference_status '{r.inference_status.value}') from a resolvable "
                "precedent, but not applied verbatim by a cited precedent."
            )
            revision = None
        checks.append(
            LLMClaimCheck(
                claim=r.restriction,
                claim_type=ClaimType.SUGGESTED_RESTRICTION,
                support_level=level,
                cited_sources=[s for s in r.sources if findings.source_ref_ok(s)],
                reason=reason,
                required_revision=revision,
            )
        )

    # ---- preliminary recommendation -------------------------
    rec = reasoning.preliminary_recommendation
    pc = reasoning.precedent_comparison
    closest_prec = next(
        (p for p in packet.precedents if p.case_id == pc.closest_precedent_case_id), None
    )
    hist_class = closest_prec.recommendation_class if closest_prec else None
    cat = rec.category.value
    rationale_l = _norm(rec.rationale)
    rec_reason = "Preliminary, disclaimered interpretation — not independently checkable as a decision. "
    rec_level = SupportLevel.PARTIALLY_SUPPORTED
    rec_revision = None
    divergence_explained = (
        (pc.closest_precedent_case_id or "").lower() in rationale_l
        or "diverg" in rationale_l
        or (hist_class or "\0") in rationale_l
    )
    if hist_class and hist_class != cat and not divergence_explained:
        rec_reason += (
            f"Category '{cat}' diverges from the closest precedent "
            f"{pc.closest_precedent_case_id} class '{hist_class}' and the rationale does not explain why."
        )
        rec_revision = (
            "Explain in the rationale why the preliminary category diverges from the closest "
            "precedent's historical recommendation class."
        )
        critical.append(
            f"preliminary_recommendation: category '{cat}' diverges from closest precedent "
            f"'{hist_class}' without explanation."
        )
    else:
        rec_reason += "Category is consistent with, or explicitly reconciled against, the closest precedent."
    if "preliminary_recommendation.rationale" in num_locators:
        nums = ", ".join(_numbers_for("preliminary_recommendation.rationale", findings))
        rec_reason += f" Rationale cites number(s) with no packet trace: {nums}."
        rec_revision = rec_revision or f"Ground or remove the number(s) {nums}."
    checks.append(
        LLMClaimCheck(
            claim=f"Preliminary recommendation: {cat}",
            claim_type=ClaimType.PRELIMINARY_RECOMMENDATION,
            support_level=rec_level,
            cited_sources=[],
            reason=rec_reason,
            required_revision=rec_revision,
        )
    )

    # ---- severity modifier ----------------------------------
    sm = reasoning.preliminary_recommendation.severity_modifier
    sm_weight = getattr(sm.weight, "value", sm.weight)
    if str(sm_weight) in ("not_assessed", "none"):
        sm_level, sm_reason, sm_revision = SupportLevel.VERIFIED, f"Severity modifier '{sm_weight}' — no QALY-shortfall claim to verify.", None
    else:
        sm_level = SupportLevel.PARTIALLY_SUPPORTED
        sm_reason = (
            f"Severity modifier '{sm_weight}' is asserted; the packet has no QALY-shortfall data to "
            "confirm the band, so this is a qualitative inference."
        )
        sm_revision = None
    if "preliminary_recommendation.severity_modifier" in num_locators:
        sm_level = SupportLevel.PARTIALLY_SUPPORTED
        nums = ", ".join(_numbers_for("preliminary_recommendation.severity_modifier", findings))
        sm_reason += f" Rationale cites number(s) with no packet trace: {nums}."
        sm_revision = sm_revision or f"Ground or remove the number(s) {nums}."
    checks.append(
        LLMClaimCheck(
            claim=f"Severity modifier weight: {sm_weight}",
            claim_type=ClaimType.SEVERITY_MODIFIER,
            support_level=sm_level,
            cited_sources=[s for s in sm.sources if findings.source_ref_ok(s)],
            reason=sm_reason,
            required_revision=sm_revision,
        )
    )

    # ---- reasoning narrative -------------------------------
    if "reasoning_narrative" in num_locators:
        nums = ", ".join(_numbers_for("reasoning_narrative", findings))
        checks.append(
            LLMClaimCheck(
                claim="Reasoning narrative",
                claim_type=ClaimType.REASONING_NARRATIVE,
                support_level=SupportLevel.PARTIALLY_SUPPORTED,
                cited_sources=[],
                reason=f"Narrative introduces number(s) not found in the packet: {nums}.",
                required_revision=f"Ground or remove the number(s) {nums}.",
            )
        )
    else:
        checks.append(
            LLMClaimCheck(
                claim="Reasoning narrative",
                claim_type=ClaimType.REASONING_NARRATIVE,
                support_level=SupportLevel.VERIFIED,
                cited_sources=[],
                reason="Narrative summarises the drivers/gaps/precedent without introducing new numbers or sources.",
                required_revision=None,
            )
        )

    # ---- precedent claim (authoritative layer consistency) ----
    if findings.precedent_mismatch:
        checks.append(
            LLMClaimCheck(
                claim="precedent_comparison reflects the packet's closest precedent",
                claim_type=ClaimType.PRECEDENT_CLAIM,
                support_level=SupportLevel.CONTRADICTED,
                cited_sources=[],
                reason=f"precedent_comparison does not match the packet: {findings.precedent_mismatch}",
                required_revision="precedent_comparison is deterministic; restore it to the value recomputed from the packet.",
            )
        )
        critical.append("precedent_comparison has been altered from the deterministic packet-derived value.")
    else:
        _score = (
            f"{pc.similarity_score:.3f}"
            if isinstance(pc.similarity_score, (int, float))
            else pc.similarity_score
        )
        checks.append(
            LLMClaimCheck(
                claim=f"Closest precedent is {pc.closest_precedent_case_id} (score {_score})",
                claim_type=ClaimType.PRECEDENT_CLAIM,
                support_level=SupportLevel.VERIFIED,
                cited_sources=[s for s in _precedent_refs(pc) if findings.source_ref_ok(s)],
                reason="precedent_comparison matches the closest precedent recomputed from the packet.",
                required_revision=None,
            )
        )

    assessment = (
        f"Mock critic: {len(checks)} claim checks, "
        f"{sum(1 for c in checks if c.support_level in (SupportLevel.UNSUPPORTED, SupportLevel.CONTRADICTED))} "
        f"unsupported/contradicted, {len(critical)} critical issue(s)."
    )
    return LLMVerificationPayload(
        claim_checks=checks, overall_assessment=assessment, critical_issues=critical
    )


def _precedent_refs(pc) -> list:
    from hta_predictor.reasoning.schema import SourceRef

    if pc.closest_precedent_case_id:
        return [SourceRef(case_id=pc.closest_precedent_case_id)]
    return []
