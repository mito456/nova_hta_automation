"""Issue-aware deterministic reasoning strategies (NOVA hardening FIX 2.1 / 2.4).

Offline reasoning used to turn every retrieval warning into *both* a negative
driver *and* an evidence gap, all sharing one hard-coded recommended action.
That produced repetitive, low-value output.

This module maps a known HTA issue category to:

* whether it is genuinely a decision *driver*, an evidence *gap*, or both
  (a warning is only both when the semantics justify it, FIX 2.2);
* an issue-specific ``recommended_action`` — every entry is distinct, so three
  different gaps never collapse to "provide more evidence" (FIX 2.4).

Unknown categories fall back to a gap-only strategy whose action still embeds
the concrete issue text, so it is never generic.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schema import GapStatus, Importance


@dataclass(frozen=True)
class IssueStrategy:
    label: str
    as_driver: bool
    as_gap: bool
    importance: Importance
    gap_status: GapStatus
    likely_impact: str
    recommended_action: str


ISSUE_STRATEGIES: dict[str, IssueStrategy] = {
    "UNVALIDATED_ICER": IssueStrategy(
        label="Cost-effectiveness is not independently validated",
        as_driver=True,
        as_gap=True,
        importance=Importance.HIGH,
        gap_status=GapStatus.WEAK,
        likely_impact=(
            "The committee cannot place the technology against the NICE cost-effectiveness "
            "threshold without an externally validated ICER."
        ),
        recommended_action=(
            "Provide a fully referenced cost-effectiveness analysis with an EAG-validated "
            "base-case ICER and pre-specified scenario analyses."
        ),
    ),
    "MISSING_STOPPING_RULE": IssueStrategy(
        label="No treatment stopping / continuation rule is defined",
        as_driver=False,
        as_gap=True,
        importance=Importance.MEDIUM,
        gap_status=GapStatus.MISSING,
        likely_impact=(
            "Open-ended treatment inflates modelled lifetime cost and weakens the "
            "cost-effectiveness case."
        ),
        recommended_action=(
            "Define a measurable treatment-response threshold and a stopping rule for "
            "non-responders (for example a minimum percentage weight loss by a fixed timepoint)."
        ),
    ),
    "LIMITED_DURABILITY": IssueStrategy(
        label="Long-term durability of treatment effect is uncertain",
        as_driver=True,
        as_gap=True,
        importance=Importance.HIGH,
        gap_status=GapStatus.WEAK,
        likely_impact=(
            "Weight-regain assumptions after discontinuation drive the ICER; absent data, "
            "the committee is likely to apply conservative regain assumptions."
        ),
        recommended_action=(
            "Provide longer-term or extension-study outcomes covering weight maintenance "
            "and regain after treatment stops."
        ),
    ),
    "MISSING_SPECIALIST_SERVICE_REQUIREMENT": IssueStrategy(
        label="Service delivery and resource requirements are unclear",
        as_driver=False,
        as_gap=True,
        importance=Importance.MEDIUM,
        gap_status=GapStatus.MISSING,
        likely_impact=(
            "Implementation feasibility and additional NHS resource use cannot be assessed."
        ),
        recommended_action=(
            "Clarify the specialist weight-management service pathway, staffing and "
            "monitoring resource needed to deliver the technology."
        ),
    ),
    "MISSING_ACTIVE_COMPARATOR": IssueStrategy(
        label="No direct evidence against an active comparator",
        as_driver=True,
        as_gap=True,
        importance=Importance.HIGH,
        gap_status=GapStatus.MISSING,
        likely_impact=(
            "Relative effectiveness versus routinely used options rests on indirect "
            "comparison, which the committee discounts for uncertainty."
        ),
        recommended_action=(
            "Provide a head-to-head trial or a robust, adjusted indirect treatment "
            "comparison against the relevant active comparator(s)."
        ),
    ),
    "MISSING_CARDIOVASCULAR_DATA": IssueStrategy(
        label="Cardiovascular-outcome evidence is not available",
        as_driver=False,
        as_gap=True,
        importance=Importance.MEDIUM,
        gap_status=GapStatus.MISSING,
        likely_impact=(
            "Long-term benefit on hard cardiovascular endpoints cannot be credited in the model."
        ),
        recommended_action=(
            "Provide cardiovascular-outcome trial data or a validated surrogate-to-outcome "
            "relationship for the modelled population."
        ),
    ),
    "SAFETY_UNCERTAINTY": IssueStrategy(
        label="Longer-term safety is not fully characterised",
        as_driver=False,
        as_gap=True,
        importance=Importance.MEDIUM,
        gap_status=GapStatus.WEAK,
        likely_impact=(
            "Residual safety uncertainty can narrow the eligible population or require "
            "additional monitoring, affecting net benefit."
        ),
        recommended_action=(
            "Provide additional safety follow-up or a pharmacovigilance / risk-management "
            "plan characterising longer-term and rare events."
        ),
    ),
    "IMPLEMENTATION_UNCERTAINTY": IssueStrategy(
        label="Implementation and delivery model is uncertain",
        as_driver=False,
        as_gap=True,
        importance=Importance.MEDIUM,
        gap_status=GapStatus.WEAK,
        likely_impact=(
            "Uncertainty over how the technology is delivered affects both feasibility and "
            "modelled resource use."
        ),
        recommended_action=(
            "Clarify service delivery, capacity and resource requirements, including who "
            "prescribes and monitors treatment."
        ),
    ),
}


def _fallback(code: str | None, message: str) -> IssueStrategy:
    core = (message or code or "the identified issue").strip().rstrip(".")
    return IssueStrategy(
        label=message or (code or "Evidence gap"),
        as_driver=False,
        as_gap=True,
        importance=Importance.MEDIUM,
        gap_status=GapStatus.WEAK,
        likely_impact="Adds uncertainty the committee would want resolved before a decision.",
        recommended_action=f"Provide evidence that specifically addresses: {core}.",
    )


def strategy_for(code: str | None, message: str = "") -> IssueStrategy:
    """Return the strategy for a warning code, or an issue-specific fallback."""
    if code:
        hit = ISSUE_STRATEGIES.get(code.strip().upper())
        if hit is not None:
            return hit
    return _fallback(code, message)


#: Phrases that are too generic to be a real recommended action on their own —
#: used by WS4's generic-action check (FIX 4.4).
GENERIC_ACTION_PHRASES: tuple[str, ...] = (
    "provide more evidence",
    "provide further evidence",
    "provide additional evidence",
    "address the issue",
    "address this issue",
    "conduct more research",
    "conduct further research",
    "do more research",
    "more data is needed",
    "more data are needed",
    "commission or supply the missing evidence before submission",
    "supply the missing evidence",
)
