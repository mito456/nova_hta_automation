"""Pure presentation helpers for the HTA Outcome Predictor Streamlit UI.

Everything here is deterministic formatting / selection / grouping over objects
the pipeline already produced (``EvidencePacket``, ``ReasoningOutput``,
``VerificationOutput``). No LLM calls, no network, no new analysis, and no
fabricated values — a helper only ever re-expresses fields that are already
present in those objects.

The one derived construct is :func:`readiness_labels`, which aggregates existing
driver / gap fields into a qualitative label per assessment dimension using the
fixed rule documented in ``READINESS_RULE_TEXT``. It surfaces the exact driver
and gap statements it used (``ReadinessDimension.basis``) so the label stays
traceable rather than opaque.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

NAV_SECTIONS: tuple[str, ...] = (
    "Overview",
    "Assessment",
    "Actions",
    "Precedents",
    "Evidence",
    "Methodology",
)

#: Sidebar display labels for the canonical section keys above. The keys stay
#: stable (they are the router keys and the ``nav`` session-state value); only
#: the visible label changes.
NAV_LABELS: dict[str, str] = {
    "Overview": "Overview",
    "Assessment": "Detailed Assessment",
    "Actions": "Actions & Insights",
    "Precedents": "Precedents",
    "Evidence": "Evidence",
    "Methodology": "Methodology / About",
}

#: Shown as a small muted line, never inside the outcome focus.
PROTOTYPE_NOTE = "Prototype assessment — not an official NICE decision."

# ---------------------------------------------------------------------------
# Enum / text helpers
# ---------------------------------------------------------------------------

def enum_value(value: Any) -> Any:
    """Enum -> its ``.value``; anything else unchanged."""
    return getattr(value, "value", value)


def humanize(value: Any) -> str:
    raw = str(enum_value(value) or "").replace("_", " ").strip()
    return raw[:1].upper() + raw[1:] if raw else "—"


# ---------------------------------------------------------------------------
# Outcome / confidence presentation
# ---------------------------------------------------------------------------
#
# These re-express the existing ``RecommendationCategory`` / ``ConfidenceLevel``
# enum values as reader-facing text. The underlying backend value is never
# changed and is always still surfaced verbatim (``OutcomeView.classification``)
# so the exact classification stays visible.


@dataclass(frozen=True)
class OutcomeView:
    headline: str          # reader-facing phrasing of the category
    blurb: str             # one plain-language sentence, same meaning
    tone: str              # "ok" | "warn" | "bad" — semantic colour only
    icon: str              # a single restrained glyph
    classification: str    # humanised raw backend category, kept as secondary text


#: category value -> (headline, blurb, tone, icon)
_OUTCOME_DISPLAY: dict[str, tuple[str, str, str, str]] = {
    "recommended": (
        "Likely to be recommended",
        "The evidence broadly supports a positive HTA recommendation.",
        "ok", "✓",
    ),
    "recommended_with_restrictions": (
        "Likely recommended with restrictions",
        "A positive recommendation looks plausible, but probably limited to a "
        "defined population or specific conditions.",
        "ok", "✓",
    ),
    "recommended_only_in_research_or_with_special_arrangements": (
        "Likely only in research or special arrangements",
        "Routine commissioning looks unlikely on current evidence; access may "
        "depend on research or special arrangements.",
        "warn", "▲",
    ),
    "managed_access": (
        "Possible managed access",
        "The evidence may support time-limited access while further data is "
        "collected.",
        "warn", "▲",
    ),
    "not_recommended": (
        "Likely not recommended",
        "On current evidence a positive recommendation looks unlikely.",
        "bad", "✕",
    ),
    "uncertain_insufficient_evidence": (
        "Insufficient evidence",
        "Current evidence does not support a confident HTA recommendation "
        "either way.",
        "warn", "⚠",
    ),
}


def outcome_display(category: Any) -> OutcomeView:
    """Reader-facing view of ``preliminary_recommendation.category``."""
    key = str(enum_value(category))
    headline, blurb, tone, icon = _OUTCOME_DISPLAY.get(
        key, (humanize(category), "", "warn", "•")
    )
    return OutcomeView(
        headline=headline, blurb=blurb, tone=tone, icon=icon,
        classification=humanize(category),
    )


_CONFIDENCE_DISPLAY: dict[str, str] = {
    "low": "Low",
    "low_to_moderate": "Low–Moderate",
    "moderate": "Moderate",
    "moderate_to_high": "Moderate–High",
    "high": "High",
}


def confidence_display(value: Any) -> str:
    return _CONFIDENCE_DISPLAY.get(str(enum_value(value)), humanize(value))


_IMPACT_WORD: dict[str, str] = {
    "high": "High impact",
    "medium": "Moderate impact",
    "low": "Lower impact",
}


def impact_label(importance: Any) -> str:
    """Driver/gap importance as a compact impact phrase."""
    return _IMPACT_WORD.get(str(enum_value(importance)), humanize(importance))


# ---------------------------------------------------------------------------
# Phrase tidying — trims backend scaffolding wording without changing meaning
# ---------------------------------------------------------------------------

_TIDY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\s+for the input asset\b", re.I), ""),
    (re.compile(r"\bis not reported\b", re.I), "not reported"),
    (re.compile(r"\bis unavailable or unvalidated\b", re.I), "unavailable or unvalidated"),
    (re.compile(r"\s{2,}"), " "),
)


def tidy_phrase(text: str) -> str:
    """Light cleanup of a driver/gap statement for headline-style display.

    Only removes filler ("… for the input asset") and normalises a couple of
    verbose verb forms. It never adds or reinterprets content.
    """
    out = str(text or "").strip()
    for pat, repl in _TIDY_PATTERNS:
        out = pat.sub(repl, out)
    out = out.strip(" .;:")
    return (out[:1].upper() + out[1:]) if out else out


_PROSE_STRIP: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*This is a mock,?\s*rule-based interpretation[^.]*\.", re.I),
    re.compile(r"\s*\(?\s*similarity\s+[0-9]*\.[0-9]+\s*\)?", re.I),
    re.compile(r"\s*for offline testing[^.]*\.", re.I),
)
_ENUM_TOKEN = re.compile(r"'([a-z]+(?:_[a-z]+)+)'")


def clean_prose(text: str) -> str:
    """Strip offline/mock scaffolding and raw decimals/enum tokens from a
    backend prose string (reasoning narrative, recommendation rationale).

    Removes only wording the redesign brief bans from the UI — the mock/offline
    self-description and the raw similarity decimal — and renders bare enum
    tokens like ``'uncertain_insufficient_evidence'`` in words. It does not
    otherwise rewrite the sentence.
    """
    out = str(text or "")
    for pat in _PROSE_STRIP:
        out = pat.sub("", out)
    out = _ENUM_TOKEN.sub(lambda m: humanize(m.group(1)), out)
    out = re.sub(r"\s+([.,])", r"\1", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def why_positive(reasoning: Any, limit: int = 4) -> list[str]:
    """Tidied titles of the top positive drivers, for the 'Why?' summary."""
    return [
        tidy_phrase(d.driver)
        for d in top_drivers(getattr(reasoning, "positive_drivers", []) or [], limit)
    ]


def why_uncertainty(reasoning: Any, limit: int = 4) -> list[str]:
    """Tidied uncertainty themes: top evidence gaps, then negative drivers,
    de-duplicated on their tidied text."""
    seen: set[str] = set()
    out: list[str] = []
    for g in sorted_gaps(getattr(reasoning, "evidence_gaps", []) or []):
        t = tidy_phrase(getattr(g, "gap", ""))
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    for d in top_drivers(getattr(reasoning, "negative_drivers", []) or []):
        t = tidy_phrase(getattr(d, "driver", ""))
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:limit]


# ---------------------------------------------------------------------------
# Retrieval similarity -> qualitative band (no raw decimals in the UI)
# ---------------------------------------------------------------------------

ALIGNMENT_RULE_TEXT = (
    "Retrieval similarity is shown as a qualitative band, never as a raw score:\n"
    "  score >= 0.60  ->  High alignment\n"
    "  score >= 0.35  ->  Moderate alignment\n"
    "  score  > 0.00  ->  Low alignment\n"
    "  score <= 0.00  ->  Minimal alignment\n"
    "The band is a view over the pipeline's existing final_retrieval_score / "
    "similarity_score; the number itself is not exposed to the reader."
)


def alignment_label(score: Any) -> str | None:
    """Qualitative alignment band for a retrieval similarity score.

    See ``ALIGNMENT_RULE_TEXT``. Returns ``None`` when there is no numeric score.
    """
    if not isinstance(score, (int, float)):
        return None
    if score >= 0.60:
        return "High alignment"
    if score >= 0.35:
        return "Moderate alignment"
    if score > 0:
        return "Low alignment"
    return "Minimal alignment"


def analysis_mode_label(reasoning: Any) -> str:
    """'Demo (offline)' vs 'Live AI · <model>', from ``reasoning.model_used``."""
    model = str(getattr(reasoning, "model_used", "") or "").strip()
    if not model or model.lower() == "mock":
        return "Demo (offline)"
    return f"Live AI · {model}"


_IMPORTANCE_RANK = {"high": 0, "medium": 1, "low": 2}
_GAP_STATUS_RANK = {"conflicting": 0, "missing": 1, "weak": 2}
#: driver.evidence_status values that mean "inference / not established evidence"
INFERENCE_EVIDENCE_STATUSES = frozenset(
    {"assumed", "estimated", "planned", "missing", "not_available"}
)


def importance_rank(value: Any) -> int:
    return _IMPORTANCE_RANK.get(str(enum_value(value)), 3)


def gap_status_rank(value: Any) -> int:
    return _GAP_STATUS_RANK.get(str(enum_value(value)), 3)


# ---------------------------------------------------------------------------
# Top-N selection (Overview)
# ---------------------------------------------------------------------------

def top_drivers(drivers: Iterable[Any], limit: int | None = None) -> list[Any]:
    """Drivers ordered by importance (high first), original order kept within a tier."""
    ordered = sorted(
        list(drivers or []),
        key=lambda d: importance_rank(getattr(d, "importance", None)),
    )
    return ordered if limit is None else ordered[:limit]


def sorted_gaps(gaps: Iterable[Any]) -> list[Any]:
    """Gaps ordered by (importance, status severity)."""
    return sorted(
        list(gaps or []),
        key=lambda g: (
            importance_rank(getattr(g, "importance", None)),
            gap_status_rank(getattr(g, "status", None)),
        ),
    )


def biggest_gap(gaps: Iterable[Any]) -> Any | None:
    ordered = sorted_gaps(gaps)
    return ordered[0] if ordered else None


def primary_action(reasoning: Any) -> str | None:
    """The single most important next action.

    Sourced from the highest-priority evidence gap's ``recommended_action``
    (there is no standalone recommended-actions field in ``ReasoningOutput``).
    Falls back to the severity-modifier rationale when there are no gaps.
    """
    gap = biggest_gap(getattr(reasoning, "evidence_gaps", []) or [])
    if gap is not None and getattr(gap, "recommended_action", None):
        return str(gap.recommended_action)
    sm = getattr(getattr(reasoning, "preliminary_recommendation", None), "severity_modifier", None)
    if sm is not None and str(enum_value(getattr(sm, "weight", None))) not in ("not_assessed", "none"):
        return str(getattr(sm, "rationale", "") or "") or None
    return None


def action_items(reasoning: Any) -> list[dict[str, Any]]:
    """Ordered action cards, each derived from one evidence gap.

    Keys: ``action`` (recommended_action), ``why`` (gap), ``impact``
    (likely_impact), ``importance``, ``status``, ``sources``, ``gap`` (the raw
    EvidenceGap, for cross-linking to related evidence).
    """
    items: list[dict[str, Any]] = []
    for g in sorted_gaps(getattr(reasoning, "evidence_gaps", []) or []):
        items.append(
            {
                "action": str(getattr(g, "recommended_action", "") or ""),
                "why": str(getattr(g, "gap", "") or ""),
                "impact": str(getattr(g, "likely_impact", "") or ""),
                "importance": enum_value(getattr(g, "importance", None)),
                "status": enum_value(getattr(g, "status", None)),
                "sources": list(getattr(g, "sources", []) or []),
                "gap": g,
            }
        )
    return items


# ---------------------------------------------------------------------------
# HTA readiness — documented deterministic rule
# ---------------------------------------------------------------------------

READINESS_RULE_TEXT = (
    "Each dimension collects the drivers and evidence gaps whose text mentions "
    "it (keyword match on the driver/gap statement and its rationale). The label "
    "is then fixed by this order:\n"
    "1. any related gap with status 'conflicting'  → Conflicting\n"
    "2. else any related high-importance gap with status 'missing'  → Evidence gap\n"
    "3. else a related positive driver with evidence_status 'reported' and "
    "importance high/medium, and no related high-importance gap  → Strong\n"
    "4. else a related positive driver and only 'weak' related gaps  → Moderate\n"
    "5. else any related negative driver or gap  → Weak\n"
    "6. else (nothing in the packet addresses it)  → Uncertain\n"
    "No numeric scores are invented; the label is a view over fields the "
    "reasoning step already produced."
)

READINESS_LEVELS = ("Strong", "Moderate", "Weak", "Evidence gap", "Conflicting", "Uncertain")

_READINESS_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Clinical benefit", ("weight loss", "weight-loss", "efficacy", "clinical benefit", "clinical efficacy", "response rate", "bmi reduction")),
    ("Safety", ("safety", "adverse", "tolerab", "gastrointestinal", " gi ", "discontinuation due to", "side effect")),
    ("Population alignment", ("population", "bmi", "comorbid", "eligibility", "subgroup", "scope", "target patients")),
    ("Comparator evidence", ("comparator", "comparison", "indirect treatment", "itc", "active-comparator", "active comparator", "standard management")),
    ("Long-term evidence", ("long-term", "long term", "durability", "durable", "maintenance", "weight regain", "regain", "follow-up", "follow up", "extension study")),
    ("Economic evidence", ("icer", "cost-effective", "cost effective", "economic", "qaly", "annual price", "budget", "cost per")),
    ("Implementation / service", ("specialist", "service", "tier 3", "multidisciplinary", "stopping rule", "treatment duration", "implementation", "care pathway", "prescrib")),
)


@dataclass(frozen=True)
class ReadinessDimension:
    name: str
    level: str  # one of READINESS_LEVELS
    basis: tuple[str, ...] = ()  # the driver/gap statements that produced the label


def _text_of(obj: Any, *attrs: str) -> str:
    return " ".join(str(getattr(obj, a, "") or "") for a in attrs).lower()


def _matches(text: str, keywords: tuple[str, ...]) -> bool:
    return any(k in text for k in keywords)


def readiness_labels(reasoning: Any) -> list[ReadinessDimension]:
    """Qualitative label per assessment dimension. See ``READINESS_RULE_TEXT``."""
    positives = list(getattr(reasoning, "positive_drivers", []) or [])
    negatives = list(getattr(reasoning, "negative_drivers", []) or [])
    gaps = list(getattr(reasoning, "evidence_gaps", []) or [])

    dims: list[ReadinessDimension] = []
    for name, keywords in _READINESS_KEYWORDS:
        rel_pos = [d for d in positives if _matches(_text_of(d, "driver", "rationale"), keywords)]
        rel_neg = [d for d in negatives if _matches(_text_of(d, "driver", "rationale"), keywords)]
        rel_gap = [g for g in gaps if _matches(_text_of(g, "gap", "likely_impact"), keywords)]

        gap_statuses = {str(enum_value(g.status)) for g in rel_gap}
        high_gap = any(
            str(enum_value(g.status)) == "missing" and importance_rank(g.importance) == 0
            for g in rel_gap
        )
        any_high_gap = any(importance_rank(g.importance) == 0 for g in rel_gap)
        strong_pos = any(
            str(enum_value(d.evidence_status)) == "reported" and importance_rank(d.importance) <= 1
            for d in rel_pos
        )

        if "conflicting" in gap_statuses:
            level = "Conflicting"
        elif high_gap:
            level = "Evidence gap"
        elif rel_pos and strong_pos and not any_high_gap:
            level = "Strong"
        elif rel_pos and gap_statuses <= {"weak"}:
            level = "Moderate"
        elif rel_neg or rel_gap:
            level = "Weak"
        else:
            level = "Uncertain"

        basis = tuple(
            [f"+ {d.driver}" for d in rel_pos]
            + [f"- {d.driver}" for d in rel_neg]
            + [f"gap: {g.gap}" for g in rel_gap]
        )
        dims.append(ReadinessDimension(name=name, level=level, basis=basis))
    return dims


# ---------------------------------------------------------------------------
# Inference-based drivers (Assessment > Gaps)
# ---------------------------------------------------------------------------

def inference_drivers(reasoning: Any) -> list[Any]:
    """Drivers whose ``evidence_status`` marks them as inference, not evidence."""
    out: list[Any] = []
    for d in list(getattr(reasoning, "positive_drivers", []) or []) + list(
        getattr(reasoning, "negative_drivers", []) or []
    ):
        if str(enum_value(getattr(d, "evidence_status", None))) in INFERENCE_EVIDENCE_STATUSES:
            out.append(d)
    return out


# ---------------------------------------------------------------------------
# Topic filtering for Safety / Economic sections
# ---------------------------------------------------------------------------

SAFETY_KEYWORDS = _READINESS_KEYWORDS[1][1]
ECONOMIC_KEYWORDS = _READINESS_KEYWORDS[5][1]


def filter_by_keywords(items: Iterable[Any], keywords: tuple[str, ...], *attrs: str) -> list[Any]:
    return [it for it in (items or []) if _matches(_text_of(it, *attrs), keywords)]


def safety_drivers(reasoning: Any) -> tuple[list[Any], list[Any]]:
    pos = filter_by_keywords(getattr(reasoning, "positive_drivers", []), SAFETY_KEYWORDS, "driver", "rationale")
    neg = filter_by_keywords(getattr(reasoning, "negative_drivers", []), SAFETY_KEYWORDS, "driver", "rationale")
    return pos, neg


def safety_gaps(reasoning: Any) -> list[Any]:
    return filter_by_keywords(getattr(reasoning, "evidence_gaps", []), SAFETY_KEYWORDS, "gap", "likely_impact")


def economic_drivers(reasoning: Any) -> tuple[list[Any], list[Any]]:
    pos = filter_by_keywords(getattr(reasoning, "positive_drivers", []), ECONOMIC_KEYWORDS, "driver", "rationale")
    neg = filter_by_keywords(getattr(reasoning, "negative_drivers", []), ECONOMIC_KEYWORDS, "driver", "rationale")
    return pos, neg


def economic_gaps(reasoning: Any) -> list[Any]:
    return filter_by_keywords(getattr(reasoning, "evidence_gaps", []), ECONOMIC_KEYWORDS, "gap", "likely_impact")


# ---------------------------------------------------------------------------
# Evidence grouping / filtering (Evidence section)
# ---------------------------------------------------------------------------

def evidence_filter_options(packet: Any) -> dict[str, list[str]]:
    """Distinct, real metadata values available for filtering retrieved evidence."""
    cases, roles, doctypes, tags = set(), set(), set(), set()
    for item in getattr(packet, "retrieved_evidence", []) or []:
        if getattr(item, "case_id", None):
            cases.add(item.case_id)
        src = getattr(item, "source", None)
        if src is not None:
            if getattr(src, "source_role", None):
                roles.add(src.source_role)
            if getattr(src, "document_type", None):
                doctypes.add(src.document_type)
        for t in getattr(item, "driver_tags", []) or []:
            tags.add(t)
    return {
        "case_id": sorted(cases),
        "source_role": sorted(roles),
        "document_type": sorted(doctypes),
        "driver_tags": sorted(tags),
    }


def filter_evidence(packet: Any, selected: dict[str, Any] | None) -> list[Any]:
    """Apply a filter dict (any of case_id / source_role / document_type /
    driver_tags) to ``packet.retrieved_evidence``. Empty / None -> all."""
    items = list(getattr(packet, "retrieved_evidence", []) or [])
    if not selected:
        return items
    want_cases = set(selected.get("case_id") or [])
    want_roles = set(selected.get("source_role") or [])
    want_types = set(selected.get("document_type") or [])
    want_tags = set(selected.get("driver_tags") or [])

    def keep(item: Any) -> bool:
        src = getattr(item, "source", None)
        if want_cases and getattr(item, "case_id", None) not in want_cases:
            return False
        if want_roles and getattr(src, "source_role", None) not in want_roles:
            return False
        if want_types and getattr(src, "document_type", None) not in want_types:
            return False
        if want_tags and not (set(getattr(item, "driver_tags", []) or []) & want_tags):
            return False
        return True

    return [it for it in items if keep(it)]


def evidence_for_tags(packet: Any, tags: Iterable[str], case_id: str | None = None) -> list[Any]:
    """Retrieved evidence whose driver_tags intersect ``tags`` (optionally a case)."""
    want = {str(t) for t in (tags or [])}
    out = []
    for item in getattr(packet, "retrieved_evidence", []) or []:
        if case_id and getattr(item, "case_id", None) != case_id:
            continue
        if want and not (set(getattr(item, "driver_tags", []) or []) & want):
            continue
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Asset formatting (shared with Overview / Assessment / Precedents)
# ---------------------------------------------------------------------------

def fmt_asset_value(val: Any) -> str:
    if val is None:
        return "—"
    if not isinstance(val, dict):
        return str(val)
    status = val.get("status")
    tail = f"  ({status})" if status and status not in ("company_provided", "company_reported", None) else ""
    if val.get("value") is not None:
        out = str(val["value"])
        if val.get("unit"):
            out += f" {val['unit']}"
        if val.get("timepoint"):
            out += f" @ {val['timepoint']}"
        return out + tail
    if val.get("summary"):
        return f"{val['summary']}{tail}"
    if val.get("minimum") is not None or val.get("maximum") is not None:
        return f"{val.get('minimum')}–{val.get('maximum')} {val.get('currency') or ''}".strip() + tail
    return (status or "not available").replace("_", " ")


def asset_field(asset: Any, key: str) -> str:
    data = asset.model_dump(mode="json") if hasattr(asset, "model_dump") else dict(asset or {})
    return fmt_asset_value(data.get(key))
