"""Output normalisation layer (NOVA hardening FIX 2.3 / 2.5).

Runs between reasoning and verification, for BOTH the offline and live paths, so
whatever the source the ``ReasoningOutput`` handed to WS4 and the UI has been
through the same clean-up:

1. exact duplicates removed (case / whitespace / trivial punctuation
   insensitive) within each list;
2. obvious near-duplicates removed, using a conservative token-overlap
   threshold — false positives are worse than missing a minor duplicate, so
   genuinely distinct-but-related statements are kept;
3. provenance preserved — when two entries are merged their ``sources`` are
   unioned, never dropped;
4. recommended-action uniqueness — two *different* gaps may not carry an
   identical action; the later one is disambiguated rather than deleted;
5. ordering and every other field left untouched.

It never invents content and never touches ``precedent_comparison`` (the
deterministic, authoritative layer).
"""

from __future__ import annotations

import re
from typing import Iterable, TypeVar

from .schema import (
    Driver,
    EvidenceGap,
    InferenceStatus,
    IssueLink,
    IssueRelation,
    ReasoningOutput,
    SourceRef,
    SuggestedRestriction,
)

_WARNING_NOTE_RE = re.compile(r"retrieval[_ ]warning\s*:\s*([A-Za-z0-9_\-]+)", re.I)
_ASSET_FIELD_NOTE_RE = re.compile(r"asset\s+profile\s+fields?\s*:\s*([A-Za-z0-9_,\s]+)", re.I)

#: topical clusters used to spot a driver and a gap that describe the same
#: underlying HTA issue even when their wording and citations differ (PART 6).
_ISSUE_CLUSTERS: dict[str, tuple[str, ...]] = {
    "economic": ("icer", "cost-effective", "cost effective", "cost effectiveness", "economic", "qaly", "price", "budget"),
    "durability": ("durab", "regain", "long-term", "long term", "maintenance", "follow-up", "follow up", "extension"),
    "stopping_rule": ("stopping rule", "stopping criteria", "discontinu", "non-respon", "response threshold", "treatment duration"),
    "safety": ("safety", "adverse", "tolerab", "gastrointestinal", "side effect"),
    "comparator": ("comparator", "indirect treatment", "head-to-head", "head to head", "active comparator"),
    "implementation": ("specialist", "tier 3", "multidisciplinary", "service", "pathway", "prescrib", "implementation", "resource"),
    "population": ("subgroup", "eligibility", "bmi threshold", "comorbid", "target population"),
}


def _clusters(text: str) -> set[str]:
    t = (text or "").lower()
    return {name for name, kws in _ISSUE_CLUSTERS.items() if any(k in t for k in kws)}


def _asset_field_refs(item) -> set[str]:
    out: set[str] = set()
    for ref in getattr(item, "sources", None) or ():
        if ref.note:
            m = _ASSET_FIELD_NOTE_RE.search(ref.note)
            if m:
                out |= {p.strip().lower() for p in m.group(1).split(",") if p.strip()}
    return out


def _ref_ids(item) -> set[str]:
    out: set[str] = set()
    for ref in getattr(item, "sources", None) or ():
        if ref.chunk_id:
            out.add(f"chunk:{ref.chunk_id}")
        if ref.case_id:
            out.add(f"case:{ref.case_id}")
    return out

#: a driver and a gap are the "same issue" if they share a retrieval-warning
#: code or their texts overlap at/above _NEAR_DUP_THRESHOLD; they are merely
#: "related" if the shorter text is largely contained in the longer one
#: (a subset statement with elaboration).
_RELATED_CONTAINMENT = 0.6

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")

#: token-overlap (Jaccard) at or above which two normalised strings are treated
#: as the same statement. Deliberately high — see module docstring.
_NEAR_DUP_THRESHOLD = 0.9

T = TypeVar("T")


def _norm(text: str | None) -> str:
    return _PUNCT_RE.sub("", _WS_RE.sub(" ", (text or "").strip().lower())).strip()


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def _containment(a: str, b: str) -> float:
    """Fraction of the shorter token set that appears in the longer one."""
    sa, sb = set(a.split()), set(b.split())
    small, big = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    return len(small & big) / len(small) if small else 0.0


def _same_statement(a: str, b: str) -> bool:
    if not a or not b:
        return a == b
    if a == b:
        return True
    return _jaccard(a, b) >= _NEAR_DUP_THRESHOLD


def _merge_sources(*groups: Iterable[SourceRef]) -> list[SourceRef]:
    seen: set[tuple] = set()
    out: list[SourceRef] = []
    for group in groups:
        for ref in group or ():
            key = (ref.chunk_id, ref.case_id, ref.note)
            if key in seen:
                continue
            seen.add(key)
            out.append(SourceRef(chunk_id=ref.chunk_id, case_id=ref.case_id, note=ref.note))
    return out


_IMPORTANCE_RANK = {"low": 0, "medium": 1, "high": 2}


def _keep_stronger_importance(a, b):
    ra = _IMPORTANCE_RANK.get(getattr(a.importance, "value", a.importance), 1)
    rb = _IMPORTANCE_RANK.get(getattr(b.importance, "value", b.importance), 1)
    return a.importance if ra >= rb else b.importance


def _dedupe(items: list[T], key_fn, merge_fn) -> tuple[list[T], int]:
    kept: list[T] = []
    keys: list[str] = []
    removed = 0
    for item in items:
        k = _norm(key_fn(item))
        hit = next((i for i, kk in enumerate(keys) if _same_statement(k, kk)), None)
        if hit is None:
            kept.append(item)
            keys.append(k)
        else:
            kept[hit] = merge_fn(kept[hit], item)
            removed += 1
    return kept, removed


def _dedupe_drivers(drivers: list[Driver]) -> tuple[list[Driver], int]:
    def merge(a: Driver, b: Driver) -> Driver:
        return a.model_copy(
            update={
                "sources": _merge_sources(a.sources, b.sources),
                "importance": _keep_stronger_importance(a, b),
                "rationale": a.rationale if len(a.rationale) >= len(b.rationale) else b.rationale,
            }
        )

    return _dedupe(list(drivers), lambda d: d.driver, merge)


def _dedupe_gaps(gaps: list[EvidenceGap]) -> tuple[list[EvidenceGap], int]:
    def merge(a: EvidenceGap, b: EvidenceGap) -> EvidenceGap:
        return a.model_copy(
            update={
                "sources": _merge_sources(a.sources, b.sources),
                "importance": _keep_stronger_importance(a, b),
            }
        )

    return _dedupe(list(gaps), lambda g: g.gap, merge)


def _dedupe_restrictions(items: list[SuggestedRestriction]) -> tuple[list[SuggestedRestriction], int]:
    def merge(a: SuggestedRestriction, b: SuggestedRestriction) -> SuggestedRestriction:
        return a.model_copy(update={"sources": _merge_sources(a.sources, b.sources)})

    return _dedupe(list(items), lambda r: r.restriction, merge)


def _enforce_action_uniqueness(gaps: list[EvidenceGap]) -> tuple[list[EvidenceGap], int]:
    """Two *different* gaps may not share an identical recommended action."""
    out: list[EvidenceGap] = []
    seen: dict[str, str] = {}  # normalised action -> normalised gap it came from
    fixed = 0
    for g in gaps:
        na, ng = _norm(g.recommended_action), _norm(g.gap)
        if na and na in seen and seen[na] != ng:
            new_action = g.recommended_action.rstrip(". ") + f" (specific to: {g.gap})."
            g = g.model_copy(update={"recommended_action": new_action})
            fixed += 1
        seen.setdefault(na, ng)
        out.append(g)
    return out, fixed


def _warning_codes(item) -> set[str]:
    codes: set[str] = set()
    for ref in getattr(item, "sources", None) or ():
        if ref.note:
            m = _WARNING_NOTE_RE.search(ref.note)
            if m:
                codes.add(m.group(1).upper())
    return codes


def link_related_issues(
    negative_drivers: list[Driver],
    positive_drivers: list[Driver],
    gaps: list[EvidenceGap],
) -> list[IssueLink]:
    """Compute driver<->gap relationships (FIX 2.2). Same underlying warning
    code, or very high text overlap => same issue; moderate overlap => related.
    Never deletes anything — just records the link so consumers don't mistake a
    linked pair for a duplicate."""
    links: list[IssueLink] = []
    for driver in list(negative_drivers) + list(positive_drivers):
        d_codes = _warning_codes(driver)
        d_fields = _asset_field_refs(driver)
        d_ids = _ref_ids(driver)
        d_text = f"{driver.driver} {getattr(driver, 'rationale', '')}"
        d_norm = _norm(driver.driver)
        d_clusters = _clusters(d_text)
        for gap in gaps:
            g_norm = _norm(gap.gap)
            g_text = f"{gap.gap} {getattr(gap, 'likely_impact', '')}"
            shared_code = bool(d_codes & _warning_codes(gap))
            shared_field = bool(d_fields & _asset_field_refs(gap))
            shared_ids = bool(d_ids & _ref_ids(gap))
            shared_cluster = bool(d_clusters & _clusters(g_text))
            jac = _jaccard(d_norm, g_norm)
            contain = _containment(d_norm, g_norm)
            if shared_code or shared_field or jac >= _NEAR_DUP_THRESHOLD:
                relation = IssueRelation.SAME_ISSUE
            elif contain >= _RELATED_CONTAINMENT or (shared_cluster and (shared_ids or contain >= 0.34)):
                relation = IssueRelation.RELATED
            else:
                continue
            links.append(IssueLink(driver=driver.driver, gap=gap.gap, relation=relation))
    return links


# ---------------------------------------------------------------------------
# Restriction grounding (NOVA WS3 PART 4): a restriction category must not be
# silently promoted to a specific operative/numeric threshold that no retrieved
# evidence actually carries. We keep the restriction (it can be a legitimate
# asset-specific *proposal*) but never leave it labelled "directly_precedented".
# ---------------------------------------------------------------------------

_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?")


def _packet_number_text(packet) -> str:
    if packet is None:
        return ""
    parts: list[str] = []
    for e in getattr(packet, "retrieved_evidence", None) or ():
        parts.append(getattr(e, "text", "") or "")
    for p in getattr(packet, "precedents", None) or ():
        parts.extend(getattr(p, "historical_restrictions", None) or ())
        parts.extend(getattr(p, "differences", None) or ())
    asset = getattr(packet, "asset", None)
    if asset is not None and hasattr(asset, "model_dump"):
        parts.append(str(asset.model_dump(mode="json")))
    return " \n ".join(parts)


def _number_grounded(token: str, pool: str) -> bool:
    return re.search(rf"(?<!\d){re.escape(token)}(?!\d)", pool) is not None


def ground_restrictions(
    restrictions: list[SuggestedRestriction], packet
) -> tuple[list[SuggestedRestriction], list[str]]:
    if packet is None:
        return list(restrictions), []
    pool = _packet_number_text(packet)
    out: list[SuggestedRestriction] = []
    changed: list[str] = []
    for r in restrictions:
        tokens = {t for t in _NUM_TOKEN_RE.findall(r.restriction or "")}
        ungrounded = sorted(t for t in tokens if not _number_grounded(t, pool))
        if ungrounded and r.inference_status == InferenceStatus.DIRECTLY_PRECEDENTED:
            marker = (
                f"(operative threshold {', '.join(ungrounded)} not directly evidenced in the "
                f"retrieved passages — treat as an asset-specific proposal) "
            )
            r = r.model_copy(
                update={
                    "inference_status": InferenceStatus.PATTERN_INFERRED,
                    "historical_basis": marker + (r.historical_basis or ""),
                }
            )
            changed.append(r.restriction)
        out.append(r)
    return out, changed


def normalise_reasoning_output(output: ReasoningOutput, packet=None) -> ReasoningOutput:
    """Return a normalised copy of ``output`` (see module docstring).

    ``packet`` (the WS2 EvidencePacket) is optional and used only to ground
    restriction thresholds (PART 4); when omitted, restriction grounding is
    skipped and behaviour is unchanged.
    """
    pos, _ = _dedupe_drivers(list(output.positive_drivers))
    neg, _ = _dedupe_drivers(list(output.negative_drivers))
    gaps, _ = _dedupe_gaps(list(output.evidence_gaps))
    gaps, _ = _enforce_action_uniqueness(gaps)
    restr, _ = _dedupe_restrictions(list(output.suggested_restrictions))
    restr, grounded_changes = ground_restrictions(restr, packet)

    notes = list(output.calibration_notes)
    for restriction in grounded_changes:
        notes.append(
            f"Restriction '{restriction}' downgraded to pattern_inferred — its specific "
            f"threshold is not carried verbatim by any retrieved passage."
        )

    return output.model_copy(
        update={
            "positive_drivers": pos,
            "negative_drivers": neg,
            "evidence_gaps": gaps,
            "suggested_restrictions": restr,
            "issue_links": link_related_issues(neg, pos, gaps),
            "calibration_notes": notes,
        }
    )
