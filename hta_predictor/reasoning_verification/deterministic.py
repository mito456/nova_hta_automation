"""
Deterministic (no-LLM) checks for Workstream 4.

These run before and alongside the LLM critic. They are cheap, reproducible, and
catch the failure modes that do not need a model to spot:

* a cited ``chunk_id`` / ``case_id`` / retrieval-warning code that is not in the
  EvidencePacket (an invented source);
* a material number in a WS3 rationale/narrative that cannot be traced to any
  value in the EvidencePacket (an invented number);
* a ``precedent_comparison`` that does not match the one recomputed from the
  packet (the authoritative deterministic layer having been altered);
* missing required WS3 fields.

Nothing here mutates the EvidencePacket or the ReasoningOutput. The
immutability checks themselves are added by ``verifier.py`` (it holds the
before/after snapshots).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional

from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.reasoning.schema import (
    Asset,
    EvidencePacket,
    ReasoningOutput,
    SourceRef,
)

from .schema import ClaimType, DeterministicCheck

_ASSET_FIELDS = set(Asset.model_fields.keys())
_ASSET_NOTE_RE = re.compile(r"asset\s+profile\s+field\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", re.I)
_WARNING_NOTE_RE = re.compile(r"retrieval[_ ]warning\s*:\s*([A-Za-z0-9_\-]+)", re.I)
# Leading boundary keeps "36" inside tokens like "PMG36" / "TA875" out of scope —
# those are identifiers, not numeric claims.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[£$€]?\s?-?\d[\d,]*(?:\.\d+)?\s?%?")

# Regulatory / framework / process references are NOT evidence-dependent factual
# claims (NOVA WS4 PART 7 / PART 8). "PMG36 Chapter 6", "section 6.3", a severity
# multiplier like "1.7x", a "TA875" identifier — stripping these before the
# number scan stops them becoming false "unsupported numeric claim" findings.
_FRAMEWORK_REF_RE = re.compile(
    r"""
      \bPMG\s?\d+                                  # "PMG36"
        (?:\s+(?:chapter|ch\.?|section|sec\.?|clause|para(?:graph)?)?  # optional keyword
           \s*\d+(?:\.\d+)*)?                      # ... optionally followed by a section number
    | \b(?:chapter|section|clause|para(?:graph)?)\s*\d+(?:\.\d+)*
    | \bTA\s?\d+
    | \b\d+(?:\.\d+)?\s?x\b                        # 1.2x / 1.7x severity multipliers
    | \bend[-\s]?of[-\s]?life\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _strip_framework_refs(text: str) -> str:
    """Remove regulatory/framework/process references so the number scanner only
    sees numbers that are meant as evidence-dependent factual claims."""
    return _FRAMEWORK_REF_RE.sub(" ", text or "")


# --------------------------------------------------------------------------
# Findings passed to the LLM prompt and the mock critic
# --------------------------------------------------------------------------

@dataclass
class SourceIssue:
    locator: str
    claim_text: str
    claim_type: ClaimType
    bad_ids: list[str]


@dataclass
class NumberIssue:
    locator: str
    claim_text: str
    claim_type: ClaimType
    numbers: list[str]


@dataclass
class DeterministicFindings:
    valid_chunk_ids: set[str] = field(default_factory=set)
    valid_case_ids: set[str] = field(default_factory=set)
    valid_warning_codes: set[str] = field(default_factory=set)
    invented_chunk_ids: set[str] = field(default_factory=set)
    invented_case_ids: set[str] = field(default_factory=set)
    invented_warning_codes: set[str] = field(default_factory=set)
    unknown_asset_fields: set[str] = field(default_factory=set)
    source_issues: list[SourceIssue] = field(default_factory=list)
    number_issues: list[NumberIssue] = field(default_factory=list)
    precedent_mismatch: Optional[str] = None

    def source_ref_ok(self, ref: SourceRef) -> bool:
        """True when every id carried by ``ref`` resolves against the packet."""
        if ref.chunk_id is not None and ref.chunk_id not in self.valid_chunk_ids:
            return False
        if ref.case_id is not None and ref.case_id not in self.valid_case_ids:
            return False
        if ref.note:
            m = _WARNING_NOTE_RE.search(ref.note)
            if m and m.group(1) not in self.valid_warning_codes:
                return False
            a = _ASSET_NOTE_RE.search(ref.note)
            if a and a.group(1) not in _ASSET_FIELDS:
                return False
        return True

    def has_invented_ids(self) -> bool:
        return bool(
            self.invented_chunk_ids
            or self.invented_case_ids
            or self.invented_warning_codes
        )


# --------------------------------------------------------------------------
# Number helpers
# --------------------------------------------------------------------------

def _clean_number(raw: str) -> Optional[tuple[str, float]]:
    token = raw.strip().lstrip("£$€").strip().replace(",", "")
    had_pct = token.endswith("%")
    token = token.rstrip("%").strip()
    if not token or token in {"-", "."}:
        return None
    try:
        value = float(token)
    except ValueError:
        return None
    digits = token.lstrip("-")
    return digits, (value / 100.0 if had_pct else value)


def _is_material(raw: str, value: float) -> bool:
    if any(sym in raw for sym in ("%", "£", "$", "€")):
        return True
    if "." in raw:
        return True
    return abs(value) >= 10


def _extract_numbers(text: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    text = _strip_framework_refs(text or "")
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(0)
        cleaned = _clean_number(raw)
        if cleaned is None:
            continue
        digits, value = cleaned
        if _is_material(raw, value):
            out.append((digits, value))
    return out


def _walk(node: Any) -> Iterator[Any]:
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _walk(v)
    else:
        yield node


def _packet_number_pool(packet: EvidencePacket) -> tuple[set[float], list[str]]:
    floats: set[float] = set()
    raw_strings: list[str] = []
    for leaf in _walk(packet.model_dump(mode="json")):
        if isinstance(leaf, bool):
            continue
        if isinstance(leaf, (int, float)):
            floats.add(float(leaf))
            raw_strings.append(str(leaf))
        elif isinstance(leaf, str):
            raw_strings.append(leaf)
            for _digits, value in _extract_numbers(leaf):
                floats.add(value)
    return floats, raw_strings


def _number_traceable(digits: str, value: float, pool_floats: set[float], pool_raw: list[str]) -> bool:
    tol = max(0.01, abs(value) * 1e-6)
    for p in pool_floats:
        if abs(p - value) <= tol:
            return True
    # Token-boundary (not raw substring) match for the digit string. A bare
    # substring test spuriously "traced" numbers like 1.2 to unrelated digits
    # inside other values (NOVA WS4 PART 8).
    if len(digits) >= 3:
        pat = re.compile(rf"(?<![\d.]){re.escape(digits)}(?![\d.])")
        for s in pool_raw:
            if pat.search(s.replace(",", "")):
                return True
    return False


# --------------------------------------------------------------------------
# WS3 element iteration
# --------------------------------------------------------------------------

def _iter_sourced_elements(
    reasoning: ReasoningOutput,
) -> Iterator[tuple[str, ClaimType, str, str, list[SourceRef]]]:
    """(locator, claim_type, short_text, prose_for_number_scan, sources)."""
    for i, d in enumerate(reasoning.positive_drivers):
        yield (f"positive_drivers[{i}]", ClaimType.POSITIVE_DRIVER, d.driver, d.rationale, list(d.sources))
    for i, d in enumerate(reasoning.negative_drivers):
        yield (f"negative_drivers[{i}]", ClaimType.NEGATIVE_DRIVER, d.driver, d.rationale, list(d.sources))
    for i, g in enumerate(reasoning.evidence_gaps):
        yield (
            f"evidence_gaps[{i}]",
            ClaimType.EVIDENCE_GAP,
            g.gap,
            f"{g.likely_impact} {g.recommended_action}",
            list(g.sources),
        )
    for i, r in enumerate(reasoning.suggested_restrictions):
        yield (
            f"suggested_restrictions[{i}]",
            ClaimType.SUGGESTED_RESTRICTION,
            r.restriction,
            r.historical_basis,
            list(r.sources),
        )
    sm = reasoning.preliminary_recommendation.severity_modifier
    yield (
        "preliminary_recommendation.severity_modifier",
        ClaimType.SEVERITY_MODIFIER,
        f"severity modifier weight: {getattr(sm.weight, 'value', sm.weight)}",
        sm.rationale,
        list(sm.sources),
    )


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def collect_valid_ids(packet: EvidencePacket) -> tuple[set[str], set[str], set[str]]:
    chunk_ids = {e.chunk_id for e in packet.retrieved_evidence if e.chunk_id}
    case_ids = {p.case_id for p in packet.precedents if p.case_id}
    case_ids |= {e.case_id for e in packet.retrieved_evidence if e.case_id}
    warning_codes = {w.code for w in packet.retrieval_warnings if w.code}
    warning_codes |= {w.category for w in packet.retrieval_warnings if w.category}
    return chunk_ids, case_ids, warning_codes


def run_deterministic_checks(
    packet: EvidencePacket, reasoning: ReasoningOutput
) -> tuple[list[DeterministicCheck], DeterministicFindings]:
    chunk_ids, case_ids, warning_codes = collect_valid_ids(packet)
    findings = DeterministicFindings(
        valid_chunk_ids=chunk_ids,
        valid_case_ids=case_ids,
        valid_warning_codes=warning_codes,
    )

    # --- 1. cited sources resolve --------------------------------------
    for locator, claim_type, short_text, _prose, sources in _iter_sourced_elements(reasoning):
        bad: list[str] = []
        for ref in sources:
            if ref.chunk_id is not None and ref.chunk_id not in chunk_ids:
                findings.invented_chunk_ids.add(ref.chunk_id)
                bad.append(f"chunk_id={ref.chunk_id}")
            if ref.case_id is not None and ref.case_id not in case_ids:
                findings.invented_case_ids.add(ref.case_id)
                bad.append(f"case_id={ref.case_id}")
            if ref.note:
                wm = _WARNING_NOTE_RE.search(ref.note)
                if wm and wm.group(1) not in warning_codes:
                    findings.invented_warning_codes.add(wm.group(1))
                    bad.append(f"retrieval_warning={wm.group(1)}")
                am = _ASSET_NOTE_RE.search(ref.note)
                if am and am.group(1) not in _ASSET_FIELDS:
                    findings.unknown_asset_fields.add(am.group(1))
        if bad:
            findings.source_issues.append(
                SourceIssue(locator=locator, claim_text=short_text, claim_type=claim_type, bad_ids=bad)
            )

    offending_sources = sorted(
        findings.invented_chunk_ids | findings.invented_case_ids | findings.invented_warning_codes
    )
    src_check = DeterministicCheck(
        name="cited_sources_resolve",
        passed=not offending_sources,
        detail=(
            "All WS3 source citations resolve to the EvidencePacket."
            if not offending_sources
            else f"{len(offending_sources)} cited id(s) are not in the EvidencePacket."
        ),
        offending_items=offending_sources
        + [f"unknown_asset_field={f}" for f in sorted(findings.unknown_asset_fields)],
    )

    # --- 2. numeric claims traceable ---------------------------------
    pool_floats, pool_raw = _packet_number_pool(packet)

    def _scan(locator: str, claim_type: ClaimType, claim_text: str, prose: str) -> None:
        untraceable: list[str] = []
        for digits, value in _extract_numbers(prose):
            if not _number_traceable(digits, value, pool_floats, pool_raw):
                untraceable.append(digits)
        if untraceable:
            findings.number_issues.append(
                NumberIssue(
                    locator=locator,
                    claim_text=claim_text,
                    claim_type=claim_type,
                    numbers=sorted(set(untraceable)),
                )
            )

    for locator, claim_type, short_text, prose, _sources in _iter_sourced_elements(reasoning):
        _scan(locator, claim_type, short_text, prose)
    _scan(
        "preliminary_recommendation.rationale",
        ClaimType.PRELIMINARY_RECOMMENDATION,
        "preliminary recommendation rationale",
        reasoning.preliminary_recommendation.rationale,
    )
    _scan(
        "reasoning_narrative",
        ClaimType.REASONING_NARRATIVE,
        "reasoning narrative",
        reasoning.reasoning_narrative,
    )

    offending_numbers = [f"{ni.locator}: {', '.join(ni.numbers)}" for ni in findings.number_issues]
    num_check = DeterministicCheck(
        name="numeric_claims_traceable",
        passed=not offending_numbers,
        detail=(
            "Every material number in the WS3 reasoning traces to the EvidencePacket."
            if not offending_numbers
            else f"{len(offending_numbers)} WS3 statement(s) carry a number with no packet trace."
        ),
        offending_items=offending_numbers,
    )

    # --- 3. precedent_comparison consistency -------------------------
    recomputed = build_precedent_comparison(packet)
    got = reasoning.precedent_comparison
    diffs: list[str] = []
    if recomputed.closest_precedent_case_id != got.closest_precedent_case_id:
        diffs.append(
            f"closest_precedent_case_id: packet={recomputed.closest_precedent_case_id!r} "
            f"reasoning={got.closest_precedent_case_id!r}"
        )
    if recomputed.similarity_score != got.similarity_score:
        diffs.append(
            f"similarity_score: packet={recomputed.similarity_score!r} reasoning={got.similarity_score!r}"
        )
    if sorted(recomputed.historical_restrictions) != sorted(got.historical_restrictions):
        diffs.append("historical_restrictions differ from the packet's closest precedent")
    if diffs:
        findings.precedent_mismatch = "; ".join(diffs)
    prec_check = DeterministicCheck(
        name="precedent_comparison_consistent",
        passed=not diffs,
        detail=(
            "The authoritative precedent_comparison matches the one recomputed from the packet."
            if not diffs
            else "precedent_comparison does not match the packet (authoritative layer altered?)."
        ),
        offending_items=diffs,
    )

    # --- 4. required fields present ----------------------------------
    missing: list[str] = []
    if reasoning.request_id != packet.request_id:
        missing.append(f"request_id mismatch: {reasoning.request_id!r} != {packet.request_id!r}")
    if not (reasoning.reasoning_narrative or "").strip():
        missing.append("reasoning_narrative is empty")
    if reasoning.preliminary_recommendation is None:  # pragma: no cover - schema enforces
        missing.append("preliminary_recommendation missing")
    fields_check = DeterministicCheck(
        name="required_fields_present",
        passed=not missing,
        detail="All required WS3 fields are present." if not missing else "; ".join(missing),
        offending_items=missing,
    )

    content_checks = _content_quality_checks(packet, reasoning, findings)

    return [src_check, num_check, prec_check, fields_check, *content_checks], findings


# --------------------------------------------------------------------------
# Content-quality checks (NOVA hardening FIX 4.1 / 4.3 / 4.4 / 4.5 / 4.2)
# --------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", (text or "").strip().lower())).strip()


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


_NEAR_DUP = 0.9  # conservative: false positives are worse than missing minor dups

_GENERIC_ACTION_PHRASES = (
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
)


def _find_dups(texts: list[str]) -> list[str]:
    norms: list[str] = []
    dups: list[str] = []
    for raw in texts:
        n = _norm(raw)
        if any(n == m or (n and m and _jaccard(n, m) >= _NEAR_DUP) for m in norms):
            dups.append(raw)
        else:
            norms.append(n)
    return dups


def _content_quality_checks(
    packet: EvidencePacket, reasoning: ReasoningOutput, findings: DeterministicFindings
) -> list[DeterministicCheck]:
    checks: list[DeterministicCheck] = []

    # --- duplicate drivers / gaps / actions ---------------------------
    dup_drivers = _find_dups([d.driver for d in reasoning.positive_drivers]) + _find_dups(
        [d.driver for d in reasoning.negative_drivers]
    )
    checks.append(
        DeterministicCheck(
            name="no_duplicate_drivers",
            passed=not dup_drivers,
            detail="No duplicate drivers." if not dup_drivers else f"{len(dup_drivers)} duplicate driver(s).",
            offending_items=dup_drivers,
        )
    )

    dup_gaps = _find_dups([g.gap for g in reasoning.evidence_gaps])
    checks.append(
        DeterministicCheck(
            name="no_duplicate_evidence_gaps",
            passed=not dup_gaps,
            detail="No duplicate evidence gaps." if not dup_gaps else f"{len(dup_gaps)} duplicate gap(s).",
            offending_items=dup_gaps,
        )
    )

    action_by_norm: dict[str, str] = {}
    dup_actions: list[str] = []
    for g in reasoning.evidence_gaps:
        na, ng = _norm(g.recommended_action), _norm(g.gap)
        if na and na in action_by_norm and action_by_norm[na] != ng:
            dup_actions.append(g.recommended_action)
        action_by_norm.setdefault(na, ng)
    checks.append(
        DeterministicCheck(
            name="no_duplicate_recommended_actions",
            passed=not dup_actions,
            detail=(
                "Each recommended action is unique to its gap."
                if not dup_actions
                else f"{len(dup_actions)} identical action(s) shared across different gaps."
            ),
            offending_items=dup_actions,
        )
    )

    # --- driver/gap overlap must be declared as a link, not left implicit ---
    linked = {(_norm(l.driver), _norm(l.gap)) for l in reasoning.issue_links}
    undeclared: list[str] = []
    for d in list(reasoning.negative_drivers) + list(reasoning.positive_drivers):
        for g in reasoning.evidence_gaps:
            nd, ng = _norm(d.driver), _norm(g.gap)
            if _jaccard(nd, ng) >= _NEAR_DUP and (nd, ng) not in linked:
                undeclared.append(f"driver={d.driver!r} ~ gap={g.gap!r}")
    checks.append(
        DeterministicCheck(
            name="driver_gap_overlap_declared",
            passed=not undeclared,
            detail=(
                "Any driver/gap describing the same issue is recorded in issue_links."
                if not undeclared
                else f"{len(undeclared)} driver/gap pair(s) overlap without an issue_link."
            ),
            offending_items=undeclared,
        )
    )

    # --- generic recommended actions (advisory) ----------------------
    generic: list[str] = []
    for g in reasoning.evidence_gaps:
        na = _norm(g.recommended_action)
        if any(p in na for p in _GENERIC_ACTION_PHRASES) or len(na.split()) < 4:
            # only flag when the action adds no issue-specific content
            if _jaccard(na, _norm(g.gap)) < 0.34 and not any(ch.isdigit() for ch in g.recommended_action):
                generic.append(g.recommended_action)
    checks.append(
        DeterministicCheck(
            name="recommended_actions_are_specific",
            passed=not generic,
            detail=(
                "Recommended actions are issue-specific."
                if not generic
                else f"{len(generic)} action(s) look generic (advisory warning)."
            ),
            offending_items=generic,
        )
    )

    # --- unsupported restrictions -----------------------------------
    precedent_restrictions = {
        _norm(r) for p in packet.precedents for r in (getattr(p, "historical_restrictions", None) or [])
    }
    valid_case_ids = findings.valid_case_ids
    unsupported: list[str] = []
    for r in reasoning.suggested_restrictions:
        supported = False
        if any(findings.source_ref_ok(s) for s in (r.sources or [])):
            supported = True
        elif _norm(r.restriction) in precedent_restrictions:
            supported = True
        elif any(cid and cid in valid_case_ids for cid in re.findall(r"TA\d+", r.historical_basis or "")):
            supported = True
        if not supported:
            unsupported.append(r.restriction)
    checks.append(
        DeterministicCheck(
            name="restrictions_supported",
            passed=not unsupported,
            detail=(
                "Every suggested restriction is grounded in asset evidence or a precedent."
                if not unsupported
                else f"{len(unsupported)} restriction(s) have no evidence/precedent support (UNSUPPORTED_RESTRICTION)."
            ),
            offending_items=unsupported,
        )
    )

    # --- claim support classification (FIX 4.2) --------------------
    # Strongest support signal the architecture allows: does the claim cite a
    # source that resolves into the EvidencePacket? This is NOT independent
    # clinical validation and is not presented as such.
    tally = {"SUPPORTED": 0, "WEAKLY_SUPPORTED": 0, "UNSUPPORTED": 0, "NOT_APPLICABLE": 0}
    for items in (
        reasoning.positive_drivers,
        reasoning.negative_drivers,
        reasoning.evidence_gaps,
        reasoning.suggested_restrictions,
    ):
        for it in items:
            srcs = getattr(it, "sources", None) or []
            if not srcs:
                tally["NOT_APPLICABLE"] += 1
            elif all(findings.source_ref_ok(s) for s in srcs):
                tally["SUPPORTED"] += 1
            elif any(findings.source_ref_ok(s) for s in srcs):
                tally["WEAKLY_SUPPORTED"] += 1
            else:
                tally["UNSUPPORTED"] += 1
    checks.append(
        DeterministicCheck(
            name="claim_evidence_support",
            passed=tally["UNSUPPORTED"] == 0,
            detail=(
                "Claim support (citation resolution against the EvidencePacket; not clinical validation): "
                + ", ".join(f"{k}={v}" for k, v in tally.items())
            ),
            offending_items=[] if tally["UNSUPPORTED"] == 0 else [f"{tally['UNSUPPORTED']} claim(s) cite only unresolved sources"],
        )
    )

    return checks


def resolve_sources(sources: Iterable[SourceRef], findings: DeterministicFindings) -> list[SourceRef]:
    """Return copies of the sources that actually resolve against the packet."""
    return [
        SourceRef(chunk_id=s.chunk_id, case_id=s.case_id, note=s.note)
        for s in sources
        if findings.source_ref_ok(s)
    ]
