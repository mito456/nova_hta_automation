"""Parse the EAG/ERG key-issue template out of committee papers.

Every EAG/ERG report repeats a fixed pro-forma per key issue:

    Issue <n> <title>
    Report section                                      -> section ref
    Description of issue and why the ERG has identified
    it as important                                     -> body
    What alternative approach has the ERG suggested?    -> body
    What is the expected effect on the cost-
    effectiveness estimates?                            -> body
    What additional evidence or analyses might help to
    resolve this key issue?                             -> body

Because the labels are fixed, this needs no model call - it is a deterministic
parse, which makes it cheaper and more reliable than asking an LLM to find the
same fields. Issues routinely span a page break, so the parser runs over the
whole document with page markers and attributes each issue to its start page.

Maps onto ``KeyIssue`` in the extraction schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

_G = r"(?:ERG|EAG)"

# Ordered: each label's body runs until the next label or the next Issue.
LABELS: list[tuple[str, str]] = [
    ("report_section", r"Report\s+section"),
    ("description_and_why_important",
     rf"Description\s+of\s+issue\s+and\s+why\s+(?:the\s+)?{_G}\s+has\s+identified\s+it\s+as\s+important"),
    ("eag_alternative_approach",
     rf"What\s+alternative\s+approach\s+has\s+(?:the\s+)?{_G}\s+suggested\??"),
    ("expected_effect_on_cost_effectiveness",
     r"What\s+is\s+the\s+expected\s+effect\s+on\s+the\s+cost[-\s]*effectiveness\s+estimates\??"),
    ("additional_evidence_that_would_resolve",
     r"What\s+additional\s+evidence\s+or\s+analyses\s+might\s+help\s+to\s+resolve\s+this\s+key\s+issue\??"),
]

ISSUE_RE = re.compile(r"\bIssue\s+(\d+)\b[:.\s]*(.{0,120}?)(?=\s+Report\s+section\b)", re.I)
PAGE_MARK = re.compile(r"\x00PAGE(\d+)\x00")

# Domain is announced by the section heading that precedes a run of issues.
DOMAIN_RE = [
    (re.compile(r"decision problem", re.I), "decision_problem"),
    (re.compile(r"clinical effectiveness", re.I), "clinical_effectiveness"),
    (re.compile(r"cost[-\s]*effectiveness|economic", re.I), "cost_effectiveness"),
]

MAGNITUDE_RE = [
    (re.compile(r"\blarge\b", re.I), "large"),
    (re.compile(r"\bmoderate\b", re.I), "moderate"),
    (re.compile(r"\bsmall\b", re.I), "small"),
    (re.compile(r"\bminimal\b", re.I), "minimal"),
    (re.compile(r"cannot be quantified|unable to quantify", re.I), "cannot_be_quantified"),
    (re.compile(r"not (?:currently )?quantifi", re.I), "not_currently_quantified"),
    (re.compile(r"\bunknown\b|it is unknown", re.I), "unknown"),
]

ICER_NUM = re.compile(r"£\s?([\d,]{4,})")


@dataclass
class ParsedKeyIssue:
    issue_number: int
    issue_title: str
    page: int
    domain: str | None = None
    report_section: str | None = None
    description_and_why_important: str | None = None
    eag_alternative_approach: str | None = None
    expected_effect_on_cost_effectiveness: str | None = None
    additional_evidence_that_would_resolve: str | None = None
    icer_impact_magnitude: str | None = None
    icer_values_mentioned: list[str] = field(default_factory=list)

    def as_json(self) -> dict:
        return asdict(self)


def _join_pages(pages: list[dict]) -> str:
    """Concatenate a document's pages with recoverable page markers."""
    parts = []
    for p in sorted(pages, key=lambda x: x["page_number"]):
        parts.append(f"\x00PAGE{p['page_number']}\x00" + p["text"])
    return "\n".join(parts)


def _page_at(text: str, pos: int) -> int:
    marks = [(m.start(), int(m.group(1))) for m in PAGE_MARK.finditer(text[:pos + 1])]
    return marks[-1][1] if marks else 0


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", PAGE_MARK.sub(" ", s)).strip()


def parse_key_issues(pages: list[dict]) -> list[ParsedKeyIssue]:
    """Extract every key issue from one document's pages."""
    raw = _join_pages(pages)
    flat = re.sub(r"[ \t]*\n[ \t]*", " ", raw)  # keep page markers, drop line breaks

    out: list[ParsedKeyIssue] = []
    starts = [(m.start(), int(m.group(1)), _norm(m.group(2))) for m in ISSUE_RE.finditer(flat)]
    for idx, (pos, num, title) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else min(len(flat), pos + 9000)
        chunk = flat[pos:end]

        issue = ParsedKeyIssue(issue_number=num, issue_title=title, page=_page_at(flat, pos))

        # Locate each label, then take the text up to the next label.
        found: list[tuple[int, int, str]] = []
        for fieldname, pat in LABELS:
            m = re.search(pat, chunk, re.I)
            if m:
                found.append((m.start(), m.end(), fieldname))
        found.sort()
        for k, (s0, e0, fieldname) in enumerate(found):
            stop = found[k + 1][0] if k + 1 < len(found) else len(chunk)
            setattr(issue, fieldname, _norm(chunk[e0:stop]) or None)

        # Domain from the NEAREST preceding "summary of the EAG's key issues"
        # heading - not the first pattern that happens to appear in the text,
        # which picks up incidental mentions inside the previous issue's body.
        before = flat[:pos]
        heads = list(re.finditer(r"summary of (?:the )?(?:ERG|EAG)(?:'|\u2019)?s? key issues",
                                 before, re.I))
        if heads:
            lead = _norm(before[max(0, heads[-1].start() - 90):heads[-1].start()])
            for rx, label in DOMAIN_RE:
                if rx.search(lead):
                    issue.domain = label
                    break

        eff = issue.expected_effect_on_cost_effectiveness or ""
        for rx, label in MAGNITUDE_RE:
            if rx.search(eff):
                issue.icer_impact_magnitude = label
                break
        issue.icer_values_mentioned = ICER_NUM.findall(eff)

        if issue.description_and_why_important:
            out.append(issue)
    return out
