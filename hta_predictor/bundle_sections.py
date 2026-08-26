"""Segment a NICE committee-papers bundle into its constituent documents.

A committee-papers PDF is not one document. TA875's is a 538-page bundle whose
contents page lists seven parts, each authored by a different party and each
sitting at a different point in the appraisal timeline:

    1. Company submission from Novo Nordisk
    2. Clarification questions and company responses
    3. Patient / professional / NHS organisation submissions
    4. Evidence Review Group report
    5. ERG report - factual accuracy check
    6. Technical engagement response from company
    7. Technical engagement responses and statements from experts

Treating the whole bundle as one ``eag_erg_report`` mislabels every value drawn
from it: a company-authored figure gets ``asserted_by: eag_erg``, and the
company-vs-EAG contrast - which is a real predictive signal - collapses.

Segmentation uses the running header, which changes at each part boundary and
is far more reliable than the contents page (which carries no page numbers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

# (regex on the running header, schema DocumentType, schema stage, Asserter)
SECTION_RULES: list[tuple[re.Pattern, str, str, str]] = [
    (re.compile(r"company evidence submission", re.I),
     "company_submission_document_b", "submission", "company"),
    (re.compile(r"clarification questions?", re.I),
     "clarification_questions_and_responses", "clarification", "company"),
    (re.compile(r"(patient|professional) organisation submission", re.I),
     "stakeholder_submission", "eag_assessment", "patient_organisation"),
    (re.compile(r"nhs england submission", re.I),
     "nhs_england_submission", "eag_assessment", "nhs_england"),
    (re.compile(r"factual accuracy check", re.I),
     "eag_erg_factual_accuracy_check", "eag_assessment", "eag_erg"),
    (re.compile(r"(evidence review group|external assessment group|ERG|EAG)\s*(report|-)", re.I),
     "eag_erg_report", "eag_assessment", "eag_erg"),
    (re.compile(r"technical engagement response", re.I),
     "technical_engagement_response", "technical_engagement", "company"),
    (re.compile(r"expert (statement|personal perspective)", re.I),
     "expert_statement", "technical_engagement", "clinical_expert"),
]

# Stages whose content precedes any committee view, so values drawn from them
# are safe to use as model features.
PRE_DECISION_STAGES = frozenset({
    "pre_referral", "scoping", "submission", "clarification",
    "eag_assessment", "technical_engagement",
})


@dataclass
class Section:
    start_page: int
    end_page: int
    document_type: str
    stage: str
    asserted_by: str
    header: str

    @property
    def is_pre_decision(self) -> bool:
        return self.stage in PRE_DECISION_STAGES

    def contains(self, page: int) -> bool:
        return self.start_page <= page <= self.end_page

    def as_json(self) -> dict:
        d = asdict(self)
        d["is_pre_decision"] = self.is_pre_decision
        return d


def _header_lines(text: str, n: int = 3) -> str:
    """The first *n* non-empty lines - where a running header lives."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(line)
        if len(out) >= n:
            break
    return " ".join(out)


def _classify_header(head: str) -> tuple[str, str, str] | None:
    """Classify a page head, rejecting phrases that occur inside prose.

    Interior pages of a section often carry no running header at all - they
    open with a page number and run straight into body text. That body text
    routinely names other parts of the bundle ("...requested in clarification
    question A2..."), which a naive search reads as a section boundary.

    A running header is a title: it has no sentence break before the phrase.
    Prose does. That single test separates them reliably.
    """
    for rx, dtype, stage, who in SECTION_RULES:
        m = rx.search(head)
        if not m:
            continue
        if re.search(r"[.?!]\s+\S", head[:m.start()]):
            continue          # a sentence ended before this - body text
        return dtype, stage, who
    return None


def segment(pages: dict[int, str], head_chars: int = 400,
            min_run: int = 4) -> list[Section]:
    """Split a bundle into sections using the running header of each page.

    *pages* maps page number to page text. Returns sections in page order,
    each spanning until the next recognised boundary.

    A constituent document is never one or two pages long, so any run shorter
    than *min_run* is a false boundary - the phrase was matched in body text
    rather than a running header - and is absorbed into the preceding section.
    Without this the tail of a bundle shreds into dozens of one-page sections.
    """
    marks: list[tuple[int, str, str, str, str]] = []
    current: str | None = None
    for pno in sorted(pages):
        head = re.sub(r"\s+", " ", _header_lines(pages[pno]))[:head_chars]
        hit = _classify_header(head)
        if hit and hit[0] != current:
            current = hit[0]
            marks.append((pno, *hit, head[:90]))

    last = max(pages) if pages else 0
    spans = []
    for i, (pno, dtype, stage, who, head) in enumerate(marks):
        end = marks[i + 1][0] - 1 if i + 1 < len(marks) else last
        spans.append([pno, end, dtype, stage, who, head])

    # Drop short runs into the previous section, then merge neighbours that
    # ended up with the same type.
    kept: list[list] = []
    for sp in spans:
        if kept and (sp[1] - sp[0] + 1) < min_run:
            kept[-1][1] = sp[1]
            continue
        kept.append(sp)
    merged: list[list] = []
    for sp in kept:
        if merged and merged[-1][2] == sp[2]:
            merged[-1][1] = sp[1]
            continue
        merged.append(sp)

    return [Section(start_page=a, end_page=b, document_type=t, stage=st,
                    asserted_by=w, header=h) for a, b, t, st, w, h in merged]


def section_for_page(sections: list[Section], page: int) -> Section | None:
    for s in sections:
        if s.contains(page):
            return s
    return None
