"""Layout-aware table extraction from source PDFs.

Supersedes the heuristic reconstruction in :mod:`table_blocks`, which had to
infer table shape from flattened text because the source PDFs were absent.
With the PDFs available, MuPDF recovers the real cell grid, which fixes the
dominant failure of the text-only approach: a blank cell produces no text, so
linear extraction silently shifts every later cell in that row left. Here a
blank cell is an empty string in its correct column.

Two table shapes matter:

* **economic results** - a header row naming an ICER/QALY column, then one row
  per technology. Yields ``IcerEstimate`` records.
* **key-issue pro-forma** - a two-column table whose left cells are the fixed
  EAG/ERG labels. Yields ``KeyIssue`` records.

Redaction stays first-class: asterisk and apostrophe runs mean the number
existed and mattered, and are reported as redacted rather than dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

try:
    import pymupdf
except ImportError:  # pragma: no cover - exercised only without the dep
    pymupdf = None

REDACT_RE = re.compile(r"^\s*(?:\*{2,}|'{3,}|’{3,})\s*$")
ICER_COL_RE = re.compile(r"icer|£\s*/\s*qaly|cost per qaly|incremental cost.effectiveness", re.I)
MONEY_RE = re.compile(r"^\s*£?\s*-?[\d,]+(?:\.\d+)?\s*$")
DOMINANT_RE = re.compile(r"^\s*(dominant|dominated|extendedly dominated)\s*$", re.I)
CAPTION_RE = re.compile(r"(table\s+(?:\d+[a-z]?|[A-Z])\b[^\n]{0,140})", re.I)

KEY_ISSUE_LABELS = {
    "report_section": re.compile(r"^report\s+section", re.I),
    "description_and_why_important": re.compile(r"^description\s+of\s+issue", re.I),
    "eag_alternative_approach": re.compile(r"^what\s+alternative\s+approach", re.I),
    "expected_effect_on_cost_effectiveness": re.compile(r"^what\s+is\s+the\s+expected\s+effect", re.I),
    "additional_evidence_that_would_resolve": re.compile(r"^what\s+additional\s+evidence", re.I),
}
ISSUE_HDR_RE = re.compile(r"\bIssue\s+(\d+)\b[:.\s]*(.{0,120})", re.I)

_PRICE_BASIS = (
    (re.compile(r"list price", re.I), "list_price"),
    (re.compile(r"\b(pas|patient access scheme|commercial arrangement|"
                r"commercial access agreement|discounted price|revised price)\b", re.I),
     "commercial_arrangement"),
    (re.compile(r"confidential.{0,20}(comparator|discount)", re.I),
     "confidential_comparator_discount"),
)
_OWNER = (
    (re.compile(r"\bcompany\b|\bCS\b", re.I), "company"),
    (re.compile(r"\bER?A?G\b|external assessment|evidence review group", re.I), "eag_erg"),
    (re.compile(r"committee", re.I), "committee_preferred"),
    (re.compile(r"scenario|sensitivity", re.I), "scenario"),
)


@dataclass
class Cell:
    raw: str
    value: float | None = None
    redacted: bool = False
    is_dominant: bool = False
    blank: bool = False

    def as_json(self) -> dict:
        return asdict(self)


@dataclass
class EconTable:
    page: int
    caption: str
    headers: list[str]
    rows: list[tuple[str, list[Cell]]]
    icer_column: int | None
    price_basis: str | None
    base_case_owner: str | None

    def as_json(self) -> dict:
        return {
            "page": self.page, "caption": self.caption, "headers": self.headers,
            "icer_column": self.icer_column, "price_basis": self.price_basis,
            "base_case_owner": self.base_case_owner,
            "rows": [{"label": l, "cells": [c.as_json() for c in cs]} for l, cs in self.rows],
        }


@dataclass
class IssueTable:
    page: int
    issue_number: int | None
    issue_title: str
    fields: dict = field(default_factory=dict)

    def as_json(self) -> dict:
        return asdict(self)


def parse_cell(raw: str | None) -> Cell:
    s = "" if raw is None else raw.replace("\n", " ").strip()
    if not s:
        return Cell(raw="", blank=True)
    if REDACT_RE.match(s):
        return Cell(raw=s, redacted=True)
    if DOMINANT_RE.match(s):
        return Cell(raw=s, is_dominant=s.lower().startswith("dominant"))
    if MONEY_RE.match(s):
        try:
            return Cell(raw=s, value=float(s.replace("£", "").replace(",", "").strip()))
        except ValueError:
            pass
    return Cell(raw=s)


def _classify(text: str, table: tuple) -> str | None:
    for rx, label in table:
        if rx.search(text):
            return label
    return None


def _caption_above(page, bbox) -> str:
    """Nearest 'Table N ...' line in the band immediately above the table."""
    x0, y0, x1, y1 = bbox
    band = pymupdf.Rect(max(0, x0 - 30), max(0, y0 - 90), x1 + 30, y0 + 2)
    txt = page.get_text("text", clip=band) or ""
    hits = CAPTION_RE.findall(txt)
    return re.sub(r"\s+", " ", hits[-1]).strip() if hits else ""


def _is_key_issue_grid(grid: list[list]) -> bool:
    if not grid or max(len(r) for r in grid) != 2:
        return False
    left = [(r[0] or "").strip() for r in grid if r and r[0]]
    return sum(1 for c in left for rx in KEY_ISSUE_LABELS.values() if rx.match(c)) >= 2


def extract_from_page(page, page_number: int) -> tuple[list[EconTable], list[IssueTable]]:
    econ: list[EconTable] = []
    issues: list[IssueTable] = []
    try:
        found = page.find_tables()
    except Exception:  # noqa: BLE001 - a malformed page must not stop the run
        return econ, issues

    page_text = page.get_text("text") or ""
    for t in found.tables:
        grid = t.extract()
        if not grid or len(grid) < 2:
            continue
        width = max(len(r) for r in grid)
        if width < 2:
            continue

        if _is_key_issue_grid(grid):
            fields: dict = {}
            for row in grid:
                if len(row) < 2:
                    continue
                lbl = (row[0] or "").replace("\n", " ").strip()
                val = (row[1] or "").replace("\n", " ").strip()
                for name, rx in KEY_ISSUE_LABELS.items():
                    if rx.match(lbl):
                        fields[name] = re.sub(r"\s+", " ", val)
            if fields:
                cap = _caption_above(page, t.bbox)
                m = ISSUE_HDR_RE.search(cap) or ISSUE_HDR_RE.search(page_text)
                issues.append(IssueTable(
                    page=page_number,
                    issue_number=int(m.group(1)) if m else None,
                    issue_title=re.sub(r"\s+", " ", m.group(2)).strip() if m else "",
                    fields=fields,
                ))
            continue

        headers = [(c or "").replace("\n", " ").strip() for c in grid[0]]
        headers += [""] * (width - len(headers))
        icer_col = next((i for i, h in enumerate(headers) if ICER_COL_RE.search(h)), None)
        if icer_col is None:
            continue

        caption = _caption_above(page, t.bbox)
        rows: list[tuple[str, list[Cell]]] = []
        for raw_row in grid[1:]:
            row = list(raw_row) + [None] * (width - len(raw_row))
            label = (row[0] or "").replace("\n", " ").strip()
            if not label or label.lower().startswith(("key:", "source:", "abbrev", "note")):
                continue
            rows.append((re.sub(r"\s+", " ", label), [parse_cell(c) for c in row[1:]]))
        if not rows:
            continue

        ctx = caption + " " + page_text[:400]
        econ.append(EconTable(
            page=page_number, caption=caption, headers=headers, rows=rows,
            icer_column=icer_col, price_basis=_classify(ctx, _PRICE_BASIS),
            base_case_owner=_classify(ctx, _OWNER),
        ))
    return econ, issues


def extract_from_pdf(path: str, max_pages: int | None = None):
    """Yield (page_number, econ_tables, issue_tables) for every page."""
    if pymupdf is None:
        raise RuntimeError("pymupdf is required for PDF table extraction")
    doc = pymupdf.open(path)
    try:
        for i, page in enumerate(doc):
            if max_pages and i >= max_pages:
                break
            econ, issues = extract_from_page(page, i + 1)
            if econ or issues:
                yield i + 1, econ, issues
    finally:
        doc.close()
