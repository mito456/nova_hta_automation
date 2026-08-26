"""FALLBACK: recover economic result tables from flattened page text.

.. warning::
   Use :mod:`hta_predictor.pdf_tables` whenever the source PDF is available.
   This module infers table shape from text alone and cannot see blank cells,
   so a row with an empty cell silently shifts left and later values are
   attributed to the wrong column. Measured against the same document, this
   path claimed 149 ICER cells where the layout-aware parser found 65, and
   only 30% of its rows were column-aligned. It exists for documents whose
   source file is not available.


The source PDFs are not distributed with this repository, so tables cannot be
re-parsed with a layout-aware extractor. What *is* available is the flattened
text in pages.jsonl, where a table survives as: a run of short header lines,
then, per row, a row label followed by that row's cells in column order.

This module reconstructs those rows. It is deliberately conservative: a block
is only emitted when a recognisable economic header is found and at least one
row yields cells.

Redaction is first-class. A run of asterisks is a value the company withheld,
not a missing value - the number existed and drove the decision. It is
reported as ``redacted`` so downstream code can record
``redacted_commercial_in_confidence`` rather than collapsing it to null.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# A cell: money, plain number, redaction run, dominance, or an explicit blank.
_MONEY = r"£\s?-?[\d,]+(?:\.\d+)?"
_NUM = r"-?\d[\d,]*(?:\.\d+)?%?"
_REDACT = r"(?:\*{2,}|'{3,}|\u2019{3,})"
_WORD = r"[Dd]ominant|[Dd]ominated|[Nn]/?[Aa]|[Ee]xtendedly dominated"
CELL_RE = re.compile(rf"^\s*(?:{_MONEY}|{_NUM}|{_REDACT}|{_WORD})\s*$")

# Header tokens that mark an economic results table.
HEADER_HINTS = (
    "icer", "incr", "incremental", "total costs", "total qalys", "qalys",
    "lyg", "life year", "cost per", "£/qaly", "per qaly", "technologies",
)
ICER_COL_RE = re.compile(r"icer|£\s*/\s*qaly|cost per qaly", re.I)
CAPTION_RE = re.compile(r"^\s*table\s+(?:\d+[a-z]?|[A-Z])\b[:.]?\s*(.*)$", re.I)

_PRICE_BASIS = (
    (re.compile(r"list price", re.I), "list_price"),
    (re.compile(r"\b(pas|patient access scheme|commercial arrangement|"
                r"commercial access agreement|discounted|revised price)\b", re.I),
     "commercial_arrangement"),
    (re.compile(r"confidential.{0,20}(comparator|discount)", re.I),
     "confidential_comparator_discount"),
)


@dataclass
class TableCell:
    raw: str
    value: float | None = None
    redacted: bool = False
    is_dominant: bool = False
    currency: str | None = None

    def as_json(self) -> dict:
        return asdict(self)


REDACT_RUN = re.compile(r"(?:\*{2,}|'{3,}|\u2019{3,})")


@dataclass
class TableRow:
    label: str
    cells: list[TableCell] = field(default_factory=list)

    def as_json(self) -> dict:
        return {"label": self.label, "cells": [c.as_json() for c in self.cells]}


@dataclass
class TableBlock:
    page: int
    caption: str
    headers: list[str]
    rows: list[TableRow]
    icer_column: int | None
    price_basis: str | None

    def as_json(self) -> dict:
        return {
            "page": self.page,
            "caption": self.caption,
            "headers": self.headers,
            "icer_column": self.icer_column,
            "price_basis": self.price_basis,
            "rows": [r.as_json() for r in self.rows],
        }


def parse_cell(tok: str) -> TableCell:
    """Turn one flattened token into a typed cell."""
    raw = tok.strip()
    if re.fullmatch(_REDACT, raw):
        return TableCell(raw=raw, redacted=True)
    if re.fullmatch(_WORD, raw):
        return TableCell(raw=raw, is_dominant=bool(re.match(r"[Dd]ominant", raw)))
    currency = "GBP" if "£" in raw else None
    num = raw.replace("£", "").replace(",", "").replace("%", "").strip()
    try:
        return TableCell(raw=raw, value=float(num), currency=currency)
    except ValueError:
        return TableCell(raw=raw)


def _is_cell(line: str) -> bool:
    return bool(CELL_RE.match(line)) and line.strip() != ""


def _merge_headers(lines: list[str]) -> tuple[list[str], list[str]]:
    """Collapse the header run into column names.

    Returns (columns, trailing) where *trailing* is any tail of lines that
    carry no header signal - those belong to the first row label, not the
    header, and are handed back to the row reader.

    A header wraps across lines ("Total" / "costs (£)"). Only a small set of
    words opens a new column; everything else continues the current one.
    """
    OPENS = re.compile(r"^(Technolog|Intervention|Comparator|Strateg|Option|"
                       r"Treatment|Total|Incr\.?|Incremental|ICER)\b", re.I)
    SIGNAL = re.compile(r"[£%]|/|\bQALY|\bLYG|\bcost|\blife year|\bICER|\byear", re.I)

    # Peel off a tail with no header signal - it is the first row's label.
    trailing: list[str] = []
    body = list(lines)
    while body and not SIGNAL.search(body[-1]) and not OPENS.match(body[-1].strip()):
        trailing.insert(0, body.pop())

    cols: list[str] = []
    for ln in body:
        s2 = ln.strip()
        if not s2:
            continue
        if OPENS.match(s2) or not cols:
            cols.append(s2)
        else:
            cols[-1] += " " + s2
    return [re.sub(r"\s+", " ", c).strip() for c in cols], trailing


def find_price_basis(caption: str, context: str) -> str | None:
    for rx, label in _PRICE_BASIS:
        if rx.search(caption) or rx.search(context):
            return label
    return None


def extract_table_blocks(page_text: str, page_number: int) -> list[TableBlock]:
    """Recover economic result tables from one flattened page."""
    lines = page_text.split("\n")
    blocks: list[TableBlock] = []
    i = 0
    while i < len(lines):
        # Seed on a line naming an ICER-ish column.
        if not ICER_COL_RE.search(lines[i]) or _is_cell(lines[i]):
            i += 1
            continue

        # Walk back to the head of the header run (short, non-cell lines).
        start = i
        while start > 0:
            prev = lines[start - 1].strip()
            if not prev or _is_cell(prev) or len(prev) > 40:
                break
            start -= 1
        # Walk forward to the end of the header run.
        end = i
        while end + 1 < len(lines):
            nxt = lines[end + 1].strip()
            if not nxt or _is_cell(nxt) or len(nxt) > 40:
                break
            end += 1

        headers, trailing = _merge_headers(lines[start:end + 1])
        if len(headers) < 2 or not any(h.lower().startswith(tuple(HEADER_HINTS))
                                       or ICER_COL_RE.search(h) for h in headers):
            i = end + 1
            continue

        caption = ""
        for back in range(start - 1, max(-1, start - 8), -1):
            m = CAPTION_RE.match(lines[back])
            if m:
                caption = re.sub(r"\s+", " ", lines[back].strip())
                break

        # Read rows: a non-cell label (possibly wrapped), then a run of cells.
        rows: list[TableRow] = []
        j = end + 1
        label_buf: list[str] = [t.strip() for t in trailing if t.strip()]
        while j < len(lines):
            s = lines[j].strip()
            if not s:
                j += 1
                continue
            if s.lower().startswith(("key:", "source:", "abbrev", "note")) or CAPTION_RE.match(s):
                break
            if _is_cell(s):
                cells = []
                while j < len(lines) and (not lines[j].strip() or _is_cell(lines[j].strip())):
                    if lines[j].strip():
                        cells.append(parse_cell(lines[j].strip()))
                    j += 1
                label = re.sub(r"\s+", " ", " ".join(label_buf)).strip()
                if label and cells:
                    rows.append(TableRow(label=label, cells=cells))
                label_buf = []
                continue
            if len(s) > 90:
                break
            label_buf.append(s)
            # A genuine row label is a few short lines. More than that means we
            # have walked out of the table into surrounding prose - stop the
            # block rather than absorbing the paragraph as a label.
            if len(label_buf) > 4 or sum(len(x) for x in label_buf) > 120:
                break
            j += 1

        if rows:
            icer_col = next((k for k, h in enumerate(headers) if ICER_COL_RE.search(h)), None)
            ctx = "\n".join(lines[max(0, start - 10):end + 1])
            blocks.append(TableBlock(
                page=page_number, caption=caption, headers=headers, rows=rows,
                icer_column=icer_col, price_basis=find_price_basis(caption, ctx),
            ))
        i = max(j, end + 1)
    return blocks
