"""Worksheet-level extraction for NICE resource-impact templates.

The Milestone 1 XLSX extractor flattens an entire workbook into a single page
record - 1.5 million characters of "page 1" for a costing template. That breaks
the page-level citation the pipeline depends on and exceeds any context window,
so those files are effectively unreadable.

Here each *visible* worksheet becomes its own page. Hidden sheets are skipped:
in NICE templates they hold analyst scratch data (one is 2,096 x 194 cells) and
carry no reportable content. Blank rows and trailing empty columns are trimmed
so a sheet's real extent, not its formatting extent, is what gets emitted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

try:
    import openpyxl
except ImportError:  # pragma: no cover
    openpyxl = None

# Sheets whose content is never reportable, matched case-insensitively.
SKIP_TITLES = re.compile(r"^(sheet\d*|lookup|dropdowns?|lists?|data\s*val)", re.I)
MAX_COLS = 60
MAX_ROWS = 600


@dataclass
class SheetPage:
    sheet_index: int
    sheet_name: str
    rows: int
    cols: int
    text: str

    def as_json(self) -> dict:
        return asdict(self)


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def extract_sheets(path: str, include_hidden: bool = False) -> list[SheetPage]:
    """One page per visible worksheet, tab-separated, blank rows trimmed."""
    if openpyxl is None:
        raise RuntimeError("openpyxl is required for worksheet extraction")
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out: list[SheetPage] = []
    try:
        for idx, ws in enumerate(wb.worksheets, start=1):
            if not include_hidden and ws.sheet_state != "visible":
                continue
            if SKIP_TITLES.match(ws.title.strip()):
                continue

            lines: list[str] = []
            ncols = 0
            for r, row in enumerate(ws.iter_rows(values_only=True)):
                if r >= MAX_ROWS:
                    break
                cells = [_fmt(c) for c in row[:MAX_COLS]]
                while cells and not cells[-1]:
                    cells.pop()
                if not cells:
                    continue
                ncols = max(ncols, len(cells))
                lines.append("\t".join(cells))
            if not lines:
                continue
            out.append(SheetPage(
                sheet_index=idx, sheet_name=ws.title, rows=len(lines), cols=ncols,
                text=f"--- SHEET: {ws.title} ---\n" + "\n".join(lines),
            ))
    finally:
        wb.close()
    return out
