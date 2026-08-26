"""Page-level text extractors for supported document types.

Extractors receive an *extended-length* path (str) and read bytes themselves,
returning a list of normalized page texts (1-indexed).

Milestone 1 only performs native text extraction. OCR is intentionally NOT
performed; image-only pages are reported upstream as needing OCR.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser

try:  # PyMuPDF exposes both names depending on version.
    import fitz  # type: ignore
except ImportError:  # pragma: no cover
    import pymupdf as fitz  # type: ignore


def _normalize(raw: str) -> str:
    raw = raw.replace("\x00", "")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in raw.split("\n")]
    out: list[str] = []
    blank = 0
    for ln in lines:
        if not ln.strip():
            blank += 1
            if blank <= 2:
                out.append("")
        else:
            blank = 0
            out.append(ln)
    return "\n".join(out).strip()


def _non_ws_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


@dataclass
class ExtractionResult:
    page_texts: list[str] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)
    low_text_pages: list[int] = field(default_factory=list)
    failed_pages: list[int] = field(default_factory=list)
    needs_ocr: bool = False
    ocr_performed: bool = False

    @property
    def page_count(self) -> int:
        return len(self.page_texts)


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def extract_pdf(long_path: str, low_text_nws: int) -> ExtractionResult:
    with open(long_path, "rb") as fh:
        data = fh.read()
    res = ExtractionResult()
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        page_count = doc.page_count
        empty: list[int] = []
        low: list[int] = []
        failed: list[int] = []
        texts: list[str] = []
        for i in range(page_count):
            try:
                text = _normalize(doc[i].get_text())
            except Exception:
                failed.append(i + 1)
                text = ""
            texts.append(text)
            n = _non_ws_len(text)
            if n <= 0:
                empty.append(i + 1)
            elif n < low_text_nws:
                low.append(i + 1)
        res.page_texts = texts
        res.empty_pages = empty
        res.low_text_pages = low
        res.failed_pages = failed
    finally:
        doc.close()
    _finalize_flags(res)
    return res


def _finalize_flags(res: ExtractionResult) -> None:
    page_count = res.page_count
    empty_count = len(res.empty_pages)
    if page_count > 0:
        empty_fraction = empty_count / page_count
    else:
        empty_fraction = 0.0
    # OCR is only required where a meaningful share of pages yield *no* text
    # (image-only / scanned pages). Short-but-recovered text is not OCR-worthy.
    res.needs_ocr = empty_fraction >= 0.5
    res.ocr_performed = False


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
_BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "section", "article", "header", "footer", "td", "th", "blockquote",
    "ul", "ol", "table", "pre",
}


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._in_script_or_style = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head", "title"):
            self._in_script_or_style = True
        if tag in ("script", "style"):
            return
        if tag in _BLOCK_TAGS and self._parts and not self._parts[-1].endswith("\n"):
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head"):
            self._in_script_or_style = False
        if tag in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            if self._parts and not self._parts[-1].endswith("\n"):
                self._parts.append("\n")

    def handle_data(self, data):
        if self._in_script_or_style:
            return
        self._parts.append(data)


def extract_html(long_path: str, low_text_nws: int) -> ExtractionResult:
    raw = _read_text(long_path)
    parser = _HTMLTextParser()
    try:
        parser.feed(raw)
    except Exception:
        pass
    text = _normalize("".join(parser._parts))
    n = _non_ws_len(text)
    res = ExtractionResult(page_texts=[text])
    if n <= 0:
        res.empty_pages = [1]
    elif n < low_text_nws:
        res.low_text_pages = [1]
    _finalize_flags(res)
    return res


# ---------------------------------------------------------------------------
# Plain text: txt / csv / json
# ---------------------------------------------------------------------------
def extract_text(long_path: str, low_text_nws: int) -> ExtractionResult:
    return _single_page(extract_text_content(long_path), low_text_nws)


def extract_text_content(long_path: str) -> str:
    return _read_text(long_path)


def extract_csv(long_path: str, low_text_nws: int) -> ExtractionResult:
    raw = _read_text(long_path)
    reader = csv.reader(io.StringIO(raw))
    rows = ["\t".join(row) for row in reader if any(cell.strip() for cell in row)]
    return _single_page("\n".join(rows), low_text_nws)


def extract_json(long_path: str, low_text_nws: int) -> ExtractionResult:
    raw = _read_text(long_path)
    try:
        obj = json.loads(raw)
        text = json.dumps(obj, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        text = _normalize(raw)
    return _single_page(text, low_text_nws)


def _single_page(text: str, low_text_nws: int) -> ExtractionResult:
    text = _normalize(text)
    n = _non_ws_len(text)
    res = ExtractionResult(page_texts=[text])
    if n <= 0:
        res.empty_pages = [1]
    elif n < low_text_nws:
        res.low_text_pages = [1]
    _finalize_flags(res)
    return res


# ---------------------------------------------------------------------------
# Office: docx / xlsx via zipfile + elementtree (stdlib, dependency-free)
# ---------------------------------------------------------------------------
_XMLNS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def extract_docx(long_path: str, low_text_nws: int) -> ExtractionResult:
    paragraphs: list[str] = []
    with zipfile.ZipFile(long_path) as zf:
        xml = zf.read("word/document.xml")
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    for para in _iter_elements(root, f"{{{_XMLNS_W}}}p"):
        texts = [_get_text(t) for t in _iter_elements(para, f"{{{_XMLNS_W}}}t")]
        line = "".join(texts)
        if line.strip():
            paragraphs.append(line)
    return _single_page("\n".join(paragraphs), low_text_nws)


def _get_text(elem) -> str:
    return elem.text or ""


def _iter_elements(elem, tag: str):
    if elem.tag == tag:
        yield elem
    for child in list(elem):
        yield from _iter_elements(child, tag)


def _workbook_sheets(zf) -> list[tuple[str, str, str]]:
    """Return [(sheet_name, state, worksheet_path)] in workbook order.

    Sheet order and visibility live in xl/workbook.xml; the mapping from a
    sheet's r:id to its XML part lives in xl/_rels/workbook.xml.rels. Reading
    both keeps sheets in the order a person sees them, and lets hidden sheets
    be identified rather than silently concatenated with the rest.
    """
    import xml.etree.ElementTree as ET

    MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    RELNS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

    rels: dict[str, str] = {}
    try:
        rroot = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        for rel in rroot:
            target = rel.attrib.get("Target", "")
            if "worksheets/" in target:
                rels[rel.attrib.get("Id", "")] = "xl/" + target.lstrip("/").removeprefix("xl/")
    except KeyError:
        pass

    out: list[tuple[str, str, str]] = []
    try:
        wroot = ET.fromstring(zf.read("xl/workbook.xml"))
    except KeyError:
        return out
    for sheets in _iter_elements(wroot, MAIN + "sheets"):
        for sh in list(sheets):
            name = sh.attrib.get("name", "")
            state = sh.attrib.get("state", "visible") or "visible"
            path = rels.get(sh.attrib.get(RID, ""))
            if path:
                out.append((name, state, path))
    return out


def extract_xlsx(long_path: str, low_text_nws: int,
                 include_hidden: bool = False) -> ExtractionResult:
    """One page per visible worksheet.

    Flattening a whole workbook into a single page made costing templates
    unusable - one NICE resource-impact template produced 1.5 million
    characters of "page 1", which defeats page-level citation and exceeds any
    context window. Hidden sheets hold analyst scratch data (one is 2,096 x 194
    cells) and are skipped; pass include_hidden=True to keep them.
    """
    res = ExtractionResult()
    with zipfile.ZipFile(long_path) as zf:
        names = zf.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            shared = _parse_shared_strings(zf.read("xl/sharedStrings.xml"))

        sheets = _workbook_sheets(zf)
        if not sheets:  # malformed workbook: fall back to file order
            sheets = [("", "visible", n) for n in sorted(
                n for n in names if n.startswith("xl/worksheets/") and n.endswith(".xml"))]

        for name, state, path in sheets:
            if not include_hidden and state != "visible":
                continue
            try:
                rows = _parse_sheet(zf.read(path), shared)
            except KeyError:
                continue
            body = "\n".join(rows)
            header = f"--- SHEET: {name} ---\n" if name else ""
            text = _normalize(header + body)
            if not _non_ws_len(text):
                continue
            res.page_texts.append(text)
            idx = len(res.page_texts)
            if _non_ws_len(text) < low_text_nws:
                res.low_text_pages.append(idx)

    if not res.page_texts:  # every sheet empty - keep one empty page
        return _single_page("", low_text_nws)
    _finalize_flags(res)
    return res


def _parse_shared_strings(xml: bytes) -> list[str]:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    items: list[str] = []
    for si in list(root):
        text_parts = [t.text or "" for t in _iter_elements(si, ns + "t")]
        items.append("".join(text_parts))
    return items


def _parse_sheet(xml: bytes, shared: list[str]) -> list[str]:
    import xml.etree.ElementTree as ET

    NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    root = ET.fromstring(xml)
    cells: dict[int, list[dict]] = {}
    for row in _iter_elements(root, NS + "row"):
        rnum = int(row.attrib.get("r", "0") or "0")
        row_cells: list[dict] = []
        for c in _iter_elements(row, NS + "c"):
            t = c.attrib.get("t", "n")
            v = None
            for vnode in _iter_elements(c, NS + "v"):
                v = vnode.text
                break
            if v is None:
                for isn in _iter_elements(c, NS + "is"):
                    texts = "".join((cc.text or "") for cc in _iter_elements(isn, NS + "t"))
                    if texts:
                        v = texts
            if v is not None:
                if t == "s" and v.isdigit() and 0 <= int(v) < len(shared):
                    value = shared[int(v)]
                elif t == "inlineStr":
                    value = v
                else:
                    value = v
                row_cells.append((int(c.attrib.get("r", "0") and _col_index(c.attrib.get("r", "")) or -1), value))
        cells[rnum] = row_cells
    rows_out: list[str] = []
    for rnum in sorted(cells):
        row = [val for _, val in sorted(cells[rnum], key=lambda x: x[0])]
        if any(str(v).strip() for v in row):
            rows_out.append("\t".join(str(v) for v in row))
    return rows_out


def _col_index(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return idx


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _read_text(long_path: str) -> str:
    with open(long_path, "rb") as fh:
        data = fh.read()
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def extract_dispatch(file_type: str, long_path: str, low_text_nws: int) -> ExtractionResult:
    """Dispatch to the correct extractor; never called for unknown types."""
    if file_type == "pdf":
        return extract_pdf(long_path, low_text_nws)
    if file_type == "html":
        return extract_html(long_path, low_text_nws)
    if file_type == "txt":
        return extract_text(long_path, low_text_nws)
    if file_type == "csv":
        return extract_csv(long_path, low_text_nws)
    if file_type == "json":
        return extract_json(long_path, low_text_nws)
    if file_type == "docx":
        return extract_docx(long_path, low_text_nws)
    if file_type == "xlsx":
        return extract_xlsx(long_path, low_text_nws)
    raise ValueError(f"unsupported file type: {file_type}")