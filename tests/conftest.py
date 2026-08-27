"""Shared fixtures for building synthetic ingestion sources."""

from __future__ import annotations

import json
import zipfile

import pytest

try:
    import fitz
except ImportError:  # pragma: no cover
    import pymupdf as fitz


@pytest.fixture(autouse=True)
def _patch_verification_config(monkeypatch):
    """Ensure GEMINI config vars have sensible defaults for unit tests."""
    import hta_predictor.config as _cfg
    monkeypatch.setattr(_cfg, "GEMINI_API_KEY", _cfg.GEMINI_API_KEY or "test-key")
    monkeypatch.setattr(_cfg, "GEMINI_PRIMARY_MODEL", _cfg.GEMINI_PRIMARY_MODEL or "primary")
    monkeypatch.setattr(_cfg, "GEMINI_SECONDARY_MODEL", _cfg.GEMINI_SECONDARY_MODEL or "secondary")
    monkeypatch.setattr(_cfg, "GEMINI_JUDGE_MODEL", _cfg.GEMINI_JUDGE_MODEL or "judge")
    # Also patch imported names in modules that use `from .config import ...`
    import hta_predictor.verification_engine as _eng
    monkeypatch.setattr(_eng, "GEMINI_PRIMARY_MODEL", _cfg.GEMINI_PRIMARY_MODEL)
    monkeypatch.setattr(_eng, "GEMINI_SECONDARY_MODEL", _cfg.GEMINI_SECONDARY_MODEL)
    monkeypatch.setattr(_eng, "GEMINI_JUDGE_MODEL", _cfg.GEMINI_JUDGE_MODEL)
    import hta_predictor.verification_client as _cli
    monkeypatch.setattr(_cli, "GEMINI_API_KEY", _cfg.GEMINI_API_KEY)


@pytest.fixture
def make_pdf():
    """Return a callable that writes a PDF with the given page texts.

    Use ``None`` to create a page with no text (empty / image-only).
    """

    def _make(path, page_texts, *, short_threshold=25):
        doc = fitz.open()
        for text in page_texts:
            page = doc.new_page(width=595, height=842)
            if text is not None and text.strip():
                page.insert_text((72, 72), text, fontsize=11)
        doc.save(path)
        doc.close()
        return path

    return _make


@pytest.fixture
def build_source(tmp_path):
    """Build a synthetic source tree; returns its absolute path."""

    def _build(struct):
        root = tmp_path / "src"
        root.mkdir(exist_ok=True)
        _write_nodes(root, struct)
        return str(root)

    return _build


def _write_nodes(base, node):
    for name, value in node.items():
        if name.endswith("/"):  # directory
            d = base / name
            d.mkdir(parents=True, exist_ok=True)
            _write_nodes(d, value)
        else:
            path = base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value if isinstance(value, bytes) else str(value).encode("utf-8"))


@pytest.fixture
def make_docx(tmp_path):
    def _make(path, paragraphs):
        xml = (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><w:body>'
        )
        for para in paragraphs:
            xml += f"<w:p><w:r><w:t>{para}</w:t></w:r></w:p>"
        xml += "</w:body></w:document>"
        with zipfile.ZipFile(str(path), "w") as zf:
            zf.writestr("word/document.xml", xml)
        return str(path)

    return _make


@pytest.fixture
def make_xlsx(tmp_path):
    def _make(path, rows, shared_strings):
        sst = (
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            + "".join(f"<si><t>{text}</t></si>" for text in shared_strings)
            + "</sst>"
        )
        sheet_rows = []
        for r in rows:
            rnum, cells = r
            tags = []
            for ref, typ, val in cells:
                if typ == "s":
                    tags.append(f'<c r="{ref}" t="s"><v>{val}</v></c>')
                elif typ == "inline":
                    tags.append(f'<c r="{ref}" t="inlineStr"><is><t>{val}</t></is></c>')
                else:
                    tags.append(f'<c r="{ref}"><v>{val}</v></c>')
            sheet_rows.append(f'<row r="{rnum}">{"".join(tags)}</row>')
        sheet = (
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
        )
        with zipfile.ZipFile(str(path), "w") as zf:
            zf.writestr("xl/sharedStrings.xml", sst)
            zf.writestr("xl/worksheets/sheet1.xml", sheet)
        return str(path)

    return _make