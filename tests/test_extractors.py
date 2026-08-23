"""Tests for page-level text extraction and quality flags."""

from __future__ import annotations

import json

import pytest

from hta_predictor import extractors


def test_extract_pdf_page_texts_and_count(tmp_path, make_pdf):
    p = str(tmp_path / "doc.pdf")
    make_pdf(p, ["Page one text that is reasonably long", "Page two text also reasonably long and longer"])
    res = extractors.extract_pdf(p, 25)
    assert res.page_count == 2
    assert "Page one" in res.page_texts[0]
    assert "Page two" in res.page_texts[1]
    assert res.empty_pages == []
    assert res.needs_ocr is False


def test_extract_pdf_preserves_empty_pages(tmp_path, make_pdf):
    p = str(tmp_path / "doc.pdf")
    make_pdf(p, ["Some text that is long enough for page one", None, "More text after a blank page"])
    res = extractors.extract_pdf(p, 25)
    assert res.page_count == 3
    assert res.page_texts[1] == ""
    assert res.empty_pages == [2]
    assert res.needs_ocr is False  # only 1 of 3 pages empty


def test_extract_pdf_scanned_document_flags_ocr(tmp_path, make_pdf):
    p = str(tmp_path / "scan.pdf")
    make_pdf(p, [None, None, None])  # image-only pages
    res = extractors.extract_pdf(p, 25)
    assert res.needs_ocr is True
    assert res.ocr_performed is False


def test_extract_pdf_low_text_detection(tmp_path, make_pdf):
    p = str(tmp_path / "doc.pdf")
    make_pdf(p, ["Hi", "A much longer page of text for the second page here"])
    res = extractors.extract_pdf(p, 25)
    assert res.low_text_pages == [1]
    assert res.needs_ocr is False


def test_extract_pdf_corrupt_raises(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"this is not a pdf at all")
    with pytest.raises(Exception):
        extractors.extract_pdf(str(tmp_path / "bad.pdf"), 25)


def test_extract_html_text(build_source, tmp_path):
    src = build_source({"a.html": "<html><head><title>T</title></head><body><p>Hello</p><p>World</p></body></html>"})
    path = tmp_path / "src" / "a.html"
    res = extractors.extract_html(str(path), 25)
    assert res.page_count == 1
    assert "Hello" in res.page_texts[0]
    assert "World" in res.page_texts[0]


def test_extract_txt_csv_json(build_source, tmp_path):
    src = build_source(
        {
            "a.txt": "alpha\nbeta",
            "b.csv": "x,y\n1,2",
            "c.json": '{"k": [1,2]}',
        }
    )
    base = tmp_path / "src"
    txt = extractors.extract_text(str(base / "a.txt"), 25)
    assert "alpha" in txt.page_texts[0]
    csv_res = extractors.extract_csv(str(base / "b.csv"), 25)
    assert "\t" in csv_res.page_texts[0]
    json_res = extractors.extract_json(str(base / "c.json"), 25)
    parsed = json.loads(json_res.page_texts[0])
    assert parsed == {"k": [1, 2]}


def test_extract_docx(tmp_path, make_docx):
    p = tmp_path / "d.docx"
    make_docx(p, ["First paragraph", "Second paragraph"])
    res = extractors.extract_docx(str(p), 25)
    assert "First paragraph" in res.page_texts[0]
    assert "Second paragraph" in res.page_texts[0]


def test_extract_xlsx(tmp_path, make_xlsx):
    p = tmp_path / "e.xlsx"
    make_xlsx(
        p,
        rows=[(1, [("A1", "s", 0), ("B1", None, "5")])],
        shared_strings=["Alpha"],
    )
    res = extractors.extract_xlsx(str(p), 25)
    assert "Alpha" in res.page_texts[0]
    assert "5" in res.page_texts[0]


def test_dispatch_unknown_raises():
    with pytest.raises(ValueError):
        extractors.extract_dispatch("mp4", "x.mp4", 25)