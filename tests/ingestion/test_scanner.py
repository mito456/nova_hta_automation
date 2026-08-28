"""Tests for the recursive scanner."""

from __future__ import annotations

from hta_predictor.scanner import scan_directory, resolve_content_root


def test_scanner_finds_supported_files(build_source):
    src = build_source(
        {
            "a.pdf": b"%PDF-1.4 fake",
            "sub/": {
                "b.html": "<p>hi</p>",
                "c.txt": "text",
            },
        }
    )
    records = scan_directory(src)
    rels = {r.relative_path for r in records}
    assert rels == {"a.pdf", "sub/b.html", "sub/c.txt"}


def test_scanner_ignores_system_files(build_source):
    src = build_source(
        {
            ".DS_Store": b"x",
            "a.pdf": b"%PDF",
            "sub/": {"real.txt": "ok", "~$lock.txt": b"x"},
            "__MACOSX/": {"._a.pdf": b"x"},
            "hidden/.keep": b"x",
        }
    )
    records = scan_directory(src)
    rels = {r.relative_path for r in records}
    assert rels == {"a.pdf", "sub/real.txt"}


def test_scanner_orders_deterministically(build_source):
    src = build_source({"b.txt": "b", "a.txt": "a", "c/": {"z.txt": "z", "y.txt": "y"}})
    rels = [r.relative_path for r in scan_directory(src)]
    assert rels == sorted(rels)


def test_scanner_classifies_file_types(build_source):
    src = build_source(
        {
            "a.pdf": b"%PDF",
            "b.html": "<p>h</p>",
            "c.htm": "<p>h</p>",
            "d.txt": "t",
            "e.csv": "a,b",
            "f.json": '{}',
            "g.docx": b"PK",
            "h.xlsx": b"PK",
        }
    )
    by_rel = {r.relative_path: r.file_type for r in scan_directory(src)}
    assert by_rel == {
        "a.pdf": "pdf",
        "b.html": "html",
        "c.htm": "html",
        "d.txt": "txt",
        "e.csv": "csv",
        "f.json": "json",
        "g.docx": "docx",
        "h.xlsx": "xlsx",
    }


def test_scanner_unknown_extension(build_source):
    src = build_source({"odd.mp4": b"binary"})
    records = scan_directory(src)
    assert records[0].file_type == "unknown"


def test_content_root_resolves_single_wrapper(tmp_path):
    # A single nested directory wrapping the content should be stripped away so
    # relative paths stay clean.
    wrapper = tmp_path / "src"
    content = wrapper / "Diet Nutrition 2"
    content.mkdir(parents=True)
    (content / "a.pdf").write_bytes(b"%PDF fake")
    root = resolve_content_root(str(wrapper))
    records = scan_directory(str(wrapper))
    assert records[0].relative_path == "a.pdf"
    assert root == str(content)


def test_scanner_records_size_and_relative_path(build_source):
    src = build_source({"root.txt": "hi", "x/": {"y.pdf": b"%PDF-1.4 hello"}})
    r = [rec for rec in scan_directory(src) if rec.relative_path == "x/y.pdf"][0]
    assert r.file_size_bytes == len(b"%PDF-1.4 hello")
    assert r.filename == "y.pdf"
    assert r.relative_path == "x/y.pdf"