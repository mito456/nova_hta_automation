"""End-to-end pipeline tests: manifests, IDs, duplicates, failures."""

from __future__ import annotations

import json
import os

import pytest

from hta_predictor.config import DOCUMENT_ID_ALGORITHM
from hta_predictor.pipeline import run_pipeline


def _read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _read_report(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_pipeline_produces_manifests(build_source, tmp_path):
    src = build_source(
        {
            "a.txt": "hello world, this line has many words to avoid low text",
        }
    )
    out = tmp_path / "out"
    report = run_pipeline(src, str(out), force=True)
    assert report.documents_parsed == 1
    docs = _read_jsonl(out / "documents.jsonl")
    assert len(docs) == 1
    assert docs[0]["parse_status"] == "complete"
    assert docs[0]["page_count"] == 1
    pages = _read_jsonl(out / "pages.jsonl")
    assert len(pages) == 1
    assert pages[0]["document_id"] == docs[0]["document_id"]


def test_document_id_is_stable_across_runs(build_source, tmp_path):
    src = build_source({"report.pdf": b"%PDF\nfake but stable", "n/": {"b.txt": "content"}})
    out = tmp_path / "out"
    run_pipeline(src, str(out), force=True)
    first = {d["relative_path"]: d["document_id"] for d in _read_jsonl(out / "documents.jsonl")}
    out2 = tmp_path / "out2"
    run_pipeline(src, str(out2), force=True)
    second = {d["relative_path"]: d["document_id"] for d in _read_jsonl(out2 / "documents.jsonl")}
    assert first == second


def test_page_document_id_consistency(build_source, tmp_path, make_pdf):
    build_source({})
    p = tmp_path / "src" / "a.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    make_pdf(p, ["text for page one", "text for page two"])
    out = tmp_path / "out"
    run_pipeline(str(tmp_path / "src"), str(out), force=True)
    doc_ids = {d["document_id"] for d in _read_jsonl(out / "documents.jsonl")}
    for page in _read_jsonl(out / "pages.jsonl"):
        assert page["document_id"] in doc_ids


def test_duplicate_detection(tmp_path, make_pdf):
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "b").mkdir(parents=True)
    # Real PDF (parses fine) copied verbatim -> identical sha256.
    make_pdf(src / "a" / "first.pdf", ["alpha beta gamma delta epsilon zeta"])
    import shutil

    shutil.copy(src / "a" / "first.pdf", src / "a" / "second.pdf")
    (src / "b" / "other.txt").write_text("some different content here", encoding="utf-8")
    out = tmp_path / "out"
    report = run_pipeline(str(src), str(out), force=True)
    assert report.duplicate_files == 1
    docs = _read_jsonl(out / "documents.jsonl")
    by_rel = {d["relative_path"]: d for d in docs}
    dup = by_rel["a/second.pdf"]
    assert dup["parse_status"] == "duplicate"
    assert dup["duplicate_of"] == by_rel["a/first.pdf"]["document_id"]
    assert dup["page_count"] == 0
    # canonical keeps its pages
    pages_for_first = [p for p in _read_jsonl(out / "pages.jsonl") if p["document_id"] == by_rel["a/first.pdf"]["document_id"]]
    assert pages_for_first
    assert report.documents_parsed == 2  # two distinct docs parsed


def test_failure_handling(build_source, tmp_path):
    src = build_source(
        {
            "good.pdf": b"%PDF-1.4 fake good",
            "corrupt.pdf": b"definitely not a pdf",
            "video.mp4": b"binary bytes",
        }
    )
    # good.pdf is a fake PDF -> extraction fails; video.mp4 -> unsupported.
    out = tmp_path / "out"
    report = run_pipeline(src, str(out), force=True)
    docs = _read_jsonl(out / "documents.jsonl")
    statuses = {d["relative_path"]: d["parse_status"] for d in docs}
    assert statuses["good.pdf"] == "failed"
    assert statuses["corrupt.pdf"] == "failed"
    assert statuses["video.mp4"] == "unsupported"
    assert report.documents_failed == 3
    assert len(report.failures) == 3
    assert all("relative_path" in f and "error" in f for f in report.failures)
    # failed documents must have no pages
    for d in docs:
        assert d["page_count"] == 0


def test_report_totals(build_source, tmp_path, make_pdf):
    src = build_source({"a/": {"one.pdf": b"x", "two.html": "<p>some html content page</p>"}})
    p = tmp_path / "src" / "a" / "three.pdf"
    make_pdf(p, ["long text page one", "long text page two"])
    out = tmp_path / "out"
    run_pipeline(str(tmp_path / "src"), str(out), force=True)
    report = _read_report(out / "ingestion_report.json")
    assert report["documents_scanned"] == 3
    # one.pdf is invalid (b'x' not a PDF) -> fails
    assert report["documents_parsed"] == 2
    assert report["documents_failed"] == 1
    assert report["pdf_count"] == 2
    assert report["html_count"] == 1
    assert report["pages_extracted"] == 3  # html=1 + three.pdf=2
    assert report["metadata"]["document_id_algorithm"] == DOCUMENT_ID_ALGORITHM


def test_limit_limits_documents(build_source, tmp_path):
    src = build_source({"a.txt": "content a", "b.txt": "content b", "c.txt": "content c"})
    out = tmp_path / "out"
    run_pipeline(src, str(out), limit=2, force=True)
    report = _read_report(out / "ingestion_report.json")
    assert report["documents_scanned"] == 2
    assert report["metadata"]["limit"] == 2
    assert report["metadata"]["partial"] is True
    docs = _read_jsonl(out / "documents.jsonl")
    assert len(docs) == 2
    assert report["documents_scanned"] == 2


def test_refuses_overwrite_without_force(build_source, tmp_path):
    src = build_source({"a.txt": "some content here for the doc"})
    out = tmp_path / "out"
    run_pipeline(src, str(out), force=True)
    with pytest.raises(RuntimeError):
        run_pipeline(src, str(out), force=False)


def test_report_duplicates_map(build_source, tmp_path):
    dup = b"duplicate content for duplicate map" * 2
    src = build_source(
        {"root.txt": "top-level file prevents content-root descent", "x/": {"one.doc": dup, "two.doc": dup}}
    )
    out = tmp_path / "out"
    run_pipeline(src, str(out), force=True)
    report = _read_report(out / "ingestion_report.json")
    assert report["duplicate_files"] == 1
    assert len(report["duplicates"]) == 1
    canon_path, dup_paths = next(iter(report["duplicates"].items()))
    assert {canon_path, *dup_paths} == {"x/one.doc", "x/two.doc"}