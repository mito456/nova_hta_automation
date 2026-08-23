"""Atomic writers for the JSONL manifests and ingestion report."""

from __future__ import annotations

import json
import os
import tempfile

from .config import DATA_DIR
from .models import DocumentRecord, IngestionReport, PageRecord


def _atomic_write(path, text: str) -> None:
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _doc_line(doc: DocumentRecord) -> str:
    return json.dumps(doc.as_json(), ensure_ascii=False, separators=(",", ":"))


def _page_line(page: PageRecord) -> str:
    return json.dumps(page.as_json(), ensure_ascii=False, separators=(",", ":"))


def write_manifests(
    documents: list[DocumentRecord],
    pages: list[PageRecord],
    report: IngestionReport,
    output_dir=DATA_DIR,
    force: bool = False,
):
    """Write documents.jsonl, pages.jsonl and ingestion_report.json atomically.

    Without ``force``, an existing manifest set causes a RuntimeError so the
    pipeline refuses to silently overwrite traceable artifacts.
    """
    from .config import DOCUMENTS_OUT, PAGES_OUT, REPORT_OUT

    docs_path = os.path.join(output_dir, os.path.basename(DOCUMENTS_OUT))
    pages_path = os.path.join(output_dir, os.path.basename(PAGES_OUT))
    report_path = os.path.join(output_dir, os.path.basename(REPORT_OUT))

    targets = (docs_path, pages_path, report_path)
    if not force:
        existing = [p for p in targets if os.path.exists(p)]
        if existing:
            names = ", ".join(os.path.basename(p) for p in existing)
            raise RuntimeError(
                f"output artifacts already exist ({names}); pass force=True "
                "to overwrite"
            )

    pages.sort(key=lambda p: (p.document_id, p.page_number))

    os.makedirs(output_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".manifest-", dir=output_dir) as tmpdir:
        docs_tmp = os.path.join(tmpdir, "documents.jsonl")
        pages_tmp = os.path.join(tmpdir, "pages.jsonl")
        report_tmp = os.path.join(tmpdir, "ingestion_report.json")

        with open(docs_tmp, "w", encoding="utf-8", newline="\n") as fh:
            for doc in documents:
                fh.write(_doc_line(doc) + "\n")
        with open(pages_tmp, "w", encoding="utf-8", newline="\n") as fh:
            for page in pages:
                fh.write(_page_line(page) + "\n")
        with open(report_tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report.as_json(), fh, indent=2, ensure_ascii=False)
            fh.write("\n")

        _atomic_write(docs_path, _read(docs_tmp))
        _atomic_write(pages_path, _read(pages_tmp))
        _atomic_write(report_path, _read(report_tmp))

    return docs_path, pages_path, report_path


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()