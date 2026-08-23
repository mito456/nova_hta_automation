"""Writers for classification outputs."""

from __future__ import annotations

import json
import os
import tempfile

from .classification import ClassifiedDocument, ClassificationReport
from .config import DATA_DIR


def _atomic_write(path: str, text: str) -> None:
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


def write_classified_documents(
    documents: list[ClassifiedDocument],
    output_dir: str = str(DATA_DIR),
    force: bool = False,
) -> str:
    """Write classified_documents.jsonl."""
    from .config import DATA_DIR as DEFAULT_DATA_DIR

    out_path = os.path.join(output_dir, "classified_documents.jsonl")
    if not force and os.path.exists(out_path):
        raise RuntimeError(f"Output exists: {out_path}; use --force to overwrite")

    os.makedirs(output_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".manifest-", dir=output_dir) as tmpdir:
        tmp_path = os.path.join(tmpdir, "classified_documents.jsonl")
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            for doc in documents:
                fh.write(json.dumps(doc.as_json(), ensure_ascii=False, separators=(",", ":")) + "\n")
        _atomic_write(out_path, _read(tmp_path))
    return out_path


def write_classification_report(
    report: ClassificationReport,
    output_dir: str = str(DATA_DIR),
    force: bool = False,
) -> str:
    """Write classification_report.json."""
    out_path = os.path.join(output_dir, "classification_report.json")
    if not force and os.path.exists(out_path):
        raise RuntimeError(f"Output exists: {out_path}; use --force to overwrite")

    os.makedirs(output_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".manifest-", dir=output_dir) as tmpdir:
        tmp_path = os.path.join(tmpdir, "classification_report.json")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(report.as_json(), fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        _atomic_write(out_path, _read(tmp_path))
    return out_path


def write_classification_review(
    documents: list[ClassifiedDocument],
    output_dir: str = str(DATA_DIR),
    force: bool = False,
) -> str:
    """Write classification_review.jsonl (only issues, conflicts, unknowns, low-confidence)."""
    out_path = os.path.join(output_dir, "classification_review.jsonl")
    if not force and os.path.exists(out_path):
        raise RuntimeError(f"Output exists: {out_path}; use --force to overwrite")

    review_docs = [
        d for d in documents
        if d.needs_review
        or d.classification_status == "needs_review"
        or d.document_type == "unknown"
        or d.lifecycle_stage == "unknown"
        or d.document_role == "unknown"
        or d.classification_confidence < 0.7
    ]

    os.makedirs(output_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".manifest-", dir=output_dir) as tmpdir:
        tmp_path = os.path.join(tmpdir, "classification_review.jsonl")
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            for doc in review_docs:
                fh.write(json.dumps(doc.as_json(), ensure_ascii=False, separators=(",", ":")) + "\n")
        _atomic_write(out_path, _read(tmp_path))
    return out_path


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()