#!/usr/bin/env python3
"""Re-ingest source files that are available locally, updating the manifests.

The full source tree is not distributed with this repository, so a complete
Milestone 1 re-run is impossible. When individual source files *are* available
(e.g. under papers/), this re-extracts just those and patches their records in
data/pages.jsonl and data/documents.jsonl.

Files are matched to the corpus by SHA-256, so a record is only replaced when
the bytes are identical to what was originally ingested - the deterministic
document_id is unchanged by definition, and provenance survives.

Writes are atomic (temp file then replace) and both manifests are backed up
first. Use --dry-run to see the effect without touching anything.

Usage:
  python scripts/reingest_available_sources.py --source papers [--dry-run]
"""
from __future__ import annotations

import argparse, json, os, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hta_predictor.extractors import extract_dispatch                 # noqa: E402
from hta_predictor.models import ExtractionStatus, PageRecord         # noqa: E402
from hta_predictor.util import sha256_of_file                         # noqa: E402
from hta_predictor.config import LOW_TEXT_PAGE_NON_WS                 # noqa: E402

DATA = ROOT / "data"


def _dumps(row: dict) -> str:
    """Match hta_predictor.writer's serialisation exactly.

    The manifests are written with compact separators; using json.dumps
    defaults here would rewrite every line cosmetically and bury the real
    change in a whole-file diff.
    """
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def _atomic_write_lines(path: Path, lines) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for line in lines:
                fh.write(line)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="papers")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    docs = [json.loads(l) for l in open(DATA / "documents.jsonl")]
    # A file can appear at several paths; only the canonical (first-in-sorted-
    # order) copy carries page records, so prefer it over its duplicates.
    by_sha: dict[str, dict] = {}
    for d in docs:
        cur = by_sha.get(d["sha256"])
        if cur is None or (cur["parse_status"] != "complete"
                           and d["parse_status"] == "complete"):
            by_sha[d["sha256"]] = d

    updates: dict[str, dict] = {}   # document_id -> {"pages": [...], "doc": {...}}
    skipped: list[str] = []

    for root, _, files in os.walk(ROOT / args.source):
        for fn in sorted(files):
            if fn == ".DS_Store":
                continue
            path = Path(root) / fn
            src = by_sha.get(sha256_of_file(str(path)))
            if src is None:
                skipped.append(fn)
                continue
            if src["parse_status"] != "complete":
                continue          # duplicates carry no page records
            try:
                res = extract_dispatch(src["file_type"], str(path), LOW_TEXT_PAGE_NON_WS)
            except Exception as exc:  # noqa: BLE001
                print(f"  ! {fn}: {type(exc).__name__}: {exc}")
                continue
            if res.page_count == src["page_count"]:
                continue          # nothing changed for this file

            pages = []
            for idx, text in enumerate(res.page_texts, start=1):
                pages.append(PageRecord(
                    document_id=src["document_id"], page_number=idx, text=text,
                    text_length=len(text),
                    extraction_status=(ExtractionStatus.FAILED.value if idx in res.failed_pages
                                       else ExtractionStatus.COMPLETE.value),
                    empty=(idx in res.empty_pages), low_text=(idx in res.low_text_pages),
                ).as_json())
            doc = dict(src)
            doc.update(page_count=res.page_count, needs_ocr=res.needs_ocr,
                       ocr_performed=res.ocr_performed,
                       low_text_pages=len(res.low_text_pages),
                       empty_pages=len(res.empty_pages),
                       extraction_failed_pages=len(res.failed_pages))
            updates[src["document_id"]] = {"pages": pages, "doc": doc}
            print(f"  {fn[:52]:<54} {src['page_count']:>3} -> {res.page_count:>3} pages")

    if not updates:
        print("nothing to update.")
        return 0
    print(f"\n{len(updates)} document(s) to update"
          + (f", {len(skipped)} file(s) not in the corpus" if skipped else ""))
    if args.dry_run:
        print("dry run - no files written.")
        return 0

    for name in ("pages.jsonl", "documents.jsonl"):
        shutil.copy2(DATA / name, DATA / f"{name}.bak")
    print(f"backed up -> data/*.jsonl.bak")

    changed = set(updates)

    def new_pages():
        emitted = set()
        with open(DATA / "pages.jsonl", encoding="utf-8") as fh:
            for line in fh:
                did = json.loads(line)["document_id"]
                if did not in changed:
                    yield line
                elif did not in emitted:
                    emitted.add(did)
                    for p in updates[did]["pages"]:
                        yield _dumps(p)

    def new_docs():
        for d in docs:
            row = updates[d["document_id"]]["doc"] if d["document_id"] in changed else d
            yield _dumps(row)

    _atomic_write_lines(DATA / "pages.jsonl", new_pages())
    _atomic_write_lines(DATA / "documents.jsonl", new_docs())
    print("manifests updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
