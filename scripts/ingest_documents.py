#!/usr/bin/env python
"""Milestone 1 ingestion CLI.

Usage:
    python scripts/ingest_documents.py
    python scripts/ingest_documents.py --limit 10
    python scripts/ingest_documents.py --force

All relative paths resolve against the project root, not the current working
directory.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import DATA_DIR, DEFAULT_SOURCE_DIR, resolve_source_dir  # noqa: E402
from hta_predictor.pipeline import run_pipeline  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ingest_documents.py",
        description="Ingest the NICE obesity/weight-management source dataset.",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Source directory to scan (default: %(default)s). "
        "Relative paths resolve against the project root.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for artifacts (default: project data/).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N documents in deterministic scan order.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output artifacts.",
    )
    args = parser.parse_args(argv)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = str(DATA_DIR)
    elif not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    src = resolve_source_dir(args.source_dir)
    print(f"source dir : {src}")
    print(f"output dir : {output_dir}")
    if args.limit is not None:
        print(f"limit      : {args.limit}")

    try:
        report = run_pipeline(
            args.source_dir,
            output_dir,
            limit=args.limit,
            force=args.force,
            on_log=lambda m: print("  " + m, flush=True),
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"unexpected error: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2

    print("\n--- ingestion report ---")
    for key in (
        "documents_scanned",
        "documents_parsed",
        "documents_failed",
        "pdf_count",
        "html_count",
        "other_count",
        "pages_extracted",
        "documents_needing_ocr",
        "duplicate_files",
        "empty_pages",
        "low_text_pages",
        "extraction_failed_pages",
    ):
        print(f"  {key:<26} {report.as_json()[key]}")
    if report.failures:
        print("  failures:")
        for f in report.failures:
            print(f"    - [{f['file_type']}] {f['relative_path']}: {f['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())