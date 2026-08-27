#!/usr/bin/env python
"""Milestone 3 evidence extraction CLI.

Usage:
    python scripts/extract_evidence.py                  # resume: skip processed, retry failed
    python scripts/extract_evidence.py --force           # start fresh: clear state, reprocess all
    python scripts/extract_evidence.py --limit 10        # process up to 10 new docs
    python scripts/extract_evidence.py --batch-size 2
    python scripts/extract_evidence.py --model gemini-3.7-flash
    python scripts/extract_evidence.py --input-dir data --output-dir data

Resume mode (default):
    - Skips documents already in processed_documents.jsonl (status=processed)
    - Retries documents with status=failed
    - Appends to existing output files

Force mode (--force):
    - Clears all previous state
    - Overwrites output files from scratch

All relative paths resolve against the project root, not the current working
directory.

Requires GEMINI_API_KEY in .env or environment.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import DATA_DIR  # noqa: E402
from hta_predictor.evidence_pipeline import run_extraction_pipeline  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="extract_evidence.py",
        description="Extract structured evidence from classified NICE documents.",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Input directory containing classified_documents.jsonl and pages.jsonl (default: project data/).",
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
        help="Only process the first N eligible documents.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output artifacts.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Number of documents per Gemini API call (default: 2).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Primary Gemini model to use (overrides GEMINI_MODEL env).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which documents would be processed without calling LLM.",
    )
    args = parser.parse_args(argv)

    # Resolve paths
    input_dir = args.input_dir
    if input_dir is None:
        input_dir = str(DATA_DIR)
    elif not os.path.isabs(input_dir):
        input_dir = os.path.join(PROJECT_ROOT, input_dir)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = str(DATA_DIR)
    elif not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    print(f"input dir  : {input_dir}")
    print(f"output dir : {output_dir}")
    if args.limit is not None:
        print(f"limit      : {args.limit}")
    if args.batch_size is not None:
        print(f"batch size : {args.batch_size}")
    if args.model is not None:
        print(f"model      : {args.model}")
    if args.dry_run:
        print("mode       : dry-run (no LLM calls)")

    try:
        if args.dry_run:
            # Dry run: just show what would be processed
            from hta_predictor.classification import ClassifiedDocument
            from hta_predictor.evidence_pipeline import _filter_eligible_documents, _read_classified_documents, _read_pages, _group_pages_by_document
            from hta_predictor.config import EVIDENCE_ELIGIBLE_ROLES, EVIDENCE_EXCLUDED_RELEVANCE

            classified_path = os.path.join(input_dir, "classified_documents.jsonl")
            pages_path = os.path.join(input_dir, "pages.jsonl")

            if not os.path.exists(classified_path):
                print(f"error: {classified_path} does not exist", file=sys.stderr)
                print("Run Milestone 2 first: python scripts/classify_documents.py", file=sys.stderr)
                return 2

            if not os.path.exists(pages_path):
                print(f"error: {pages_path} does not exist", file=sys.stderr)
                print("Run Milestone 1 first: python scripts/ingest_documents.py", file=sys.stderr)
                return 2

            classified_docs = _read_classified_documents(classified_path)
            all_pages = _read_pages(pages_path)
            pages_by_doc = _group_pages_by_document(all_pages)
            eligible_docs, skipped_docs = _filter_eligible_documents(classified_docs)

            if args.limit is not None:
                eligible_docs = eligible_docs[:args.limit]

            print(f"\nTotal classified documents: {len(classified_docs)}")
            print(f"Eligible for extraction: {len(eligible_docs)}")
            print(f"Skipped: {len(skipped_docs)}")

            print("\nSkipped documents:")
            for doc in skipped_docs:
                print(f"  {doc.document_id[:16]}... role={doc.document_role} relevance={doc.relevance} type={doc.document_type}")

            print("\nEligible documents:")
            for doc in eligible_docs:
                page_count = len(pages_by_doc.get(doc.document_id, []))
                print(f"  {doc.document_id[:16]}... type={doc.document_type} role={doc.document_role} pages={page_count} appraisal={doc.appraisal_id}")

            return 0

        # Normal extraction mode
        report = run_extraction_pipeline(
            input_dir,
            output_dir,
            limit=args.limit,
            force=args.force,
            batch_size=args.batch_size,
            primary_model=args.model,
            on_log=lambda m: print("  " + m, flush=True),
        )

        print("\n--- extraction report ---")
        for key in (
            "total_documents_processed",
            "documents_with_evidence",
            "documents_no_evidence",
            "documents_failed",
            "documents_skipped",
            "total_evidence_items",
            "verified_items",
            "unverified_items",
            "conflict_items",
            "review_items",
        ):
            print(f"  {key:<30} {report.as_json()[key]}")

        meta = report.metadata
        if meta.get("resumed"):
            print(f"\n  RESUMED from previous run:")
            print(f"    previously processed  : {meta.get('previously_processed', 0)}")
            print(f"    previously failed     : {meta.get('previously_failed', 0)}")

        print("\n  by_field:")
        for k, v in sorted(report.by_field.items(), key=lambda x: -x[1]):
            print(f"    {k:<35} {v}")

        print("\n  by_document_type:")
        for k, v in sorted(report.by_document_type.items(), key=lambda x: -x[1]):
            print(f"    {k:<35} {v}")

        print("\n  by_extraction_method:")
        for k, v in sorted(report.by_extraction_method.items(), key=lambda x: -x[1]):
            print(f"    {k:<35} {v}")

        model_usage = report.metadata.get("model_usage", {})
        if model_usage:
            print("\n  model_usage:")
            for k, v in sorted(model_usage.items(), key=lambda x: -x[1]):
                print(f"    {k:<35} {v} batches")

        if report.failures:
            print(f"\n  failures ({len(report.failures)}):")
            for f in report.failures[:10]:
                print(f"    - {f}")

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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())