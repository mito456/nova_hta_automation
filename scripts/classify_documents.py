#!/usr/bin/env python
"""Milestone 2 classification CLI.

Usage:
    python scripts/classify_documents.py
    python scripts/classify_documents.py --limit 20
    python scripts/classify_documents.py --force
    python scripts/classify_documents.py --rules-only
    python scripts/classify_documents.py --review

All relative paths resolve against the project root, not the current working
directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import DATA_DIR  # noqa: E402
from hta_predictor.classification import run_classification  # noqa: E402
from hta_predictor.classification_writer import (  # noqa: E402
    write_classification_report,
    write_classified_documents,
    write_classification_review,
)
from hta_predictor.pipeline import run_pipeline  # noqa: E402
from hta_predictor.models import DocumentRecord  # noqa: E402


def _read_documents(jsonl_path: str) -> list[DocumentRecord]:
    """Read documents.jsonl and reconstruct DocumentRecord objects."""
    docs = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            docs.append(DocumentRecord(**data))
    return docs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="classify_documents.py",
        description="Classify and enrich NICE documents with HTA metadata.",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Input directory containing documents.jsonl (default: project data/).",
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
        help="Only classify the first N documents.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output artifacts.",
    )
    parser.add_argument(
        "--rules-only",
        action="store_true",
        help="Use only deterministic rules, skip LLM fallback.",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Only output classification_review.jsonl (requires existing classified_documents.jsonl).",
    )
    parser.add_argument(
        "--reclassify",
        action="store_true",
        help="Re-read classified_documents.jsonl and regenerate report/review.",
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

    documents_path = os.path.join(input_dir, "documents.jsonl")
    classified_path = os.path.join(output_dir, "classified_documents.jsonl")

    print(f"input dir  : {input_dir}")
    print(f"output dir : {output_dir}")
    if args.limit is not None:
        print(f"limit      : {args.limit}")
    if args.rules_only:
        print("mode       : rules-only (no LLM fallback)")
    if args.review:
        print("mode       : review-only")
    if args.reclassify:
        print("mode       : reclassify")

    try:
        # Review-only mode: read existing classified docs and regenerate review
        if args.review:
            if not os.path.exists(classified_path):
                print(f"error: {classified_path} does not exist", file=sys.stderr)
                return 2
            docs = []
            with open(classified_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    # Reconstruct ClassifiedDocument (we only need as_json)
                    from hta_predictor.classification import ClassifiedDocument
                    docs.append(ClassifiedDocument(**data))
            review_path = write_classification_review(docs, output_dir, force=args.force)
            print(f"\nReview written to: {review_path}")
            print(f"  {len(docs)} documents flagged for review")
            return 0

        # Reclassify mode: read existing classified docs and regenerate outputs
        if args.reclassify:
            if not os.path.exists(classified_path):
                print(f"error: {classified_path} does not exist", file=sys.stderr)
                return 2
            docs = []
            with open(classified_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    from hta_predictor.classification import ClassifiedDocument
                    docs.append(ClassifiedDocument(**data))
            # Regenerate report and review
            from hta_predictor.classification import ClassificationReport
            report = ClassificationReport()
            report.total_documents = len(docs)
            for d in docs:
                if d.classification_method == "rule":
                    report.classified_by_rules += 1
                elif d.classification_method == "llm":
                    report.classified_by_llm += 1
                elif d.classification_method == "hybrid":
                    report.classified_by_hybrid += 1
                if d.needs_review:
                    report.needs_review += 1
                report.counts_by_document_type[d.document_type] = \
                    report.counts_by_document_type.get(d.document_type, 0) + 1
                report.counts_by_lifecycle_stage[d.lifecycle_stage] = \
                    report.counts_by_lifecycle_stage.get(d.lifecycle_stage, 0) + 1
                report.counts_by_relevance[d.relevance] = \
                    report.counts_by_relevance.get(d.relevance, 0) + 1
                if d.appraisal_id:
                    report.appraisal_ids_detected.append(d.appraisal_id)
                if d.asset_name:
                    report.assets_detected.append(d.asset_name)
                if d.classification_issues:
                    report.conflicts_detected += 1
            report.appraisal_ids_detected = list(set(report.appraisal_ids_detected))
            report.assets_detected = list(set(report.assets_detected))
            write_classification_report(report, output_dir, force=args.force)
            write_classification_review(docs, output_dir, force=args.force)
            print(f"\nReport and review regenerated")
            return 0

        # Normal classification mode
        if not os.path.exists(documents_path):
            print(f"error: {documents_path} does not exist", file=sys.stderr)
            print("Run Milestone 1 ingestion first: python scripts/ingest_documents.py", file=sys.stderr)
            return 2

        documents = _read_documents(documents_path)
        print(f"Loaded {len(documents)} documents from {documents_path}")

        if args.limit is not None:
            documents = documents[:args.limit]
            print(f"Limited to {len(documents)} documents")

        classified, report = run_classification(
            documents,
            rules_only=args.rules_only,
            use_llm_fallback=not args.rules_only,
        )

        # Write outputs
        write_classified_documents(classified, output_dir, force=args.force)
        write_classification_report(report, output_dir, force=args.force)
        write_classification_review(classified, output_dir, force=args.force)

        # Print summary
        print("\n--- classification report ---")
        for key in (
            "total_documents",
            "classified_by_rules",
            "classified_by_llm",
            "classified_by_hybrid",
            "needs_review",
            "classification_failures",
            "conflicts_detected",
        ):
            print(f"  {key:<28} {report.as_json()[key]}")

        print("\n  counts_by_document_type:")
        for k, v in sorted(report.counts_by_document_type.items(), key=lambda x: -x[1]):
            print(f"    {k:<35} {v}")

        print("\n  counts_by_lifecycle_stage:")
        for k, v in sorted(report.counts_by_lifecycle_stage.items(), key=lambda x: -x[1]):
            print(f"    {k:<35} {v}")

        print("\n  counts_by_relevance:")
        for k, v in sorted(report.counts_by_relevance.items(), key=lambda x: -x[1]):
            print(f"    {k:<35} {v}")

        print(f"\n  appraisal_ids_detected ({len(report.appraisal_ids_detected)}):")
        for aid in sorted(report.appraisal_ids_detected):
            print(f"    {aid}")

        print(f"\n  assets_detected ({len(report.assets_detected)}):")
        for asset in sorted(report.assets_detected):
            print(f"    {asset}")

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