#!/usr/bin/env python
"""Phase 1: Multi-Model Benchmark for M3 Evidence Extraction.

Runs the same ~10 eligible documents through configured FREE models from
both Gemini and OpenRouter. Compares structured response quality, evidence
count, quote verification, latency, and failure rate.

Usage:
    python scripts/benchmark_models.py
    python scripts/benchmark_models.py --limit 10
    python scripts/benchmark_models.py --models gemini-3.7-flash nvidia/nemotron-3-ultra:free

Outputs:
    data/reports/milestone3_model_benchmark.md
    data/reports/milestone3_model_benchmark.json

Requires GEMINI_API_KEY and OPENROUTER_API_KEY in .env or environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import (  # noqa: E402
    BENCHMARK_REPORT_JSON,
    BENCHMARK_REPORT_MD,
    DATA_DIR,
    MODEL_REGISTRY,
    REPORTS_DIR,
    validate_model_registry,
)
from hta_predictor.classification import ClassifiedDocument  # noqa: E402
from hta_predictor.evidence_extraction import (  # noqa: E402
    GeminiExtractor,
    extract_evidence_from_batch,
    select_pages_for_extraction,
    EVIDENCE_FIELDS_BY_DOC_TYPE,
)
from hta_predictor.evidence_pipeline import (  # noqa: E402
    _filter_eligible_documents,
    _group_pages_by_document,
    _read_classified_documents,
    _read_pages,
)
from hta_predictor.evidence_utils import verify_quote_detailed  # noqa: E402
from hta_predictor.models import EvidenceStatus, PageRecord  # noqa: E402


# Default: all enabled models from registry
DEFAULT_BENCHMARK_MODELS = [m.model_id for m in MODEL_REGISTRY if m.enabled]


def _select_benchmark_docs(
    eligible_docs: list[ClassifiedDocument],
    pages_by_doc: dict[str, list[PageRecord]],
    limit: int = 10,
) -> list[ClassifiedDocument]:
    """Select representative benchmark documents.

    Strategy: pick documents with varied types and sufficient page content.
    """
    scored = []
    for doc in eligible_docs:
        doc_pages = pages_by_doc.get(doc.document_id, [])
        text_pages = [p for p in doc_pages if p.text.strip()]
        if len(text_pages) < 2:
            continue
        # Prefer documents with more content (likely richer evidence)
        total_chars = sum(len(p.text) for p in text_pages)
        scored.append((total_chars, doc))

    scored.sort(key=lambda x: -x[0])
    return [doc for _, doc in scored[:limit]]


def _benchmark_single_model(
    model_name: str,
    benchmark_docs: list[ClassifiedDocument],
    pages_by_doc: dict[str, list[PageRecord]],
    batch_size: int = 2,
    on_log=None,
) -> dict:
    """Run benchmark for a single model. Returns metrics dict."""
    # Detect provider from model name
    provider = "gemini" if model_name.startswith("gemini") else "openrouter"

    if on_log:
        on_log(f"\n{'='*60}")
        on_log(f"Benchmarking: {model_name} (provider: {provider})")
        on_log(f"{'='*60}")

    metrics = {
        "model": model_name,
        "provider": provider,
        "total_batches": 0,
        "total_api_calls": 0,
        "total_evidence_items": 0,
        "verified_items": 0,
        "unverified_items": 0,
        "conflict_items": 0,
        "review_items": 0,
        "failed_batches": 0,
        "failed_documents": 0,
        "total_latency_seconds": 0.0,
        "avg_latency_per_batch": 0.0,
        "by_field": {},
        "document_results": [],
        "errors": [],
    }

    try:
        extractor = GeminiExtractor(model_name=model_name, provider=provider)
    except RuntimeError as e:
        metrics["errors"].append(f"Init failed: {e}")
        if on_log:
            on_log(f"  FAILED to initialize {model_name}: {e}")
        return metrics

    # Process in batches
    for batch_idx in range(0, len(benchmark_docs), batch_size):
        batch_docs = benchmark_docs[batch_idx:batch_idx + batch_size]
        batch_num = batch_idx // batch_size + 1
        doc_ids = [d.document_id[:16] for d in batch_docs]

        if on_log:
            on_log(f"  [batch {batch_num}] {', '.join(doc_ids)}")

        # Prepare inputs
        batch_inputs = []
        for doc in batch_docs:
            doc_pages = pages_by_doc.get(doc.document_id, [])
            if doc_pages:
                batch_inputs.append((doc, doc_pages))

        if not batch_inputs:
            continue

        metrics["total_batches"] += 1

        start = time.time()
        try:
            results = extract_evidence_from_batch(batch_inputs, extractor)
            latency = time.time() - start
            metrics["total_latency_seconds"] += latency
            metrics["total_api_calls"] += 1

            for doc, result in zip(batch_docs, results):
                doc_result = {
                    "document_id": doc.document_id,
                    "document_type": doc.document_type,
                    "evidence_count": len(result.evidence_items),
                    "review_count": len(result.review_items),
                    "verified_count": sum(1 for i in result.evidence_items if i.status == EvidenceStatus.VERIFIED.value),
                    "errors": result.errors,
                    "pages_processed": result.pages_processed,
                }

                # Verify quotes
                verified_quotes = 0
                for item in result.evidence_items:
                    if item.page and item.quote:
                        doc_pages = pages_by_doc.get(doc.document_id, [])
                        page_record = next((p for p in doc_pages if p.page_number == item.page), None)
                        if page_record:
                            v = verify_quote_detailed(item.quote, page_record.text)
                            if v.verified:
                                verified_quotes += 1

                doc_result["verified_quotes"] = verified_quotes
                doc_result["quote_verification_rate"] = (
                    verified_quotes / len(result.evidence_items) if result.evidence_items else 0
                )

                metrics["document_results"].append(doc_result)
                metrics["total_evidence_items"] += len(result.evidence_items)
                metrics["verified_items"] += sum(1 for i in result.evidence_items if i.status == EvidenceStatus.VERIFIED.value)
                metrics["conflict_items"] += sum(1 for i in result.evidence_items if i.status == EvidenceStatus.CONFLICT.value)
                metrics["review_items"] += len(result.review_items)

                for item in result.evidence_items:
                    metrics["by_field"][item.field] = metrics["by_field"].get(item.field, 0) + 1

            if on_log:
                ev_count = sum(len(r.evidence_items) for r in results)
                on_log(f"    -> {ev_count} evidence items, {latency:.1f}s")

        except Exception as e:
            latency = time.time() - start
            metrics["total_latency_seconds"] += latency
            metrics["failed_batches"] += 1
            metrics["failed_documents"] += len(batch_docs)
            metrics["errors"].append(f"Batch {batch_num}: {e}")
            if on_log:
                on_log(f"    -> FAILED: {e}")

    # Calculate averages
    if metrics["total_batches"] > 0:
        metrics["avg_latency_per_batch"] = (
            metrics["total_latency_seconds"] / metrics["total_batches"]
        )

    if on_log:
        on_log(f"\n  Summary for {model_name}:")
        on_log(f"    Evidence items: {metrics['total_evidence_items']}")
        on_log(f"    Verified: {metrics['verified_items']}")
        on_log(f"    Conflicts: {metrics['conflict_items']}")
        on_log(f"    Review: {metrics['review_items']}")
        on_log(f"    Failed batches: {metrics['failed_batches']}")
        on_log(f"    Total latency: {metrics['total_latency_seconds']:.1f}s")
        on_log(f"    Avg per batch: {metrics['avg_latency_per_batch']:.1f}s")

    return metrics


def _generate_markdown_report(all_metrics: list[dict], benchmark_docs: list[ClassifiedDocument]) -> str:
    """Generate a markdown benchmark report."""
    lines = [
        "# Milestone 3 — Model Benchmark Report",
        "",
        f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"**Documents tested**: {len(benchmark_docs)}",
        f"**Batch size**: 2",
        f"**Free models only**: Yes",
        "",
        "## Models Tested",
        "",
    ]

    # Summary table
    lines.append("| Model | Provider | Evidence Items | Verified | Conflicts | Review | Failed Batches | Avg Latency |")
    lines.append("|-------|----------|---------------|----------|-----------|--------|----------------|-------------|")
    for m in all_metrics:
        lines.append(
            f"| {m['model']} | {m['provider']} | {m['total_evidence_items']} | {m['verified_items']} "
            f"| {m['conflict_items']} | {m['review_items']} | {m['failed_batches']} "
            f"| {m['avg_latency_per_batch']:.1f}s |"
        )

    lines.append("")

    # Per-model details
    for m in all_metrics:
        lines.append(f"## {m['model']}")
        lines.append("")
        lines.append(f"- Total API calls: {m['total_api_calls']}")
        lines.append(f"- Total latency: {m['total_latency_seconds']:.1f}s")
        lines.append(f"- Quote verification rate: ", )
        total_quotes = sum(d.get("verified_quotes", 0) for d in m["document_results"])
        total_ev = sum(d.get("evidence_count", 0) for d in m["document_results"])
        if total_ev > 0:
            lines[-1] += f"{total_quotes/total_ev*100:.1f}%"
        else:
            lines[-1] += "N/A"

        if m["by_field"]:
            lines.append("- Fields extracted:")
            for field, count in sorted(m["by_field"].items(), key=lambda x: -x[1]):
                lines.append(f"  - {field}: {count}")

        if m["errors"]:
            lines.append("- Errors:")
            for err in m["errors"]:
                lines.append(f"  - {err}")

        lines.append("")

    # Recommendation
    lines.append("## Recommendation")
    lines.append("")

    # Find best model by evidence items (primary), with tiebreaker by verified items
    best = max(all_metrics, key=lambda m: (m["total_evidence_items"], m["verified_items"]))
    lines.append(f"**Primary model**: `{best['model']}`")
    lines.append(f"- {best['total_evidence_items']} evidence items, {best['verified_items']} verified")
    lines.append("")

    # Fallback order: all models except the winner, sorted by evidence items
    fallbacks = [m for m in all_metrics if m["model"] != best["model"]]
    fallbacks.sort(key=lambda m: -(m["total_evidence_items"]))
    if fallbacks:
        lines.append("**Fallback order**:")
        for fb in fallbacks:
            lines.append(f"1. `{fb['model']}` ({fb['total_evidence_items']} items)")
        lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark_models.py",
        description="Benchmark Gemini models for M3 evidence extraction.",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Input directory (default: project data/).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of eligible documents to benchmark (default: 10).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=f"Models to benchmark (default: {DEFAULT_BENCHMARK_MODELS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Documents per batch (default: 2).",
    )
    args = parser.parse_args(argv)

    models = args.models or DEFAULT_BENCHMARK_MODELS
    input_dir = Path(args.input_dir) if args.input_dir else DATA_DIR

    print(f"input dir    : {input_dir}")
    print(f"models       : {', '.join(models)}")
    print(f"limit        : {args.limit}")
    print(f"batch size   : {args.batch_size}")

    # Load data
    classified_path = input_dir / "classified_documents.jsonl"
    pages_path = input_dir / "pages.jsonl"

    if not classified_path.exists():
        print(f"error: {classified_path} not found", file=sys.stderr)
        return 2
    if not pages_path.exists():
        print(f"error: {pages_path} not found", file=sys.stderr)
        return 2

    classified_docs = _read_classified_documents(str(classified_path))
    all_pages = _read_pages(str(pages_path))
    pages_by_doc = _group_pages_by_document(all_pages)
    eligible_docs, _ = _filter_eligible_documents(classified_docs)

    print(f"\nTotal classified: {len(classified_docs)}")
    print(f"Eligible: {len(eligible_docs)}")

    # Select benchmark documents
    benchmark_docs = _select_benchmark_docs(eligible_docs, pages_by_doc, limit=args.limit)
    print(f"Benchmark docs: {len(benchmark_docs)}")

    for doc in benchmark_docs:
        page_count = len(pages_by_doc.get(doc.document_id, []))
        print(f"  {doc.document_id[:16]}... type={doc.document_type} pages={page_count}")

    # Run benchmarks
    all_metrics = []
    for model_name in models:
        metrics = _benchmark_single_model(
            model_name,
            benchmark_docs,
            pages_by_doc,
            batch_size=args.batch_size,
            on_log=lambda m: print("  " + m, flush=True),
        )
        all_metrics.append(metrics)

    # Generate reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # JSON report
    json_data = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_docs": [d.document_id for d in benchmark_docs],
        "models": all_metrics,
    }
    with open(BENCHMARK_REPORT_JSON, "w", encoding="utf-8") as fh:
        json.dump(json_data, fh, indent=2, ensure_ascii=False)
    print(f"\nJSON report: {BENCHMARK_REPORT_JSON}")

    # Markdown report
    md_report = _generate_markdown_report(all_metrics, benchmark_docs)
    with open(BENCHMARK_REPORT_MD, "w", encoding="utf-8") as fh:
        fh.write(md_report)
    print(f"Markdown report: {BENCHMARK_REPORT_MD}")

    # Print recommendation
    best = max(all_metrics, key=lambda m: (m["total_evidence_items"], m["verified_items"]))
    print(f"\n--- Recommendation ---")
    print(f"Primary model: {best['model']}")
    print(f"  {best['total_evidence_items']} evidence items, {best['verified_items']} verified")
    print(f"\nUse this model with:")
    print(f"  python scripts/extract_evidence.py --model {best['model']} --force")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
