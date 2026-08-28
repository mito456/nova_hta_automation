"""Evidence extraction pipeline orchestrator.

Consumes classified_documents.jsonl and pages.jsonl, extracts evidence
from eligible documents, produces extraction outputs.

Supports incremental processing:
- Tracks which documents have been processed in processed_documents.jsonl
- Skips already-processed documents on re-run
- Retries failed documents
- Appends to existing output files (unless --force)
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .classification import ClassifiedDocument
from .config import (
    EVIDENCE_ELIGIBLE_ROLES,
    EVIDENCE_EXCLUDED_RELEVANCE,
    EXTRACTION_BATCH_SIZE,
    GEMINI_MODEL,
    PROJECT_ROOT,
    VERSION,
    BATCH_DELAY_SECONDS,
)
from .evidence_extraction import (
    BatchResult,
    ExtractionResult,
    GeminiExtractor,
    ModelOrchestrator,
    extract_evidence_from_batch,
    extract_evidence_from_document,
)
from .models import ExtractionReport, PageRecord, EvidenceStatus, EvidenceItem


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_classified_documents(path: str) -> list[ClassifiedDocument]:
    """Read classified_documents.jsonl and reconstruct ClassifiedDocument objects."""
    docs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            docs.append(ClassifiedDocument(**data))
    return docs


def _read_pages(path: str) -> list[PageRecord]:
    """Read pages.jsonl and reconstruct PageRecord objects."""
    pages = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            pages.append(PageRecord(**data))
    return pages


def _filter_eligible_documents(docs: list[ClassifiedDocument]) -> tuple[list[ClassifiedDocument], list[ClassifiedDocument]]:
    """Filter documents eligible for evidence extraction.

    Returns:
        (eligible_docs, skipped_docs)
    """
    eligible = []
    skipped = []

    for doc in docs:
        # Skip if relevance is exclude
        if doc.relevance in EVIDENCE_EXCLUDED_RELEVANCE:
            skipped.append(doc)
            continue

        # Skip if document role not eligible
        if doc.document_role not in EVIDENCE_ELIGIBLE_ROLES:
            skipped.append(doc)
            continue

        # Skip if classification status indicates major issues
        if doc.classification_status == "llm_classified" and doc.needs_review:
            skipped.append(doc)
            continue

        eligible.append(doc)

    return eligible, skipped


def _group_pages_by_document(pages: list[PageRecord]) -> dict[str, list[PageRecord]]:
    """Group page records by document_id."""
    grouped: dict[str, list[PageRecord]] = {}
    for page in pages:
        grouped.setdefault(page.document_id, []).append(page)

    # Sort pages within each document
    for doc_pages in grouped.values():
        doc_pages.sort(key=lambda p: p.page_number)

    return grouped


def _make_skipped_review_item(doc: ClassifiedDocument) -> EvidenceItem:
    """Create a review item for a skipped document."""
    return EvidenceItem(
        document_id=doc.document_id,
        field="skipped",
        value=f"Document skipped: role={doc.document_role}, relevance={doc.relevance}",
        page=0,
        quote="",
        confidence=0.0,
        appraisal_id=doc.appraisal_id,
        asset_name=doc.asset_name,
        document_type=doc.document_type,
        document_role=doc.document_role,
        extraction_method="skipped",
        status="skipped",
        verification_status="skipped",
        verification_note=f"role={doc.document_role}, relevance={doc.relevance}",
    )


# ---------------------------------------------------------------------------
# Processed-documents tracking
# ---------------------------------------------------------------------------

def _read_processed_docs(path: Path) -> dict[str, dict]:
    """Read processed_documents.jsonl and return {doc_id: record}."""
    processed = {}
    if not path.exists():
        return processed
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            processed[record["document_id"]] = record
    return processed


def _append_processed_doc(path: Path, record: dict) -> None:
    """Append a single processing record to processed_documents.jsonl."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _append_evidence_items(path: Path, items: list[EvidenceItem]) -> None:
    """Append evidence items to extracted_evidence.jsonl."""
    with open(path, "a", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.as_json(), ensure_ascii=False, separators=(",", ":")) + "\n")


def _append_review_items(path: Path, items: list[EvidenceItem]) -> None:
    """Append review items to evidence_review.jsonl."""
    with open(path, "a", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.as_json(), ensure_ascii=False, separators=(",", ":")) + "\n")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_extraction_pipeline(
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    limit: int | None = None,
    force: bool = False,
    batch_size: int | None = None,
    primary_model: str | None = None,
    on_log=None,
) -> ExtractionReport:
    """Run the evidence extraction pipeline end-to-end.

    Resume behavior (default):
        - Reads processed_documents.jsonl for previously processed doc IDs
        - Skips docs with status "processed"
        - Retries docs with status "failed"
        - Appends new results to existing output files

    Force behavior (--force):
        - Clears processed_documents.jsonl
        - Overwrites output files from scratch
    """
    input_dir = Path(input_dir) if input_dir else PROJECT_ROOT / "data"
    output_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "data"

    if batch_size is None:
        batch_size = EXTRACTION_BATCH_SIZE

    # Resolve output paths
    evidence_path = output_dir / "extracted_evidence.jsonl"
    review_path = output_dir / "evidence_review.jsonl"
    report_path = output_dir / "extraction_report.json"
    processed_path = output_dir / "processed_documents.jsonl"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Handle --force: clear state
    if force:
        for p in (evidence_path, review_path, report_path, processed_path):
            if p.exists():
                p.unlink()
        if on_log:
            on_log("Cleared previous extraction state (--force)")

    # Load classified documents
    classified_path = input_dir / "classified_documents.jsonl"
    if not classified_path.exists():
        raise FileNotFoundError(f"classified_documents.jsonl not found at {classified_path}. Run Milestone 2 first.")

    classified_docs = _read_classified_documents(str(classified_path))
    if on_log:
        on_log(f"Loaded {len(classified_docs)} classified documents")

    # Load pages
    pages_path = input_dir / "pages.jsonl"
    if not pages_path.exists():
        raise FileNotFoundError(f"pages.jsonl not found at {pages_path}. Run Milestone 1 first.")

    all_pages = _read_pages(str(pages_path))
    if on_log:
        on_log(f"Loaded {len(all_pages)} page records")

    # Group pages by document
    pages_by_doc = _group_pages_by_document(all_pages)

    # Filter eligible documents
    eligible_docs, skipped_docs = _filter_eligible_documents(classified_docs)
    if on_log:
        on_log(f"Eligible for extraction: {len(eligible_docs)}, Skipped: {len(skipped_docs)}")

    # Load processed state for resume
    processed_state = _read_processed_docs(processed_path)
    processed_ids = {doc_id for doc_id, rec in processed_state.items() if rec.get("status") == "processed"}
    failed_ids = {doc_id for doc_id, rec in processed_state.items() if rec.get("status") == "failed"}

    if processed_ids or failed_ids:
        if on_log:
            on_log(f"Resume: {len(processed_ids)} processed, {len(failed_ids)} failed (will retry)")

    # Determine which docs to process: not processed + previously failed
    docs_to_process = []
    docs_skipped_resume = []
    for doc in eligible_docs:
        if doc.document_id in processed_ids:
            docs_skipped_resume.append(doc)
        else:
            docs_to_process.append(doc)

    if on_log:
        on_log(f"To process: {len(docs_to_process)} docs ({len(docs_skipped_resume)} already processed)")

    if limit is not None and not force:
        # In resume mode, limit applies to NEW docs only
        docs_to_process = docs_to_process[:limit]
        if on_log:
            on_log(f"Limited to {len(docs_to_process)} new documents")
    elif limit is not None and force:
        docs_to_process = docs_to_process[:limit]
        if on_log:
            on_log(f"Limited to {len(docs_to_process)} documents")

    # Initialize orchestrator
    try:
        orchestrator = ModelOrchestrator(on_log=on_log)
        if on_log:
            available = orchestrator.get_available_models()
            on_log(f"Model orchestrator initialized ({len(available)} models available)")
            if primary_model:
                on_log(f"Primary model override: {primary_model}")
    except RuntimeError as e:
        raise RuntimeError(f"Failed to initialize orchestrator: {e}")

    # Process documents in batches
    all_evidence: list[EvidenceItem] = []
    all_review: list[EvidenceItem] = []
    report = ExtractionReport()
    report.total_documents_processed = len(classified_docs)
    report.documents_skipped = len(skipped_docs) + len(docs_skipped_resume)
    model_usage: dict[str, int] = {}

    total_batches = (len(docs_to_process) + batch_size - 1) // batch_size if docs_to_process else 0

    for batch_idx in range(0, len(docs_to_process), batch_size):
        batch_docs = docs_to_process[batch_idx:batch_idx + batch_size]
        batch_num = batch_idx // batch_size + 1

        if on_log:
            doc_ids = ", ".join(d.document_id[:16] for d in batch_docs)
            on_log(f"  [batch {batch_num}/{total_batches}] Processing {len(batch_docs)} docs: {doc_ids}")

        # Prepare batch inputs
        batch_inputs: list[tuple[ClassifiedDocument, list[PageRecord]]] = []
        batch_doc_order: list[ClassifiedDocument] = []

        for doc in batch_docs:
            doc_pages = pages_by_doc.get(doc.document_id, [])
            if not doc_pages:
                report.documents_failed += 1
                report.failures.append({
                    "document_id": doc.document_id,
                    "error": "No pages found for document",
                })
                _append_processed_doc(processed_path, {
                    "document_id": doc.document_id,
                    "status": "failed",
                    "model": "none",
                    "timestamp": _utc_now_iso(),
                    "evidence_count": 0,
                    "error": "No pages found",
                })
                continue
            batch_inputs.append((doc, doc_pages))
            batch_doc_order.append(doc)

        if not batch_inputs:
            continue

        # Use orchestrator for multi-model failover
        batch_result = orchestrator.extract_batch(batch_inputs, batch_id=batch_num)

        # Track model usage
        model_usage[batch_result.model] = model_usage.get(batch_result.model, 0) + 1

        # Delay between batches and reset cooldowns for fresh attempts
        if batch_num < total_batches:
            if on_log:
                on_log(f"    Waiting {BATCH_DELAY_SECONDS}s before next batch...")
            time.sleep(BATCH_DELAY_SECONDS)
            orchestrator.reset_cooldowns()

        if batch_result.status == "failed":
            for doc in batch_doc_order:
                report.documents_failed += 1
                report.failures.append({
                    "document_id": doc.document_id,
                    "error": batch_result.error or "Batch failed",
                    "model": batch_result.model,
                })
                _append_processed_doc(processed_path, {
                    "document_id": doc.document_id,
                    "status": "failed",
                    "model": batch_result.model,
                    "timestamp": _utc_now_iso(),
                    "evidence_count": 0,
                    "error": batch_result.error,
                })
            if on_log:
                on_log(f"    ! Batch {batch_num} failed: {batch_result.error}")
            continue

        # Aggregate results per document
        for doc, result in zip(batch_doc_order, batch_result.results):
            doc_evidence = result.evidence_items
            doc_review = result.review_items

            if doc_evidence:
                report.documents_with_evidence += 1
                all_evidence.extend(doc_evidence)
                _append_evidence_items(evidence_path, doc_evidence)
            else:
                report.documents_no_evidence += 1

            if doc_review:
                all_review.extend(doc_review)
                _append_review_items(review_path, doc_review)

            report.total_evidence_items += len(doc_evidence)
            for item in doc_evidence:
                report.by_field[item.field] = report.by_field.get(item.field, 0) + 1
                report.by_document_type[doc.document_type] = report.by_document_type.get(doc.document_type, 0) + 1
                report.by_extraction_method[item.extraction_method] = report.by_extraction_method.get(item.extraction_method, 0) + 1

                if item.status == EvidenceStatus.VERIFIED.value:
                    report.verified_items += 1
                elif item.status == EvidenceStatus.CONFLICT.value:
                    report.conflict_items += 1

            for item in doc_review:
                report.review_items += 1

            # Record processed state
            status = "processed" if doc_evidence else "no_evidence"
            if result.errors:
                status = "failed"
                report.failures.append({
                    "document_id": doc.document_id,
                    "errors": result.errors,
                    "model": batch_result.model,
                })

            _append_processed_doc(processed_path, {
                "document_id": doc.document_id,
                "status": status,
                "model": batch_result.model,
                "timestamp": _utc_now_iso(),
                "evidence_count": len(doc_evidence),
            })

    # Add skipped documents to review (only in force mode or first run)
    if force or not processed_ids:
        for doc in skipped_docs:
            item = _make_skipped_review_item(doc)
            all_review.append(item)
            _append_review_items(review_path, [item])
            report.review_items += 1

    # Finalize report
    report.metadata = {
        "pipeline_version": VERSION,
        "generated_at": _utc_now_iso(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "limit": limit,
        "batch_size": batch_size,
        "primary_model": primary_model,
        "model_usage": model_usage,
        "partial": limit is not None,
        "resumed": bool(processed_ids),
        "previously_processed": len(processed_ids),
        "previously_failed": len(failed_ids),
    }

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report.as_json(), fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    if on_log:
        on_log(f"\nExtraction complete:")
        on_log(f"  Documents with evidence: {report.documents_with_evidence}")
        on_log(f"  Documents no evidence: {report.documents_no_evidence}")
        on_log(f"  Documents failed: {report.documents_failed}")
        on_log(f"  Total evidence items: {report.total_evidence_items}")
        on_log(f"  Verified: {report.verified_items}")
        on_log(f"  Conflicts: {report.conflict_items}")
        on_log(f"  Review items: {report.review_items}")

    return report
