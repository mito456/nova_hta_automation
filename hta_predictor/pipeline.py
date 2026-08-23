"""Deterministic ingestion pipeline orchestration."""

from __future__ import annotations

from datetime import datetime, timezone

from .config import (
    DOCUMENT_ID_ALGORITHM,
    LOW_TEXT_PAGE_NON_WS,
    PROJECT_ROOT,
    VERSION,
    resolve_source_dir,
)
from .extractors import extract_dispatch
from .models import (
    DocumentRecord,
    ExtractionStatus,
    IngestionReport,
    PageRecord,
    ParseStatus,
    ScanRecord,
)
from .scanner import scan_directory
from .util import sha256_of_file
from .writer import write_manifests


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _classify_bucket(file_type: str) -> str:
    if file_type == "pdf":
        return "pdf"
    if file_type == "html":
        return "html"
    return "other"


def _build_document(
    scan: ScanRecord,
    status: str,
    page_count: int = 0,
    needs_ocr: bool = False,
    ocr_performed: bool = False,
    duplicate_of: str | None = None,
    low_text_pages: int = 0,
    empty_pages: int = 0,
    extraction_failed_pages: int = 0,
    error: str | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        document_id=scan.document_id,
        relative_path=scan.relative_path,
        filename=scan.filename,
        file_type=scan.file_type,
        file_size_bytes=scan.file_size_bytes,
        sha256=scan.sha256,
        modified_at=_iso_utc(scan.modified_at),
        parse_status=status,
        page_count=page_count,
        needs_ocr=needs_ocr,
        ocr_performed=ocr_performed,
        duplicate_of=duplicate_of,
        low_text_pages=low_text_pages,
        empty_pages=empty_pages,
        extraction_failed_pages=extraction_failed_pages,
        error=error,
    )


def _parse_one(scan: ScanRecord) -> tuple[DocumentRecord, list[PageRecord], str | None]:
    """Parse a single document. Returns (doc_record, page_records, error)."""
    if scan.file_type == "unknown":
        return (
            _build_document(
                scan,
                ParseStatus.UNSUPPORTED.value,
                error=f"unsupported file type (extension unknown): {scan.filename}",
            ),
            [],
            f"unsupported file type: {scan.filename}",
        )
    try:
        result = extract_dispatch(scan.file_type, scan.long_path, LOW_TEXT_PAGE_NON_WS)
    except Exception as exc:  # noqa: BLE001 - surfaced to the report
        msg = f"{type(exc).__name__}: {exc}"
        return _build_document(scan, ParseStatus.FAILED.value, error=msg), [], msg

    pages: list[PageRecord] = []
    for idx, text in enumerate(result.page_texts, start=1):
        if idx in result.failed_pages:
            status = ExtractionStatus.FAILED.value
        else:
            status = ExtractionStatus.COMPLETE.value
        pages.append(
            PageRecord(
                document_id=scan.document_id,
                page_number=idx,
                text=text,
                text_length=len(text),
                extraction_status=status,
                empty=(idx in result.empty_pages),
                low_text=(idx in result.low_text_pages),
            )
        )
    doc = _build_document(
        scan,
        ParseStatus.COMPLETE.value,
        page_count=result.page_count,
        needs_ocr=result.needs_ocr,
        ocr_performed=result.ocr_performed,
        low_text_pages=len(result.low_text_pages),
        empty_pages=len(result.empty_pages),
        extraction_failed_pages=len(result.failed_pages),
    )
    return doc, pages, None


def run_pipeline(
    source_dir,
    output_dir,
    limit: int | None = None,
    force: bool = False,
    on_log=None,
) -> IngestionReport:
    """Run the ingestion pipeline end-to-end and write artifacts to *output_dir*."""
    import os

    src_root = resolve_source_dir(source_dir)
    if not os.path.isdir(src_root):
        raise FileNotFoundError(f"source directory does not exist: {src_root}")

    from .config import DOCUMENTS_OUT, PAGES_OUT, REPORT_OUT

    if not force:
        existing = [
            os.path.basename(p)
            for p in (
                os.path.join(output_dir, os.path.basename(DOCUMENTS_OUT)),
                os.path.join(output_dir, os.path.basename(PAGES_OUT)),
                os.path.join(output_dir, os.path.basename(REPORT_OUT)),
            )
            if os.path.exists(p)
        ]
        if existing:
            raise RuntimeError(
                "output artifacts already exist ("
                + ", ".join(existing)
                + "); pass force=True to overwrite"
            )

    scan_records = scan_directory(src_root)
    if limit is not None:
        scan_records = scan_records[:limit]

    # --- hashing -----------------------------------------------------------------
    for rec in scan_records:
        rec.sha256 = sha256_of_file(rec.long_path)

    # --- duplicate detection (deterministic: first-in-sorted-order is canonical)
    sha_to_canonical: dict[str, str] = {}
    duplicates_of: dict[str, str] = {}
    for rec in scan_records:
        if rec.sha256 in sha_to_canonical:
            duplicates_of[rec.document_id] = sha_to_canonical[rec.sha256]
        else:
            sha_to_canonical[rec.sha256] = rec.document_id

    # --- parse -------------------------------------------------------------------
    documents: list[DocumentRecord] = []
    pages: list[PageRecord] = []
    for rec in scan_records:
        if rec.document_id in duplicates_of:
            documents.append(
                _build_document(
                    rec,
                    ParseStatus.DUPLICATE.value,
                    duplicate_of=duplicates_of[rec.document_id],
                )
            )
            continue
        if on_log:
            on_log(f"parsing {rec.relative_path}")
        doc, page_recs, error = _parse_one(rec)
        documents.append(doc)
        pages.extend(page_recs)
        if error and on_log:
            on_log(f"  ! {error}")

    # --- quality / integrity checks ------------------------------------------------
    doc_ids = {d.document_id for d in documents}
    orphan_pages = [p for p in pages if p.document_id not in doc_ids]
    missing_extraction = 0
    for d in documents:
        if d.parse_status == ParseStatus.COMPLETE.value:
            page_nums = {p.page_number for p in pages if p.document_id == d.document_id}
            if len(page_nums) != d.page_count:
                missing_extraction += 1

    report = _build_report(
        documents,
        pages,
        duplicates_of,
        sha_to_canonical,
        scan_records,
        orphan_pages,
        missing_extraction,
        source_dir=src_root,
        limit=limit,
    )

    write_manifests(documents, pages, report, output_dir=output_dir, force=force)
    return report


def _build_report(
    documents: list[DocumentRecord],
    pages: list[PageRecord],
    duplicates_of: dict[str, str],
    sha_to_canonical: dict[str, str],
    scan_records: list[ScanRecord],
    orphan_pages: list[PageRecord],
    missing_extraction: int,
    source_dir,
    limit: int | None,
) -> IngestionReport:
    report = IngestionReport(
        documents_scanned=len(scan_records),
        pages_extracted=len(pages),
        duplicate_files=len(duplicates_of),
        missing_page_extraction=missing_extraction,
    )
    for d in documents:
        bucket = _classify_bucket(d.file_type)
        if bucket == "pdf":
            report.pdf_count += 1
        elif bucket == "html":
            report.html_count += 1
        else:
            report.other_count += 1
        if d.parse_status == ParseStatus.COMPLETE.value:
            report.documents_parsed += 1
            report.empty_pages += d.empty_pages
            report.low_text_pages += d.low_text_pages
            report.extraction_failed_pages += d.extraction_failed_pages
            if d.needs_ocr:
                report.documents_needing_ocr += 1
        elif d.parse_status in (ParseStatus.FAILED.value, ParseStatus.UNSUPPORTED.value):
            report.documents_failed += 1
            report.failures.append(
                {
                    "relative_path": d.relative_path,
                    "file_type": d.file_type,
                    "parse_status": d.parse_status,
                    "error": d.error or "unknown error",
                }
            )

    # document-ID integrity: pages must reference an existing document id.
    if orphan_pages:
        report.failures.append(
            {
                "relative_path": "pages.jsonl",
                "file_type": "n/a",
                "parse_status": "integrity",
                "error": (
                    f"{len(orphan_pages)} page record(s) reference a missing "
                    "document_id"
                ),
            }
        )

    # duplicate map: canonical sha -> duplicate relative paths
    canonical_paths: dict[str, str] = {
        d.document_id: d.relative_path for d in documents
    }
    by_sha: dict[str, list[str]] = {}
    for dup_id, canon_id in duplicates_of.items():
        by_sha.setdefault(canon_id, []).append(dup_id)
    report.duplicates = {
        canonical_paths[canon_id]: [canonical_paths.get(dup_id, dup_id) for dup_id in dup_ids]
        for canon_id, dup_ids in by_sha.items()
    }

    report.metadata = {
        "pipeline_version": VERSION,
        "document_id_algorithm": DOCUMENT_ID_ALGORITHM,
        "generated_at": _utc_now_iso(),
        "source_dir": str(source_dir),
        "source_relative_to_project_root": str(source_dir).replace(str(PROJECT_ROOT), "."),
        "limit": limit,
        "partial": limit is not None,
        "ocr_performed": False,
        "extended_length_paths_used": True,
    }
    return report