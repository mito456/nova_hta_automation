"""Writers and report aggregation for Milestone 2.5 verification outputs.

Outputs (all under data/):
- classification_verification.jsonl   every field-level verification result
- classification_disagreements.jsonl  only disagree/uncertain/insufficient/
                                      probable_rule_error/api_failure rows
- classification_verified.jsonl       original classification + verification
                                      metadata (originals never replaced)
- verification_failures.jsonl         API failures, timeouts, invalid JSON,
                                      schema failures, retry exhaustion
- verification_report.json            aggregate audit statistics

All JSONL writes are atomic and append-friendly to support resume.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .config import (
    CLASSIFICATION_DISAGREEMENTS_OUT,
    CLASSIFICATION_VERIFICATION_OUT,
    CLASSIFICATION_VERIFIED_OUT,
    VERIFICATION_REPORT_OUT,
    VERIFICATION_FAILURES_OUT,
)
from .verification_models import (
    DISAGREEMENT_STATUSES,
    DocumentVerificationSummary,
    FieldVerificationResult,
    VerificationFailure,
)

FIELD_ORDER = [
    "appraisal_id",
    "asset_name",
    "lifecycle_stage",
    "document_type",
    "document_role",
    "version_status",
    "relevance",
]


def _result_to_row(result: FieldVerificationResult) -> dict:
    return result.model_dump()


def append_jsonl(path: str | Path, rows: list[dict]) -> None:
    """Append rows to a JSONL file atomically enough for resume support."""
    if not rows:
        return
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_jsonl_atomic(path: str | Path, rows: list[dict]) -> None:
    """Write a complete JSONL file via a temp file + atomic replace."""
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_failure_records(failures: list[VerificationFailure], path=None) -> int:
    """Append structured failure records; returns count written."""
    path = path or VERIFICATION_FAILURES_OUT
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for f in failures:
        row = f.model_dump()
        if not row.get("timestamp"):
            row["timestamp"] = now
        rows.append(row)
    append_jsonl(path, rows)
    return len(rows)


def read_existing_results(path: str | Path) -> dict[str, list[dict]]:
    """Load prior field-level results keyed by document_id (resume support)."""
    completed: dict[str, list[dict]] = {}
    if not os.path.exists(path):
        return completed
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn final line from an interrupted run
            doc_id = row.get("document_id")
            if doc_id:
                completed.setdefault(doc_id, []).append(row)
    return completed


def build_verified_rows(
    classified_row: dict,
    field_results: list[FieldVerificationResult],
) -> dict:
    """Original classification plus per-field verification metadata.

    Original fields are preserved verbatim; verification data lives in
    suffixed companion keys only.
    """
    row = dict(classified_row)
    by_field = {r.field: r for r in field_results}
    for name in FIELD_ORDER:
        r = by_field.get(name)
        row[f"{name}_verification_status"] = r.verification_status if r else None
        row[f"{name}_verified_value"] = r.verified_value if r else None
        row[f"{name}_verification_confidence"] = (
            round(r.verification_confidence, 4) if r else None
        )
    row["verification_strategy"] = field_results[0].verification_strategy if field_results else None
    row["verification_needs_followup"] = any(r.needs_followup for r in field_results)
    return row


class VerificationReportBuilder:
    """Aggregates verification statistics into the final report."""

    def __init__(self) -> None:
        self.total_documents = 0
        self.documents_verified = 0
        self.documents_with_api_failure = 0
        self.total_fields_verified = 0
        self.status_counts: Counter = Counter()
        self.documents_needing_followup = 0
        self.partial_agreement_documents = 0
        self.agreement_by_field: dict[str, Counter] = {f: Counter() for f in FIELD_ORDER}
        self.doc_type_counter: Counter = Counter()      # verified_correct per doc type
        self.doc_type_total: Counter = Counter()
        self.lifecycle_counter: Counter = Counter()
        self.lifecycle_total: Counter = Counter()
        self.relevance_counter: Counter = Counter()
        self.relevance_total: Counter = Counter()
        self.tier_counts: Counter = Counter()

    def add_document(
        self,
        summary: DocumentVerificationSummary,
        field_results: list[FieldVerificationResult],
        classified_row: dict | None = None,
    ) -> None:
        self.total_documents += 1
        api_failed = any(r.verification_status == "api_failure" for r in field_results)
        if not api_failed:
            self.documents_verified += 1
        else:
            self.documents_with_api_failure += 1
        self.total_fields_verified += len(field_results)
        self.tier_counts[str(summary.tier)] += 1
        if summary.needs_followup:
            self.documents_needing_followup += 1

        for r in field_results:
            status = r.verification_status
            # probable_rule_error is a disagreement-family outcome.
            label = "probable_rule_error" if status == "probable_rule_error" else status
            self.status_counts[label] += 1
            if r.field in self.agreement_by_field:
                self.agreement_by_field[r.field][label] += 1

        if classified_row is not None and not api_failed:
            doc_type = classified_row.get("document_type", "unknown")
            lifecycle = classified_row.get("lifecycle_stage", "unknown")
            relevance = classified_row.get("relevance", "unknown")
            agree_count = sum(1 for r in field_results if r.verification_status == "agree")
            full_agreement = agree_count == len(field_results)
            if 0 < agree_count < len(field_results):
                self.partial_agreement_documents += 1
            bucket = "full_agreement" if full_agreement else "partial_or_disagreement"
            self.doc_type_total[doc_type] += 1
            self.doc_type_counter[(doc_type, bucket)] += 1
            self.lifecycle_total[lifecycle] += 1
            self.lifecycle_counter[(lifecycle, bucket)] += 1
            self.relevance_total[relevance] += 1
            self.relevance_counter[(relevance, bucket)] += 1

    def build(self, client=None) -> dict:
        sc = self.status_counts
        full_agreement = sc.get("agree", 0)
        probable_rule_errors = sc.get("probable_rule_error", 0)
        disagreements = sc.get("disagree", 0)
        uncertain = sc.get("uncertain", 0)
        insufficient = sc.get("insufficient_evidence", 0)
        not_applicable = sc.get("not_applicable", 0)
        api_failures = sc.get("api_failure", 0)

        primary = getattr(self, "primary_model_calls", 0)
        secondary = judge = 0
        retries = 0
        calls_by_model: dict[str, int] = {}
        if client is not None:
            calls_by_model = dict(client.calls_by_model)
            retries = client.retries
            primary = calls_by_model.get(client.primary_model_name, 0)
            secondary = sum(
                n for m, n in calls_by_model.items() if m == client.secondary_model_name
            )
            judge = sum(n for m, n in calls_by_model.items() if m == client.judge_model_name)
            # A model used for several roles is counted once per role below is
            # intentionally approximate; exact per-role attribution comes from
            # engine stage labels when models differ.

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "audit_type": "independent_ai_classification_verification",
            "note": (
                "This is an AI verification audit of deterministic classifications, "
                "not a labeled ground-truth benchmark. Model agreement must not be "
                "described as accuracy."
            ),
            "total_documents": self.total_documents,
            "documents_verified": self.documents_verified,
            "documents_with_api_failure": self.documents_with_api_failure,
            "total_fields_verified": self.total_fields_verified,
            "fields_per_document": len(FIELD_ORDER),
            "full_agreement_count": full_agreement,
            "partial_agreement_count": self.partial_agreement_documents,
            "disagreement_count": disagreements,
            "uncertain_count": uncertain,
            "insufficient_evidence_count": insufficient,
            "not_applicable_count": not_applicable,
            "probable_rule_errors": probable_rule_errors,
            "documents_needing_followup": self.documents_needing_followup,
            "primary_model_calls": primary,
            "secondary_model_calls": secondary,
            "judge_model_calls": judge,
            "calls_by_model": calls_by_model,
            "api_failures": api_failures,
            "retries": retries,
            "documents_by_tier": dict(self.tier_counts),
            "agreement_by_field": {
                f: dict(counter) for f, counter in self.agreement_by_field.items()
            },
            "agreement_by_document_type": self._bucket_view(
                self.doc_type_counter, self.doc_type_total
            ),
            "agreement_by_lifecycle_stage": self._bucket_view(
                self.lifecycle_counter, self.lifecycle_total
            ),
            "agreement_by_relevance": self._bucket_view(
                self.relevance_counter, self.relevance_total
            ),
            "outcome_categories": {
                "verified_correct": full_agreement,
                "probable_rule_error": probable_rule_errors,
                "insufficient_evidence": insufficient,
                "model_disagreement": disagreements + uncertain,
                "api_failure": api_failures,
            },
        }
        return report

    @staticmethod
    def _bucket_view(counter: Counter, totals: Counter) -> dict:
        out = {}
        for key in sorted(totals):
            total = totals[key]
            full = counter.get((key, "full_agreement"), 0)
            out[key] = {
                "documents": total,
                "full_agreement": full,
                "full_agreement_rate": round(full / total, 4) if total else 0.0,
            }
        return out


def write_report(report: dict, path=None) -> str:
    path = os.fspath(path or VERIFICATION_REPORT_OUT)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


__all__ = [
    "append_jsonl",
    "write_jsonl_atomic",
    "write_failure_records",
    "read_existing_results",
    "build_verified_rows",
    "VerificationReportBuilder",
    "write_report",
    "DISAGREEMENT_STATUSES",
]
