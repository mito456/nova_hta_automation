#!/usr/bin/env python
"""Milestone 2.5 CLI: independent AI verification of Milestone 2 classifications.

Usage:
    python scripts/verify_classification.py --force                  # full run
    python scripts/verify_classification.py --limit 10 --force       # subset
    python scripts/verify_classification.py --appraisal-id TA875 --force
    python scripts/verify_classification.py --review-only --force    # review cases only
    python scripts/verify_classification.py --single-model --force   # one verifier only

Resume: completed documents are skipped automatically; --force restarts.
classified_documents.jsonl is never modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import (  # noqa: E402
    CLASSIFICATION_DISAGREEMENTS_OUT,
    CLASSIFICATION_VERIFICATION_OUT,
    CLASSIFICATION_VERIFIED_OUT,
    DATA_DIR,
    DOCUMENTS_OUT,
    GEMINI_JUDGE_MODEL,
    GEMINI_PRIMARY_MODEL,
    GEMINI_REQUEST_DELAY_SECONDS,
    GEMINI_SECONDARY_MODEL,
    PAGES_OUT,
    VERIFICATION_FAILURES_OUT,
    VERIFICATION_REPORT_OUT,
    resolve_judge_model,
    resolve_secondary_model,
    validate_verification_config,
)
from hta_predictor.verification_client import GeminiVerifierClient  # noqa: E402
from hta_predictor.verification_context import build_verification_context  # noqa: E402
from hta_predictor.verification_engine import VerificationEngine  # noqa: E402
from hta_predictor.verification_models import (  # noqa: E402
    DISAGREEMENT_STATUSES,
    DocumentVerificationSummary,
    FieldVerificationResult,
)
from hta_predictor.verification_writer import (  # noqa: E402
    VerificationReportBuilder,
    append_jsonl,
    build_verified_rows,
    read_existing_results,
    write_failure_records,
    write_jsonl_atomic,
    write_report,
)


def _result_to_row(result: FieldVerificationResult) -> dict:
    return result.model_dump()


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_pages_index(path: str) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            index.setdefault(row["document_id"], []).append(row)
    return index


def _is_complete(doc_results: list[dict]) -> bool:
    """A document is complete when all its field results exist and none hit API failure."""
    if len(doc_results) < 7:
        return False
    return all(r.get("verification_status") != "api_failure" for r in doc_results)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_classification.py",
        description=(
            "Independent AI (Gemini) audit of the deterministic Milestone 2 "
            "classification layer."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="Verify only the first N documents.")
    parser.add_argument("--force", action="store_true", help="Re-verify everything, ignoring prior results.")
    parser.add_argument("--appraisal-id", default=None, help="Verify only documents of this appraisal ID.")
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="Verify only documents flagged needs_review by Milestone 2.",
    )
    parser.add_argument(
        "--single-model",
        action="store_true",
        help="Use only the primary verifier model (tier 1 behaviour everywhere).",
    )
    parser.add_argument("--input-dir", default=None, help="Directory containing input JSONL files.")
    parser.add_argument("--output-dir", default=None, help="Directory for verification artifacts.")
    args = parser.parse_args(argv)

    input_dir = args.input_dir or str(DATA_DIR)
    output_dir = args.output_dir or str(DATA_DIR)
    if not os.path.isabs(input_dir):
        input_dir = os.path.join(PROJECT_ROOT, input_dir)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    verification_out = os.path.join(output_dir, os.path.basename(str(CLASSIFICATION_VERIFICATION_OUT)))
    disagreements_out = os.path.join(output_dir, os.path.basename(str(CLASSIFICATION_DISAGREEMENTS_OUT)))
    verified_out = os.path.join(output_dir, os.path.basename(str(CLASSIFICATION_VERIFIED_OUT)))
    failures_out = os.path.join(output_dir, os.path.basename(str(VERIFICATION_FAILURES_OUT)))
    report_out = os.path.join(output_dir, os.path.basename(str(VERIFICATION_REPORT_OUT)))

    print("=== Milestone 2.5: Independent AI Classification Verification ===")
    print(f"input dir  : {input_dir}")
    print(f"output dir : {output_dir}")
    if args.limit is not None:
        print(f"limit      : {args.limit}")
    if args.appraisal_id:
        print(f"appraisal  : {args.appraisal_id}")
    if args.review_only:
        print("mode       : review-only")
    if args.single_model:
        print("mode       : single-model")

    # --- configuration validation (before any Gemini call) ---------------
    valid, error = validate_verification_config()
    if not valid:
        print(f"configuration error: {error}", file=sys.stderr)
        return 1

    primary_model = GEMINI_PRIMARY_MODEL
    secondary_model = resolve_secondary_model()
    judge_model = resolve_judge_model()
    print(f"primary model   : {primary_model}")
    print(f"secondary model : {secondary_model}" + (" (same as primary)" if secondary_model == primary_model else ""))
    print(f"judge model     : {judge_model}" + (" (same as primary)" if judge_model == primary_model else ""))

    # --- inputs -----------------------------------------------------------
    classified_path = os.path.join(input_dir, "classified_documents.jsonl")
    documents_path = os.path.join(input_dir, "documents.jsonl")
    pages_path = os.path.join(input_dir, "pages.jsonl")
    for required in (classified_path, documents_path, pages_path):
        if not os.path.exists(required):
            print(f"error: missing input file: {required}", file=sys.stderr)
            return 2

    classified_rows = _read_jsonl(classified_path)
    doc_records = {d["document_id"]: d for d in _read_jsonl(documents_path)}
    print(f"loaded {len(classified_rows)} classified documents")

    print("loading pages index ...")
    pages_index = _load_pages_index(pages_path)
    print(f"pages loaded for {len(pages_index)} documents")

    # --- selection --------------------------------------------------------
    selected = classified_rows
    if args.appraisal_id:
        wanted = args.appraisal_id.strip().upper()
        selected = [c for c in selected if (c.get("appraisal_id") or "").upper() == wanted]
    if args.review_only:
        selected = [c for c in selected if c.get("needs_review")]

    # Deterministic processing order.
    selected.sort(key=lambda c: c["document_id"])

    if not selected:
        print("no documents match the selection criteria")
        return 0

    # --- resume support ----------------------------------------------------
    if args.force:
        prior_results: dict[str, list[dict]] = {}
        processed_ids: set[str] = set()
        if os.path.exists(verification_out):
            os.remove(verification_out)
        if os.path.exists(disagreements_out):
            os.remove(disagreements_out)
        if os.path.exists(failures_out):
            os.remove(failures_out)
    else:
        prior_results = read_existing_results(verification_out)
        processed_ids = {
            doc_id for doc_id, rows in prior_results.items() if _is_complete(rows)
        }
        if processed_ids:
            print(f"resume: {len(processed_ids)} documents already verified will be skipped")

    to_verify = [c for c in selected if c["document_id"] not in processed_ids]

    # --- apply limit AFTER resume exclusion so eligible docs aren't skipped ---
    if args.limit is not None:
        to_verify = to_verify[: args.limit]

    if not to_verify:
        print("no documents match the selection criteria")
        return 0

    if not to_verify:
        print("no documents match the selection criteria")
        return 0

    print(f"documents to verify : {len(to_verify)}")

    # --- engine -------------------------------------------------------------
    try:
        client = GeminiVerifierClient(
            request_delay_seconds=GEMINI_REQUEST_DELAY_SECONDS,
            primary_model_name=primary_model,
            secondary_model_name=secondary_model,
            judge_model_name=judge_model,
        )
    except Exception as exc:  # noqa: BLE001 - config problems must stop cleanly
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1

    engine = VerificationEngine(
        client,
        primary_model=primary_model,
        secondary_model=secondary_model,
        judge_model=judge_model,
        single_model=args.single_model,
    )

    # --- run ------------------------------------------------------------------
    report_builder = VerificationReportBuilder()

    # Prior results feed the report so resumed runs aggregate correctly.
    prior_by_id = {c["document_id"]: c for c in classified_rows}
    for doc_id, rows in prior_results.items():
        if doc_id in processed_ids:
            field_results = [FieldVerificationResult(**r) for r in rows]
            tiers = {r.verification_strategy for r in field_results}
            summary = DocumentVerificationSummary(
                document_id=doc_id,
                appraisal_id=field_results[0].appraisal_id if field_results else None,
                asset_name=field_results[0].asset_name if field_results else None,
                strategy=sorted(tiers)[0] if tiers else "",
                fields_verified=len(field_results),
                needs_followup=any(r.needs_followup for r in field_results),
            )
            report_builder.add_document(summary, field_results, prior_by_id.get(doc_id))

    start = time.time()
    total = len(to_verify)
    failure_count = 0
    disagreement_rows_buffer: list[dict] = []
    verification_rows_buffer: list[dict] = []

    for i, classified in enumerate(to_verify, start=1):
        doc_id = classified["document_id"]
        record = doc_records.get(doc_id, {})
        pages = pages_index.get(doc_id, [])
        context = build_verification_context(record, classified, pages)

        label = classified.get("appraisal_id") or "-"
        try:
            outcome = engine.verify_document(context)
        except Exception as exc:  # noqa: BLE001 - never crash the whole run
            print(
                f"[{i}/{total}] ERROR {doc_id[:12]} ({label}): unexpected {type(exc).__name__}: {exc}",
                flush=True,
            )
            traceback.print_exc()
            continue

        # Persist incrementally (resume-safe).
        result_rows = [_result_to_row(r) for r in outcome.field_results]
        append_jsonl(verification_out, result_rows)
        verification_rows_buffer.extend(result_rows)

        dis_rows = [
            r for r in result_rows if r["verification_status"] in DISAGREEMENT_STATUSES
        ]
        if dis_rows:
            disagreement_rows_buffer.extend(dis_rows)
            append_jsonl(disagreements_out, dis_rows)

        if outcome.failures:
            failure_count += len(outcome.failures)
            write_failure_records(outcome.failures, failures_out)
            for f in outcome.failures:
                print(
                    f"[{i}/{total}] FAILURE {doc_id[:12]} ({label}) "
                    f"{f.failure_type} via {f.model}: {f.error[:120]}",
                    flush=True,
                )

        s = outcome.summary
        flag = " FOLLOWUP" if s.needs_followup else ""
        print(
            f"[{i}/{total}] {doc_id[:12]} ({label}) tier={s.tier} "
            f"agree={s.agree_count} disagree={s.disagree_count} "
            f"uncertain={s.uncertain_count} insufficient={s.insufficient_evidence_count} "
            f"rule_error={s.probable_rule_error_count}{flag}",
            flush=True,
        )

        report_builder.add_document(outcome.summary, outcome.field_results, classified)

    elapsed = time.time() - start

    # --- classification_verified.jsonl --------------------------------------
    results_by_doc: dict[str, list[dict]] = dict(prior_results)
    for row in verification_rows_buffer:
        results_by_doc.setdefault(row["document_id"], []).append(row)

    verified_rows = []
    for classified in classified_rows:
        rows = results_by_doc.get(classified["document_id"])
        if rows:
            try:
                frs = [FieldVerificationResult(**r) for r in rows]
            except Exception:  # noqa: BLE001 - malformed prior rows: leave unverified
                frs = []
        else:
            frs = []
        verified_rows.append(build_verified_rows(classified, frs))
    write_jsonl_atomic(verified_out, verified_rows)

    # --- final report -----------------------------------------------------
    report = report_builder.build(client)
    write_report(report, report_out)

    print("\n--- verification summary ---")
    print(f"documents processed      : {total}")
    print(f"documents verified       : {report['documents_verified']}")
    print(f"documents w/ api failure : {report['documents_with_api_failure']}")
    print(f"fields verified          : {report['total_fields_verified']}")
    print(f"full agreement           : {report['full_agreement_count']}")
    print(f"disagreements            : {report['disagreement_count']}")
    print(f"uncertain                : {report['uncertain_count']}")
    print(f"insufficient evidence    : {report['insufficient_evidence_count']}")
    print(f"probable rule errors     : {report['probable_rule_errors']}")
    print(f"api failures             : {report['api_failures']}")
    print(f"retries                  : {report['retries']}")
    print(f"elapsed seconds          : {elapsed:.1f}")
    print(f"\noutputs:\n  {verification_out}\n  {disagreements_out}\n  {verified_out}\n  {failures_out}\n  {report_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
