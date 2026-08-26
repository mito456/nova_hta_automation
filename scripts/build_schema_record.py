#!/usr/bin/env python3
"""Emit extraction-schema-shaped records from pages.jsonl.

Combines three sources, none of which needs a model call:
  * recovered economic tables  -> economic_evidence.results.icers  (IcerEstimate)
  * parsed EAG/ERG key issues  -> uncertainty_and_reasoning.key_issues
  * verified evidence items    -> traced values elsewhere in the record

Redaction is preserved: an asterisk cell becomes
value_status="redacted_commercial_in_confidence" with value null, never a
dropped row.

Usage: python scripts/build_schema_record.py [--asset semaglutide]
"""
from __future__ import annotations

import argparse, collections, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hta_predictor.table_blocks import extract_table_blocks, REDACT_RUN  # noqa: E402
from hta_predictor.key_issues import parse_key_issues                # noqa: E402

DOC_TYPE_MAP = {
    "final_guidance": "published_guidance",
    "draft_guidance": "final_draft_guidance",
    "final_appraisal_determination": "final_appraisal_determination",
    "appraisal_consultation_document": "appraisal_consultation_document",
    "committee_papers": "eag_erg_report",
    "company_submission": "company_submission_document_b",
    "final_scope": "final_scope",
    "draft_scope": "final_scope",
    "equality_impact_assessment": "equality_impact_assessment",
    "resource_impact": "resource_impact_report",
    "stakeholder_comments": "stakeholder_submission",
    "evidence_review": "healthtech_overview",
    "research": "topic_selection_briefing",
    "information_for_public": "other",
    "project_information": "other",
    "administrative": "other",
    "other": "other",
}
STAGE_MAP = {
    "published_guidance": "final_publication",
    "final_appraisal_determination": "fad_fdg",
    "final_draft_guidance": "fad_fdg",
    "appraisal_consultation_document": "acd_consultation",
    "eag_erg_report": "eag_assessment",
    "company_submission_document_b": "submission",
    "final_scope": "scoping",
    "topic_selection_briefing": "pre_referral",
    "equality_impact_assessment": "scoping",
    "resource_impact_report": "post_publication_review",
    "stakeholder_submission": "acd_consultation",
}
POST_DECISION = {"fad_fdg", "final_publication"}
BASE_OWNER = [
    (re.compile(r"\bcompany\b|\bCS\b", re.I), "company"),
    (re.compile(r"\bER?A?G\b|external assessment", re.I), "eag_erg"),
    (re.compile(r"committee", re.I), "committee_preferred"),
    (re.compile(r"scenario|sensitivity", re.I), "scenario"),
]


def owner_of(caption: str, label: str) -> str | None:
    for rx, val in BASE_OWNER:
        if rx.search(caption) or rx.search(label):
            return val
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="semaglutide")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    docs = {json.loads(l)["document_id"]: json.loads(l)
            for l in open(ROOT / "data/documents.jsonl")}
    clas = {json.loads(l)["document_id"]: json.loads(l)
            for l in open(ROOT / "data/classified_documents.jsonl")}
    # prefer M2.5-corrected document types where the verifier disagreed
    vpath = ROOT / "data/classification_verified.jsonl"
    if vpath.exists():
        for l in open(vpath):
            r = json.loads(l)
            st = r.get("document_type_verification_status")
            if st in ("disagree", "probable_rule_error") and r.get("document_type_verified_value"):
                clas[r["document_id"]]["document_type"] = r["document_type_verified_value"]

    want = {d for d, v in docs.items()
            if args.asset in v["relative_path"].lower() and v["parse_status"] == "complete"}
    pages = collections.defaultdict(list)
    for l in open(ROOT / "data/pages.jsonl"):
        r = json.loads(l)
        if r["document_id"] in want:
            pages[r["document_id"]].append(r)

    records: dict[str, dict] = {}
    for did in want:
        appraisal = clas[did].get("appraisal_id") or "UNKNOWN"
        rec = records.setdefault(appraisal, {
            "appraisal": {"appraisal_id": appraisal,
                          "technology_name": clas[did].get("asset_name"),
                          "company": "Novo Nordisk"},
            "economic_evidence": {"results": {"icers": []}},
            "uncertainty_and_reasoning": {"key_issues": []},
            "extraction_meta": {"documents_ingested": [], "extraction_model":
                                "deterministic (table_blocks + key_issues)",
                                "schema_version": "hta_extraction_schema/1",
                                "leakage_guard": {"violations": []}},
        })
        dtype = DOC_TYPE_MAP.get(clas[did].get("document_type"), "other")
        stage = STAGE_MAP.get(dtype, "submission")
        rec["extraction_meta"]["documents_ingested"].append({
            "document_id": did, "document_type": dtype, "document_stage": stage,
            "file_name": docs[did]["filename"], "page_count": docs[did]["page_count"],
            "parser": "pymupdf+table_blocks",
        })

        ps = sorted(pages[did], key=lambda p: p["page_number"])
        redacted_here = False

        # --- economic tables -> IcerEstimate ---------------------------------
        for p in ps:
            for blk in extract_table_blocks(p["text"], p["page_number"]):
                if blk.icer_column is None:
                    continue
                ci = blk.icer_column - 1
                expected = len(blk.headers) - 1
                for row in blk.rows:
                    if ci >= len(row.cells):
                        continue
                    # A deterministic-sensitivity table has parameter values in
                    # its columns, not ICERs, and its rows do not line up with
                    # the header count. Require alignment before trusting the
                    # ICER column.
                    aligned = len(row.cells) == expected
                    cell = row.cells[ci]
                    if cell.value is None and not cell.redacted and not cell.is_dominant:
                        continue
                    if cell.redacted:
                        redacted_here = True
                    plausible = (cell.redacted or cell.is_dominant
                                 or (cell.value is not None and 300 <= cell.value <= 500000))
                    rec["economic_evidence"]["results"]["icers"].append({
                        "column_aligned": aligned,
                        "plausible_icer": bool(plausible),
                        "value": cell.value,
                        "currency": "GBP", "per": "QALY",
                        "subgroup_label": blk.caption or None,
                        "comparator": REDACT_RUN.sub("[redacted]", row.label).strip(),
                        "base_case_owner": owner_of(blk.caption, row.label),
                        "price_basis": blk.price_basis or "unspecified",
                        "is_dominant": cell.is_dominant or None,
                        "provenance": {
                            "source_document_id": did,
                            "source_document_type": dtype,
                            "source_document_stage": stage,
                            "page_number": blk.page,
                            "table_or_figure_ref": blk.caption or None,
                            "value_status": ("redacted_commercial_in_confidence"
                                             if cell.redacted else "reported"),
                            "asserted_by": ("eag_erg" if owner_of(blk.caption, row.label) == "eag_erg"
                                            else "company"),
                            "extraction_confidence": 0.9 if not cell.redacted else 0.75,
                        },
                    })

        # --- key issues ------------------------------------------------------
        for iss in parse_key_issues(ps):
            d = iss.as_json()
            d["provenance"] = {
                "source_document_id": did, "source_document_type": dtype,
                "source_document_stage": stage, "page_number": iss.page,
                "section_reference": iss.report_section,
                "value_status": "reported", "asserted_by": "eag_erg",
                "extraction_confidence": 0.92,
            }
            rec["uncertainty_and_reasoning"]["key_issues"].append(d)

        d_ing = rec["extraction_meta"]["documents_ingested"][-1]
        d_ing["contains_confidential_redactions"] = redacted_here

    for appraisal, rec in records.items():
        ki = rec["uncertainty_and_reasoning"]["key_issues"]
        rec["uncertainty_and_reasoning"]["key_issue_count"] = len(ki)
        rec["uncertainty_and_reasoning"]["issues_unquantifiable_count"] = sum(
            1 for i in ki if i.get("icer_impact_magnitude") in
            ("cannot_be_quantified", "not_currently_quantified", "unknown"))
        icers = rec["economic_evidence"]["results"]["icers"]
        rec["extraction_meta"]["fields_populated_count"] = len(icers) + len(ki)
        rec["extraction_meta"]["fields_redacted_count"] = sum(
            1 for i in icers
            if i["provenance"]["value_status"] == "redacted_commercial_in_confidence")
        feat_docs = [d for d in rec["extraction_meta"]["documents_ingested"]
                     if d["document_stage"] in POST_DECISION]
        rec["extraction_meta"]["leakage_guard"] = {
            "feature_fields_sourced_only_from_pre_decision_documents": not feat_docs,
            "violations": [d["file_name"] for d in feat_docs],
        }
        rec["extraction_meta"]["extraction_timestamp"] = datetime.now(timezone.utc).isoformat()

    out = Path(args.out) if args.out else ROOT / "data" / args.asset / "schema_records.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=1, ensure_ascii=False))

    print(f"{'appraisal':<10}{'rows':>7}{'trusted':>9}{'redacted':>10}"
          f"{'issues':>8}{'docs':>6}")
    print("-" * 50)
    for a, r in sorted(records.items()):
        ic = r["economic_evidence"]["results"]["icers"]
        good = [i for i in ic if i["column_aligned"] and i["plausible_icer"]]
        red = sum(1 for i in good
                  if i["provenance"]["value_status"] == "redacted_commercial_in_confidence")
        print(f"{a:<10}{len(ic):>7}{len(good):>9}{red:>10}"
              f"{len(r['uncertainty_and_reasoning']['key_issues']):>8}"
              f"{len(r['extraction_meta']['documents_ingested']):>6}")
    print(f"\nwritten -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
