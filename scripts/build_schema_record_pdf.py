#!/usr/bin/env python3
"""Build extraction-schema records from SOURCE PDFs and workbooks.

Supersedes build_schema_record.py, which had to infer table shape from
flattened text. Files are matched to the ingested corpus by SHA-256, so a
record is only emitted for a file whose deterministic document_id already
exists - provenance stays intact.

Usage: python scripts/build_schema_record_pdf.py --papers papers --asset semaglutide
"""
from __future__ import annotations

import argparse, collections, json, os, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hta_predictor.pdf_tables import extract_from_pdf                 # noqa: E402
from hta_predictor.xlsx_sheets import extract_sheets                  # noqa: E402
from hta_predictor.util import sha256_of_file                         # noqa: E402

DOC_TYPE_MAP = {
    "final_guidance": "published_guidance", "draft_guidance": "final_draft_guidance",
    "final_appraisal_determination": "final_appraisal_determination",
    "appraisal_consultation_document": "appraisal_consultation_document",
    "committee_papers": "eag_erg_report", "company_submission": "company_submission_document_b",
    "final_scope": "final_scope", "equality_impact_assessment": "equality_impact_assessment",
    "resource_impact": "resource_impact_report", "stakeholder_comments": "stakeholder_submission",
    "research": "topic_selection_briefing", "administrative": "other", "other": "other",
}
STAGE_MAP = {
    "published_guidance": "final_publication", "final_appraisal_determination": "fad_fdg",
    "final_draft_guidance": "fad_fdg", "appraisal_consultation_document": "acd_consultation",
    "eag_erg_report": "eag_assessment", "company_submission_document_b": "submission",
    "final_scope": "scoping", "resource_impact_report": "post_publication_review",
    "topic_selection_briefing": "pre_referral", "equality_impact_assessment": "scoping",
}
POST_DECISION = {"fad_fdg", "final_publication"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="papers")
    ap.add_argument("--asset", default="semaglutide")
    args = ap.parse_args()

    docs = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/documents.jsonl")}
    by_sha = {d["sha256"]: d for d in docs.values()}
    clas = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/classified_documents.jsonl")}
    vpath = ROOT / "data/classification_verified.jsonl"
    if vpath.exists():
        for l in open(vpath):
            r = json.loads(l)
            if (r.get("document_type_verification_status") in ("disagree", "probable_rule_error")
                    and r.get("document_type_verified_value")):
                clas[r["document_id"]]["document_type"] = r["document_type_verified_value"]

    records: dict[str, dict] = {}
    unmatched: list[str] = []

    for root, _, files in os.walk(ROOT / args.papers):
        for fn in sorted(files):
            if fn == ".DS_Store":
                continue
            path = Path(root) / fn
            src = by_sha.get(sha256_of_file(str(path)))
            if src is None:
                unmatched.append(fn)
                continue
            did = src["document_id"]
            rel = src["relative_path"]
            if args.asset not in rel.lower():
                continue

            appraisal = clas[did].get("appraisal_id") or "UNKNOWN"
            rec = records.setdefault(appraisal, {
                "appraisal": {"appraisal_id": appraisal,
                              "technology_name": clas[did].get("asset_name"),
                              "company": "Novo Nordisk"},
                "economic_evidence": {"results": {"icers": []}},
                "uncertainty_and_reasoning": {"key_issues": []},
                "extraction_meta": {"documents_ingested": [], "schema_version": "hta_extraction_schema/1",
                                    "extraction_model": "layout-aware (pymupdf find_tables + openpyxl)"},
            })
            dtype = DOC_TYPE_MAP.get(clas[did].get("document_type"), "other")
            stage = STAGE_MAP.get(dtype, "submission")
            prov_base = {"source_document_id": did, "source_document_type": dtype,
                         "source_document_stage": stage}
            redacted_here = False
            n_pages = None

            if path.suffix.lower() == ".pdf":
                for pno, econ, issues in extract_from_pdf(str(path)):
                    for e in econ:
                        ci = e.icer_column - 1
                        for label, cells in e.rows:
                            if ci >= len(cells):
                                continue
                            c = cells[ci]
                            if c.blank:
                                continue          # genuinely no ICER for this row
                            if c.value is None and not c.redacted and not c.is_dominant:
                                continue
                            if c.redacted:
                                redacted_here = True
                            rec["economic_evidence"]["results"]["icers"].append({
                                "value": c.value, "currency": "GBP", "per": "QALY",
                                "subgroup_label": e.caption or None, "comparator": label,
                                "base_case_owner": e.base_case_owner,
                                "price_basis": e.price_basis or "unspecified",
                                "is_dominant": c.is_dominant or None,
                                "provenance": {**prov_base, "page_number": e.page,
                                               "table_or_figure_ref": e.caption or None,
                                               "value_status": ("redacted_commercial_in_confidence"
                                                                if c.redacted else "reported"),
                                               "asserted_by": ("eag_erg" if e.base_case_owner == "eag_erg"
                                                               else "company"),
                                               "extraction_confidence": 0.96},
                            })
                    for it in issues:
                        d = it.as_json()
                        d["provenance"] = {**prov_base, "page_number": it.page,
                                           "section_reference": it.fields.get("report_section"),
                                           "value_status": "reported", "asserted_by": "eag_erg",
                                           "extraction_confidence": 0.95}
                        rec["uncertainty_and_reasoning"]["key_issues"].append(d)

            elif path.suffix.lower() in (".xlsx", ".xlsm"):
                sheets = extract_sheets(str(path))
                n_pages = len(sheets)
                rec["extraction_meta"].setdefault("worksheet_pages", {})[fn] = [
                    {"page": s.sheet_index, "sheet": s.sheet_name, "rows": s.rows,
                     "cols": s.cols, "chars": len(s.text)} for s in sheets]

            rec["extraction_meta"]["documents_ingested"].append({
                "document_id": did, "document_type": dtype, "document_stage": stage,
                "file_name": fn, "page_count": n_pages or src["page_count"],
                "contains_confidential_redactions": redacted_here,
                "parser": "pymupdf.find_tables" if path.suffix.lower() == ".pdf" else "openpyxl.per_sheet",
            })

    for appraisal, rec in records.items():
        ic = rec["economic_evidence"]["results"]["icers"]
        ki = rec["uncertainty_and_reasoning"]["key_issues"]
        rec["uncertainty_and_reasoning"]["key_issue_count"] = len(ki)
        rec["extraction_meta"]["fields_populated_count"] = len(ic) + len(ki)
        rec["extraction_meta"]["fields_redacted_count"] = sum(
            1 for i in ic if i["provenance"]["value_status"] == "redacted_commercial_in_confidence")
        viol = [d["file_name"] for d in rec["extraction_meta"]["documents_ingested"]
                if d["document_stage"] in POST_DECISION]
        rec["extraction_meta"]["leakage_guard"] = {
            "feature_fields_sourced_only_from_pre_decision_documents": not viol,
            "violations": viol}
        rec["extraction_meta"]["extraction_timestamp"] = datetime.now(timezone.utc).isoformat()

    out = ROOT / "data" / args.asset / "schema_records_pdf.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=1, ensure_ascii=False))

    print(f"{'appraisal':<10}{'ICERs':>7}{'reported':>10}{'redacted':>10}{'issues':>8}{'files':>7}")
    print("-" * 52)
    for a, r in sorted(records.items()):
        ic = r["economic_evidence"]["results"]["icers"]
        rep = sum(1 for i in ic if i["value"] is not None)
        print(f"{a:<10}{len(ic):>7}{rep:>10}{r['extraction_meta']['fields_redacted_count']:>10}"
              f"{len(r['uncertainty_and_reasoning']['key_issues']):>8}"
              f"{len(r['extraction_meta']['documents_ingested']):>7}")
    if unmatched:
        print(f"\nnot in the ingested corpus (skipped): {unmatched}")
    print(f"\nwritten -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
