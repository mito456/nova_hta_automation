#!/usr/bin/env python3
"""Assemble one HTA extraction-schema record per appraisal.

Inputs, per appraisal:
  data/tables/<ID>_tables.json   layout-aware ICER estimates and key issues
  data/prose/<id>_prose.py       model-extracted narrative values

Every prose quote is re-verified against pages.jsonl before it is written, so a
value that no longer matches its source is dropped rather than carried forward.

The leakage guard is applied per branch: ground_truth is *expected* to come from
post-decision documents; a feature branch sourced from one is a violation.

Output: data/records/<ID>.json - one self-contained record per appraisal.
"""
from __future__ import annotations

import importlib, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data" / "prose"))
from hta_predictor.evidence_utils import verify_quote_detailed          # noqa: E402

APPRAISALS = {
    "TA875":  ("ta875_prose",  "Semaglutide",            "Novo Nordisk"),
    "TA1152": ("ta1152_prose", "Semaglutide (cardiovascular)", "Novo Nordisk"),
    "TA664":  ("ta664_prose",  "Liraglutide",            "Novo Nordisk"),
    "TA494":  ("ta494_prose",  "Naltrexone-bupropion",   "Orexigen Therapeutics"),
    "TA1026": ("ta1026_prose", "Tirzepatide",            "Eli Lilly"),
}
POST_DECISION = {"fad_fdg", "final_publication", "acd_consultation"}
FEATURE_BRANCHES = ("decision_population", "clinical_evidence",
                    "economic_evidence", "uncertainty_and_reasoning")
STAGE_OF_TYPE = {
    "published_guidance": "final_publication",
    "final_appraisal_determination": "fad_fdg",
    "final_draft_guidance": "fad_fdg",
    "appraisal_consultation_document": "acd_consultation",
    "final_scope": "scoping",
    "eag_erg_report": "eag_assessment",
    "company_submission_document_b": "submission",
}


def nest(root: dict, path: str, node: dict) -> None:
    """Write *node* at a dotted path, promoting repeats to a list."""
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    key = parts[-1]
    if key in cur:
        if not isinstance(cur[key], list):
            cur[key] = [cur[key]]
        cur[key].append(node)
    else:
        cur[key] = node


def main() -> int:
    docs = {json.loads(l)["document_id"]: json.loads(l)
            for l in open(ROOT / "data/documents.jsonl")}
    pref = {d[:8]: d for d in docs}
    ver = {json.loads(l)["document_id"]: json.loads(l)
           for l in open(ROOT / "data/classification_verified.jsonl")}

    prose_by_appraisal = {a: importlib.import_module(m).PROSE
                          for a, (m, _, _) in APPRAISALS.items()}
    need = {pref[p] for P in prose_by_appraisal.values() for _, _, p, _, _, _, _ in P}
    pages: dict[tuple[str, int], str] = {}
    for l in open(ROOT / "data/pages.jsonl"):
        r = json.loads(l)
        if r["document_id"] in need:
            pages[(r["document_id"], r["page_number"])] = r["text"]

    out_dir = ROOT / "data" / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for appraisal, (_, tech, company) in APPRAISALS.items():
        tables = json.loads((ROOT / f"data/tables/{appraisal}_tables.json").read_text())
        rec: dict = {
            "appraisal": {"appraisal_id": appraisal, "technology_name": tech,
                          "company": company,
                          "guidance_programme": "technology_appraisal"},
            "decision_population": {},
            "clinical_evidence": {},
            "economic_evidence": {"results": {"icers": tables["icers"]}},
            "uncertainty_and_reasoning": {"key_issues": tables["key_issues"]},
            "ground_truth": {},
            "extraction_meta": {},
        }

        verified = dropped = 0
        violations: list[str] = []
        for path, value, dp, pg, quote, conf, who in prose_by_appraisal[appraisal]:
            did = pref[dp]
            text = pages.get((did, pg))
            if text is None or not verify_quote_detailed(quote, text).verified:
                dropped += 1
                print(f"  ! {appraisal} dropped (quote no longer verifies): {path}")
                continue
            verified += 1
            row = ver.get(did, {})
            dtype = row.get("document_type_verified_value") or row.get("document_type", "other")
            dtype = {"final_guidance": "published_guidance",
                     "draft_guidance": "final_draft_guidance"}.get(dtype, dtype)
            stage = STAGE_OF_TYPE.get(dtype, "submission")
            nest(rec, path, {"value": value, "provenance": {
                "source_document_id": did, "source_document_type": dtype,
                "source_document_stage": stage, "page_number": pg,
                "supporting_quote": quote, "value_status": "reported",
                "asserted_by": who, "extraction_confidence": conf,
                "is_pre_decision": stage not in POST_DECISION}})
            if stage in POST_DECISION and path.split(".")[0] in FEATURE_BRANCHES:
                violations.append(f"{path} <- {dtype} p{pg}")

        icers = rec["economic_evidence"]["results"]["icers"]
        rec["extraction_meta"] = {
            "schema_version": "hta_extraction_schema/1",
            "extraction_model": "layout-aware tables (pymupdf.find_tables) + "
                                "model-extracted prose, every quote verified",
            "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
            "documents_ingested": tables["documents"],
            "prose_values_verified": verified,
            "prose_values_dropped": dropped,
            "icer_estimates": len(icers),
            "icer_reported": sum(1 for i in icers if i["value"] is not None),
            "fields_redacted_count": sum(
                1 for i in icers
                if i["provenance"]["value_status"] == "redacted_commercial_in_confidence"),
            "key_issue_count": len(rec["uncertainty_and_reasoning"]["key_issues"]),
            "leakage_guard": {
                "feature_fields_sourced_only_from_pre_decision_documents": not violations,
                "violation_count": len(violations),
                "violations": violations,
                "note": "ground_truth is expected to come from post-decision documents. "
                        "Feature-branch entries listed here were read from published "
                        "guidance or the FAD because those state the facts most plainly; "
                        "for model training they must be re-sourced from the company "
                        "submission, EAG report or final scope.",
            },
        }
        (out_dir / f"{appraisal}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        summary.append((appraisal, tech, verified, len(icers),
                        rec["extraction_meta"]["fields_redacted_count"],
                        len(rec["uncertainty_and_reasoning"]["key_issues"]), len(violations)))

    print(f"\n{'appraisal':<9}{'technology':<28}{'prose':>7}{'ICERs':>7}{'redact':>8}"
          f"{'issues':>8}{'leak':>6}")
    print("-" * 73)
    for a, t, v, ic, red, ki, viol in summary:
        print(f"{a:<9}{t[:27]:<28}{v:>7}{ic:>7}{red:>8}{ki:>8}{viol:>6}")
    print(f"\nwritten -> data/records/<appraisal>.json  ({len(summary)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
