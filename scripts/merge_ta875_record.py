#!/usr/bin/env python3
"""Merge PDF-derived tables and verified prose into one TA875 schema record.

Every prose value is wrapped in a Traced envelope carrying its quote, page and
asserting party. The leakage guard is then applied per branch: `ground_truth`
is *expected* to come from post-decision documents, while any feature branch
sourced from one is a violation the schema is explicitly designed to surface.
"""
from __future__ import annotations

import json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data" / "semaglutide"))
from ta875_prose import PROSE                                          # noqa: E402
from hta_predictor.evidence_utils import verify_quote_detailed         # noqa: E402

STAGE = {"ebe51ec9": ("published_guidance", "final_publication"),
         "49e4adbe": ("final_appraisal_determination", "fad_fdg"),
         "1a176817": ("final_scope", "scoping")}
POST_DECISION = {"fad_fdg", "final_publication"}
FEATURE_BRANCHES = ("decision_population", "clinical_evidence",
                    "economic_evidence", "uncertainty_and_reasoning")


def nest(root: dict, path: str, node: dict) -> None:
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    key = parts[-1]
    if key in cur:                       # repeated leaf -> promote to a list
        if not isinstance(cur[key], list):
            cur[key] = [cur[key]]
        cur[key].append(node)
    else:
        cur[key] = node


def main() -> int:
    src = ROOT / "data/semaglutide/schema_records_pdf.json"
    records = json.loads(src.read_text())
    rec = records.get("TA875")
    if rec is None:
        print("TA875 not in schema_records_pdf.json"); return 1

    docs = {json.loads(l)["document_id"]: json.loads(l)
            for l in open(ROOT / "data/documents.jsonl")}
    pref = {d[:8]: d for d in docs}
    need = {pref[p] for _, _, p, _, _, _, _ in PROSE}
    pages = {}
    for l in open(ROOT / "data/pages.jsonl"):
        r = json.loads(l)
        if r["document_id"] in need:
            pages[(r["document_id"], r["page_number"])] = r["text"]

    verified = failed = 0
    violations: list[str] = []
    for path, value, dp, pg, quote, conf, who in PROSE:
        did = pref[dp]
        v = verify_quote_detailed(quote, pages[(did, pg)])
        if not v.verified:
            failed += 1
            print(f"  ! unverified, skipped: {path}")
            continue
        verified += 1
        dtype, stage = STAGE[dp]
        nest(rec, path, {
            "value": value,
            "provenance": {
                "source_document_id": did, "source_document_type": dtype,
                "source_document_stage": stage, "page_number": pg,
                "supporting_quote": quote, "value_status": "reported",
                "asserted_by": who, "extraction_confidence": conf,
            },
        })
        if stage in POST_DECISION and path.split(".")[0] in FEATURE_BRANCHES:
            violations.append(f"{path} <- {dtype} p{pg}")

    meta = rec["extraction_meta"]
    meta["extraction_model"] = ("layout-aware tables (pymupdf.find_tables) + "
                                "model-extracted prose, quote-verified")
    meta["prose_values_verified"] = verified
    meta["prose_values_rejected"] = failed
    meta["extraction_timestamp"] = datetime.now(timezone.utc).isoformat()
    meta["leakage_guard"] = {
        "feature_fields_sourced_only_from_pre_decision_documents": not violations,
        "violation_count": len(violations),
        "violations": violations,
        "note": ("ground_truth is expected to come from post-decision documents. "
                 "Feature branches listed here were read from the published "
                 "guidance because it is the most readable source; for model "
                 "training they must be re-sourced from the company submission, "
                 "EAG report or ACD."),
    }

    out = ROOT / "data/semaglutide/TA875_schema_record.json"
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))

    icers = rec["economic_evidence"]["results"]["icers"]
    print(f"prose values verified : {verified}/{len(PROSE)}")
    print(f"ICER estimates        : {len(icers)} "
          f"({sum(1 for i in icers if i['value'] is not None)} reported, "
          f"{meta['fields_redacted_count']} redacted)")
    print(f"key issues            : {len(rec['uncertainty_and_reasoning']['key_issues'])}")
    print(f"leakage violations    : {len(violations)}")
    print(f"\nwritten -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
