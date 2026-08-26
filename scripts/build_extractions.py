#!/usr/bin/env python3
"""Assemble one schema-valid extraction record per appraisal.

Inputs
  data/core/<id>_core.py        tier-1 contract: the 15 core parameters
  data/tables/<ID>_tables.json  ICER estimates and key issues (deterministic pass)
  data/classification_verified.jsonl   document type/stage, M2.5-corrected

Every core quote is re-verified against pages.jsonl before it is written, so a
value whose quote no longer matches is downgraded to not_reported rather than
silently carried forward. Derived counts are computed here, never extracted.

Output: data/records/<ID>_extraction.json
"""
from __future__ import annotations

import importlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data" / "core"))
from hta_predictor.evidence_utils import verify_quote_detailed, is_meaningful_quote  # noqa: E402

APPRAISALS = {
    "TA875":  ("ta875_core",  "Semaglutide",                   "Novo Nordisk",          "glp1_receptor_agonist"),
    "TA1152": ("ta1152_core", "Semaglutide (cardiovascular)",  "Novo Nordisk",          "glp1_receptor_agonist"),
    "TA664":  ("ta664_core",  "Liraglutide",                   "Novo Nordisk",          "glp1_receptor_agonist"),
    "TA494":  ("ta494_core",  "Naltrexone-bupropion",          "Orexigen Therapeutics", "combination_oral"),
    "TA1026": ("ta1026_core", "Tirzepatide",                   "Eli Lilly",             "dual_gip_glp1_agonist"),
}
CORE_ORDER = ["development_phase", "mechanism", "target_population", "bmi_threshold",
              "comorbidities", "comparator", "mean_weight_loss", "trial_follow_up",
              "safety_profile", "treatment_duration", "weight_regain_assumption",
              "annual_price", "icer", "specialist_service_requirement", "stopping_rule"]
PRE_DECISION = {"pre_referral", "scoping", "submission", "clarification",
                "eag_assessment", "technical_engagement"}
TYPE_MAP = {"final_guidance": "published_guidance", "draft_guidance": "final_draft_guidance",
            "committee_papers": "eag_erg_report", "final_scope": "final_scope",
            "appraisal_consultation_document": "appraisal_consultation_document",
            "final_appraisal_determination": "final_appraisal_determination"}
STAGE_MAP = {"published_guidance": "final_publication", "final_appraisal_determination": "fad_fdg",
             "final_draft_guidance": "fad_fdg", "eag_erg_report": "eag_assessment",
             "final_scope": "scoping", "appraisal_consultation_document": "acd_consultation"}
# a page inside a committee-papers bundle may sit in the company-submission section
SUBMISSION_BUNDLES = {"de6313da": (3, 178), "50818c69": (3, 190), "2be4f2ed": (3, 260),
                      "c29ddfd0": (3, 210), "cfecee1c": (3, 258)}


def main() -> int:
    docs = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/documents.jsonl")}
    pref = {d[:8]: d for d in docs}
    ver = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/classification_verified.jsonl")}

    cores = {a: importlib.import_module(m).CORE for a, (m, _, _, _) in APPRAISALS.items()}
    need = {pref[c[7]] for C in cores.values() for c in C}
    pages: dict[tuple[str, int], str] = {}
    for l in open(ROOT / "data/pages.jsonl"):
        r = json.loads(l)
        if r["document_id"] in need:
            pages[(r["document_id"], r["page_number"])] = r["text"]

    out_dir = ROOT / "data" / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for appraisal, (_, tech, company, tclass) in APPRAISALS.items():
        tables = json.loads((ROOT / f"data/tables/{appraisal}_tables.json").read_text())
        core: dict = {}
        dropped = 0
        seen_docs: dict[str, dict] = {}

        for (param, value, num, num_hi, unit, tf, status, dp, pg, quote, conf, who) in cores[appraisal]:
            did = pref[dp]
            text = pages.get((did, pg))
            verified = bool(text) and verify_quote_detailed(quote, text).verified and is_meaningful_quote(quote)
            if not verified and status == "reported":
                dropped += 1
                status, value, num, num_hi = "not_reported", None, None, None

            row = ver.get(did, {})
            raw_type = row.get("document_type_verified_value") or row.get("document_type", "other")
            dtype = TYPE_MAP.get(raw_type, "other")
            stage = STAGE_MAP.get(dtype, "submission")
            lo_hi = SUBMISSION_BUNDLES.get(dp)
            if dtype == "eag_erg_report" and lo_hi and lo_hi[0] <= pg <= lo_hi[1]:
                dtype, stage = "company_submission_document_b", "submission"

            core[param] = {
                "value": value, "value_numeric": num, "value_numeric_high": num_hi,
                "unit": unit, "timeframe": tf, "status": status,
                "provenance": {
                    "source_document_id": did, "source_document_type": dtype,
                    "source_document_stage": stage, "page_number": pg,
                    "supporting_quote": quote, "value_status": status,
                    "asserted_by": who, "extraction_confidence": conf,
                    "is_pre_decision": stage in PRE_DECISION,
                },
            }
            d = docs[did]
            seen_docs.setdefault(did, {
                "document_id": did, "document_type": dtype, "document_stage": stage,
                "file_name": d["filename"], "page_count": d["page_count"],
                "pages_read": 0, "parser": "pymupdf",
            })["pages_read"] += 1

        core = {k: core[k] for k in CORE_ORDER}          # fixed order, every record
        # The table extractor writes its own working fields and reuses
        # base_case_owner where the schema expects an Asserter. Normalise both:
        # an optional string key must be absent rather than null, and "scenario"
        # / "committee_preferred" describe whose BASE CASE it is, not who asserted it.
        OWNER_TO_ASSERTER = {"company": "company", "eag_erg": "eag_erg",
                             "committee_preferred": "committee",
                             "nice_technical_team": "nice_technical_team",
                             "scenario": "company"}
        icers = tables["icers"]
        for i in icers:
            i.pop("column_aligned", None)
            i.pop("plausible_icer", None)
            for k in ("subgroup_label", "comparator", "intervention_dose",
                      "scenario_description", "base_case_owner"):
                if i.get(k) is None:
                    i.pop(k, None)
            prov = i.get("provenance", {})
            for k in ("table_or_figure_ref", "section_reference", "source_document_id"):
                if prov.get(k) is None:
                    prov.pop(k, None)
            prov["asserted_by"] = OWNER_TO_ASSERTER.get(prov.get("asserted_by"), "company")
            prov.pop("is_pre_decision", None) or prov.__setitem__(
                "is_pre_decision", prov.get("source_document_stage") in PRE_DECISION)
        # Same normalisation for key issues: an unparsed issue number or section
        # reference is absent, not null.
        key_issues = tables["key_issues"]
        for k in key_issues:
            for f in ("issue_number", "issue_title", "domain", "report_section",
                      "icer_impact_magnitude"):
                if k.get(f) is None:
                    k.pop(f, None)
            kp = k.get("provenance", {})
            for f in ("section_reference", "table_or_figure_ref", "source_document_id"):
                if kp.get(f) is None:
                    kp.pop(f, None)

        reported = sum(1 for v in core.values() if v["status"] == "reported")
        redacted = sum(1 for v in core.values() if v["status"].startswith("redacted"))
        violations = [f"core_parameters.{k}" for k, v in core.items()
                      if not v["provenance"]["is_pre_decision"]]

        rec = {
            "appraisal": {"appraisal_id": appraisal, "technology_name": tech,
                          "company": company, "technology_class": tclass,
                          "guidance_programme": "technology_appraisal"},
            "core_parameters": core,
            "decision_population": {},
            "clinical_evidence": {},
            "economic_evidence": {"results": {"icers": icers}},
            "uncertainty_and_reasoning": {
                "key_issues": key_issues,
                "key_issue_count": len(key_issues),
            },
            "ground_truth": {},
            "extraction_meta": {
                "schema_version": "hta_extraction_schema/2.0.0",
                "extraction_model": "claude-opus-5 acting as the extraction model; "
                                    "tables via pymupdf.find_tables; every quote verified",
                "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
                "documents_ingested": list(seen_docs.values()),
                "core_parameters_reported": reported,
                "fields_populated_count": reported + redacted + len(icers),
                "fields_redacted_count": redacted + sum(
                    1 for i in icers
                    if i["provenance"]["value_status"] == "redacted_commercial_in_confidence"),
                "leakage_guard": {
                    "feature_fields_sourced_only_from_pre_decision_documents": not violations,
                    "violation_count": len(violations),
                    "violations": violations,
                },
            },
        }
        (out_dir / f"{appraisal}_extraction.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        summary.append((appraisal, tech, reported, redacted,
                        15 - reported - redacted, dropped, len(icers), len(violations)))

    print(f"{'appraisal':<9}{'technology':<26}{'reported':>9}{'redact':>8}{'not_rep':>9}"
          f"{'dropped':>9}{'ICERs':>7}{'leak':>6}")
    print("-" * 83)
    for a, t, rep, red, nr, dr, ic, vi in summary:
        print(f"{a:<9}{t[:25]:<26}{str(rep)+'/15':>9}{red:>8}{nr:>9}{dr:>9}{ic:>7}{vi:>6}")
    print(f"\nwritten -> data/records/<ID>_extraction.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
