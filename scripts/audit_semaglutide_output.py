#!/usr/bin/env python3
"""Independent audit of the Semaglutide M2.5 + M3 outputs.

Deliberately imports NOTHING from hta_predictor. It re-reads the source
artifacts and re-checks every claim from scratch, so it cannot inherit a bug
from the code that produced the outputs.

Checks:
  1. every evidence quote is physically present on the page it cites
  2. every quote is ALSO absent-or-present check against neighbouring pages
     (catches page-attribution drift)
  3. every document_id resolves to a real row in documents.jsonl
  4. every appraisal_id/asset matches that document's path
  5. M2.5 verdicts stay inside the controlled vocabularies

Usage:  python scripts/audit_semaglutide_output.py
Exit code 0 = all checks pass.
"""
from __future__ import annotations
import json, re, sys, difflib, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

VOCAB = {
 "lifecycle_stage": {"published","in_development","awaiting_development","topic_prioritisation",
                     "guideline","health_technology_guidance","rules","unknown"},
 "document_type": {"final_guidance","draft_guidance","information_for_public","committee_papers",
                   "final_appraisal_determination","appraisal_consultation_document","final_scope",
                   "draft_scope","stakeholder_comments","equality_impact_assessment","resource_impact",
                   "implementation_support","project_information","company_submission","evidence_review",
                   "research","statistical_data","methodology_rules","administrative","other","unknown"},
 "document_role": {"primary_decision","primary_evidence","supporting_evidence","background",
                   "administrative","unknown"},
 "version_status": {"final","draft","consultation","historical","current","unknown"},
 "relevance": {"high","medium","low","exclude","unknown"},
}
STATUSES = {"agree","disagree","uncertain","insufficient_evidence","not_applicable","probable_rule_error"}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).replace("​", "").replace("﻿", "").strip()


def load_jsonl(p: Path):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main() -> int:
    ev_path = DATA / "semaglutide" / "extracted_evidence.jsonl"
    if not ev_path.exists():
        print(f"MISSING {ev_path}"); return 1

    evidence = load_jsonl(ev_path)
    docs = {d["document_id"]: d for d in load_jsonl(DATA / "documents.jsonl")}

    needed = {e["document_id"] for e in evidence}
    pages: dict[tuple[str, int], str] = {}
    with open(DATA / "pages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["document_id"] in needed:
                pages[(r["document_id"], r["page_number"])] = r["text"]

    exact = fuzzy = bad_page = missing = 0
    drift = []
    failures = []

    for e in evidence:
        did, pg, q = e["document_id"], e["page"], e["quote"]
        page_text = pages.get((did, pg))
        if page_text is None:
            missing += 1; failures.append((did[:8], pg, e["field"], "page not in pages.jsonl")); continue

        nq, np_ = norm(q), norm(page_text)
        if nq in np_:
            exact += 1
        else:
            sm = difflib.SequenceMatcher(None, nq.lower(), np_.lower())
            best = 0.0
            for i in range(0, max(1, len(np_) - len(nq) + 1), 25):
                w = np_[i:i + len(nq)]
                r = difflib.SequenceMatcher(None, nq.lower(), w.lower()).ratio()
                best = max(best, r)
            if best >= 0.85:
                fuzzy += 1
            else:
                bad_page += 1
                failures.append((did[:8], pg, e["field"], f"not on cited page (best {best:.2f})"))

        # check the quote isn't actually a better fit for a neighbouring page
        for neighbour in (pg - 1, pg + 1):
            nt = pages.get((did, neighbour))
            if nt and nq in norm(nt) and nq not in np_:
                drift.append((did[:8], pg, neighbour, e["field"]))

    print("=" * 62)
    print("1. QUOTE GROUNDING  (evidence quote present on cited page)")
    print("=" * 62)
    print(f"  exact match after whitespace normalisation : {exact}")
    print(f"  fuzzy match >= 0.85                        : {fuzzy}")
    print(f"  NOT on cited page                          : {bad_page}")
    print(f"  page missing from pages.jsonl              : {missing}")
    print(f"  total evidence items                       : {len(evidence)}")
    if drift:
        print(f"  !! page-attribution drift                  : {len(drift)}")
        for d in drift: print("     ", d)

    print()
    print("=" * 62)
    print("2. PROVENANCE  (ids resolve, appraisal id matches the file path)")
    print("=" * 62)
    orphan = [e for e in evidence if e["document_id"] not in docs]
    print(f"  evidence rows whose document_id is unknown : {len(orphan)}")
    mism = [e for e in evidence
            if e["document_id"] in docs and e.get("appraisal_id")
            and e["appraisal_id"].lower() not in docs[e["document_id"]]["relative_path"].lower()]
    print(f"  appraisal_id not found in source path      : {len(mism)}")
    for e in mism[:5]:
        print(f"     {e['appraisal_id']}  {docs[e['document_id']]['relative_path'][:70]}")
    srcs = collections.Counter(docs[e["document_id"]]["relative_path"].split("/")[2]
                               for e in evidence if e["document_id"] in docs)
    print("  evidence traced back to source folders:")
    for k, v in sorted(srcs.items()): print(f"     {v:3d}  {k}")

    print()
    print("=" * 62)
    print("3. M2.5 VERDICTS  (vocabulary + status legality)")
    print("=" * 62)
    vpath = DATA / "classification_verification.jsonl"
    vbad = 0
    if vpath.exists():
        vrows = load_jsonl(vpath)
        for r in vrows:
            if r["verification_status"] not in STATUSES:
                print(f"  illegal status {r['verification_status']!r}"); vbad += 1
            vocab = VOCAB.get(r["field"])
            if vocab and r.get("verified_value") and r["verified_value"] not in vocab:
                print(f"  out-of-vocabulary {r['field']}={r['verified_value']!r}"); vbad += 1
        by = collections.Counter(r["verification_status"] for r in vrows)
        print(f"  field verdicts                             : {len(vrows)}")
        for k, v in by.most_common(): print(f"     {v:4d}  {k}")
        print(f"  vocabulary / status violations             : {vbad}")
    else:
        print("  (no verification file)")

    print()
    hard_fail = bad_page + missing + len(orphan) + len(mism) + vbad + len(drift)
    print("VERDICT:", "ALL CHECKS PASS" if hard_fail == 0 else f"{hard_fail} PROBLEM(S)")
    print()
    print("NOTE: this proves every quote is real and correctly located.")
    print("It does NOT prove the `value` paraphrase is faithful, nor that the")
    print("M2.5 disagreements are correct - those are model judgements and")
    print("still need a human spot-check.")
    return 0 if hard_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
