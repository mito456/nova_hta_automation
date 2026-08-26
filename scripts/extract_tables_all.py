#!/usr/bin/env python3
"""Deterministic table pass over every source PDF in papers/.

For each PDF: segment the bundle into its constituent documents, recover the
real cell grid with MuPDF, and emit one IcerEstimate per ICER cell - carrying
the comparator, price basis, base-case owner, redaction status, and the
document type / stage / asserting party of the *section* the table sits in
rather than of the bundle as a whole.

No model calls. Output: data/tables/<appraisal>_tables.json
"""
from __future__ import annotations

import argparse, collections, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hta_predictor.pdf_tables import extract_from_pdf                  # noqa: E402
from hta_predictor.bundle_sections import segment, section_for_page    # noqa: E402
from hta_predictor.util import sha256_of_file                          # noqa: E402

# Single-document PDFs are not bundles; classify them from the corpus instead.
FALLBACK_TYPE = {
    "appraisal_consultation_document": ("appraisal_consultation_document", "acd_consultation", "committee"),
    "draft_guidance": ("final_draft_guidance", "fad_fdg", "committee"),
    "committee_papers": ("eag_erg_report", "eag_assessment", "eag_erg"),
    "final_guidance": ("published_guidance", "final_publication", "committee"),
}
PRE_DECISION = {"pre_referral", "scoping", "submission", "clarification",
                "eag_assessment", "technical_engagement"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="papers")
    ap.add_argument("--out", default="data/tables")
    args = ap.parse_args()

    docs = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/documents.jsonl")}
    by_sha: dict[str, dict] = {}
    for d in docs.values():
        cur = by_sha.get(d["sha256"])
        if cur is None or (cur["parse_status"] != "complete" and d["parse_status"] == "complete"):
            by_sha[d["sha256"]] = d
    clas = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/classified_documents.jsonl")}

    pages_by_doc: dict[str, dict[int, str]] = collections.defaultdict(dict)
    wanted: set[str] = set()
    pdfs: list[tuple[Path, dict]] = []
    for root, _, files in os.walk(ROOT / args.papers):
        for fn in sorted(files):
            if not fn.lower().endswith(".pdf"):
                continue
            p = Path(root) / fn
            src = by_sha.get(sha256_of_file(str(p)))
            if src:
                pdfs.append((p, src))
                wanted.add(src["document_id"])
    for l in open(ROOT / "data/pages.jsonl"):
        r = json.loads(l)
        if r["document_id"] in wanted:
            pages_by_doc[r["document_id"]][r["page_number"]] = r["text"]

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    per_appraisal: dict[str, dict] = {}

    for path, src in pdfs:
        did = src["document_id"]
        appraisal = clas[did].get("appraisal_id") or "UNKNOWN"
        rec = per_appraisal.setdefault(appraisal, {"icers": [], "key_issues": [], "documents": []})

        secs = segment(pages_by_doc.get(did, {}))
        fb = FALLBACK_TYPE.get(clas[did].get("document_type"),
                               ("other", "submission", "company"))
        t0 = time.time()
        n_ic = n_red = n_ki = 0

        for pno, econ, issues in extract_from_pdf(str(path)):
            sec = section_for_page(secs, pno)
            dtype, stage, who = (sec.document_type, sec.stage, sec.asserted_by) if sec else fb
            prov = {"source_document_id": did, "source_document_type": dtype,
                    "source_document_stage": stage,
                    "is_pre_decision": stage in PRE_DECISION}

            for e in econ:
                ci = e.icer_column - 1
                for label, cells in e.rows:
                    if ci >= len(cells):
                        continue
                    c = cells[ci]
                    if c.blank or (c.value is None and not c.redacted and not c.is_dominant):
                        continue
                    n_ic += 1
                    if c.redacted:
                        n_red += 1
                    rec["icers"].append({
                        "value": c.value, "currency": "GBP", "per": "QALY",
                        "subgroup_label": e.caption or None, "comparator": label,
                        "base_case_owner": e.base_case_owner,
                        "price_basis": e.price_basis or "unspecified",
                        "is_dominant": c.is_dominant or None,
                        "provenance": {**prov, "page_number": e.page,
                                       "table_or_figure_ref": e.caption or None,
                                       "value_status": ("redacted_commercial_in_confidence"
                                                        if c.redacted else "reported"),
                                       "asserted_by": e.base_case_owner or who,
                                       "extraction_confidence": 0.96},
                    })
            for it in issues:
                n_ki += 1
                d = it.as_json()
                d["provenance"] = {**prov, "page_number": it.page,
                                   "section_reference": it.fields.get("report_section"),
                                   "value_status": "reported", "asserted_by": who,
                                   "extraction_confidence": 0.95}
                rec["key_issues"].append(d)

        rec["documents"].append({
            "document_id": did, "file_name": path.name, "page_count": src["page_count"],
            "sections": [s.as_json() for s in secs] or None,
            "icers": n_ic, "redacted": n_red, "key_issues": n_ki,
            "seconds": round(time.time() - t0, 1),
        })
        print(f"  {path.name[:50]:<52} {n_ic:>4} icers ({n_red:>3} redacted)  "
              f"{n_ki:>3} issues  {len(secs) or 1:>2} sections  {time.time()-t0:>5.1f}s")

    print()
    print(f"{'appraisal':<10}{'ICERs':>7}{'reported':>10}{'redacted':>10}"
          f"{'pre-dec':>9}{'issues':>8}")
    print("-" * 54)
    for a, rec in sorted(per_appraisal.items()):
        ic = rec["icers"]
        rep = sum(1 for i in ic if i["value"] is not None)
        red = sum(1 for i in ic if i["provenance"]["value_status"].startswith("redacted"))
        pre = sum(1 for i in ic if i["provenance"]["is_pre_decision"])
        rec["generated_at"] = datetime.now(timezone.utc).isoformat()
        (out_dir / f"{a}_tables.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print(f"{a:<10}{len(ic):>7}{rep:>10}{red:>10}{pre:>9}{len(rec['key_issues']):>8}")
    print(f"\nwritten -> {args.out}/<appraisal>_tables.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
