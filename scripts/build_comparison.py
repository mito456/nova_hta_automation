#!/usr/bin/env python3
"""Flatten the extraction records into one cross-appraisal comparison table.

Five 100KB+ JSON records cannot be read across. This produces the view the whole
extraction exists to support: one row per tier-1 parameter, one column per
appraisal, with the decision and headline ICER on top.

Outputs
  data/comparison.csv        machine-readable, one row per (parameter, appraisal)
  data/comparison_wide.csv   parameters as rows, appraisals as columns
"""
from __future__ import annotations

import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["TA664", "TA494", "TA875", "TA1026", "TA1152"]   # chronological by publication
CORE_ORDER = ["development_phase", "mechanism", "target_population", "bmi_threshold",
              "comorbidities", "comparator", "mean_weight_loss", "trial_follow_up",
              "safety_profile", "treatment_duration", "weight_regain_assumption",
              "annual_price", "icer", "specialist_service_requirement", "stopping_rule"]


def main() -> int:
    recs = {}
    for a in ORDER:
        p = ROOT / f"data/records/{a}_extraction.json"
        if p.exists():
            recs[a] = json.loads(p.read_text())
    if not recs:
        print("no extraction records found"); return 1

    long_rows = []
    for a, d in recs.items():
        app = d["appraisal"]
        gt = d.get("ground_truth", {})
        for param in CORE_ORDER:
            cv = d["core_parameters"][param]
            prov = cv["provenance"]
            long_rows.append({
                "appraisal_id": a,
                "technology": app.get("technology_name"),
                "company": app.get("company"),
                "decision": (gt.get("recommendation_class") or {}).get("value"),
                "parameter": param,
                "value": cv["value"],
                "value_numeric": cv["value_numeric"],
                "value_numeric_high": cv["value_numeric_high"],
                "unit": cv["unit"],
                "timeframe": cv["timeframe"],
                "status": cv["status"],
                "source_document_type": prov.get("source_document_type"),
                "source_stage": prov.get("source_document_stage"),
                "is_pre_decision": prov.get("is_pre_decision"),
                "page": prov.get("page_number"),
                "asserted_by": prov.get("asserted_by"),
                "confidence": prov.get("extraction_confidence"),
                "supporting_quote": (prov.get("supporting_quote") or "")[:400],
            })

    out_long = ROOT / "data/comparison.csv"
    with open(out_long, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0].keys()))
        w.writeheader(); w.writerows(long_rows)

    # wide view: parameters down, appraisals across
    out_wide = ROOT / "data/comparison_wide.csv"
    with open(out_wide, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter"] + [f"{a} ({recs[a]['appraisal']['technology_name']})" for a in recs])
        for label, getter in [
            ("DECISION", lambda d: (d.get("ground_truth", {}).get("recommendation_class") or {}).get("value")),
            ("restrictions", lambda d: "; ".join(d.get("ground_truth", {}).get("restriction_components", [])) or None),
        ]:
            w.writerow([label] + [getter(recs[a]) for a in recs])
        for param in CORE_ORDER:
            row = [param]
            for a in recs:
                cv = recs[a]["core_parameters"][param]
                row.append(cv["value"] if cv["status"] == "reported"
                           else f"[{cv['status']}]")
            w.writerow(row)

    # console summary
    print(f"{'parameter':<30}" + "".join(f"{a:>13}" for a in recs))
    print("-" * (30 + 13 * len(recs)))
    gtrow = [(recs[a].get("ground_truth", {}).get("recommendation_class") or {}).get("value", "?") for a in recs]
    print(f"{'DECISION':<30}" + "".join(f"{(v or '?')[:12]:>13}" for v in gtrow))
    print()
    for param in CORE_ORDER:
        cells = []
        for a in recs:
            cv = recs[a]["core_parameters"][param]
            if cv["status"] != "reported":
                cells.append("--")
            elif cv["value_numeric"] is not None:
                n, hi = cv["value_numeric"], cv["value_numeric_high"]
                cells.append(f"{n:g}" + (f"-{hi:g}" if hi else ""))
            else:
                cells.append("yes")
        print(f"{param:<30}" + "".join(f"{c:>13}" for c in cells))
    filled = sum(1 for r in long_rows if r["status"] == "reported")
    print(f"\nreported {filled}/{len(long_rows)} cells "
          f"({filled/len(long_rows):.0%})   -> {out_long.name}, {out_wide.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
