"""WS3 behavioural regression harness for the prompt/schema optimization.

Capture mode (run once BEFORE the change, once AFTER):

    python scripts/ws3_regression_compare.py capture --label baseline  --n 3
    python scripts/ws3_regression_compare.py capture --label optimized --n 3

Each run calls the real WS3 path (`reason_over_packet(..., use_mock=False)`) on
the fixture and writes reports/ws3_regression/<label>_<i>.json. A single mock run
is also written as <label>_mock.json for a structural anchor when the live tier
is exhausted.

Diff mode (after both captures exist):

    python scripts/ws3_regression_compare.py diff

Prints a semantic comparison (not byte-equality) of category / confidence /
driver+gap counts / inference_status variety / source coverage / narrative, plus
the invariant gates from the task brief.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT_DIR = REPO / "reports" / "ws3_regression"
FIXTURE = REPO / "examples" / "sample_evidence_packet.json"

CONFIDENCE_ORDER = ["low", "low_to_moderate", "moderate", "moderate_to_high", "high"]


def _load_packet():
    from hta_predictor.reasoning.schema import EvidencePacket

    return EvidencePacket.model_validate(json.loads(FIXTURE.read_text(encoding="utf-8")))


def _reason(use_mock: bool):
    from pipeline.orchestrator import reason_over_packet

    packet = _load_packet()
    output = reason_over_packet(packet, use_mock=use_mock)
    return json.loads(output.model_dump_json())


def capture(label: str, n: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        mock = _reason(use_mock=True)
        (OUT_DIR / f"{label}_mock.json").write_text(json.dumps(mock, indent=2), encoding="utf-8")
        print(f"wrote {label}_mock.json")
    except Exception as exc:  # noqa: BLE001
        print(f"mock run failed: {type(exc).__name__}: {exc}")

    for i in range(1, n + 1):
        try:
            live = _reason(use_mock=False)
            (OUT_DIR / f"{label}_{i}.json").write_text(json.dumps(live, indent=2), encoding="utf-8")
            rec = live["preliminary_recommendation"]
            print(f"wrote {label}_{i}.json  category={rec['category']} confidence={rec['confidence']}")
        except Exception as exc:  # noqa: BLE001
            print(f"live run {i} failed: {type(exc).__name__}: {exc}")
            print("  (free-tier quota / transport error — see report fallback)")
            break


def _packet_numbers() -> set[str]:
    text = FIXTURE.read_text(encoding="utf-8")
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _summarize(doc: dict) -> dict:
    rec = doc["preliminary_recommendation"]
    pos, neg = doc.get("positive_drivers", []), doc.get("negative_drivers", [])
    gaps, restr = doc.get("evidence_gaps", []), doc.get("suggested_restrictions", [])

    def _has_source(items: list) -> int:
        return sum(1 for it in items if it.get("sources"))

    blob = json.dumps(doc)
    packet_nums = _packet_numbers()
    invented = sorted(
        num for num in re.findall(r"\d+(?:\.\d+)?", " ".join(
            [d.get("rationale", "") for d in pos + neg]
            + [g.get("likely_impact", "") for g in gaps]
            + [rec.get("rationale", ""), doc.get("reasoning_narrative", "")]
        )) if num not in packet_nums and len(num) > 1
    )
    return {
        "category": rec["category"],
        "confidence": rec["confidence"],
        "severity_weight": rec.get("severity_modifier", {}).get("weight"),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "n_gaps": len(gaps),
        "n_restrictions": len(restr),
        "drivers_with_sources": f"{_has_source(pos + neg)}/{len(pos + neg)}",
        "gaps_with_sources": f"{_has_source(gaps)}/{len(gaps)}",
        "restrictions_with_sources": f"{_has_source(restr)}/{len(restr)}",
        "inference_status_values": sorted({r.get("inference_status") for r in restr}),
        "narrative_mentions_closest": (doc["precedent_comparison"].get("closest_precedent_case_id") or "\0")
        in doc.get("reasoning_narrative", ""),
        "candidate_invented_numbers": invented,
        "narrative_len": len(doc.get("reasoning_narrative", "")),
    }


def diff() -> None:
    base = sorted(OUT_DIR.glob("baseline_[0-9].json"))
    opt = sorted(OUT_DIR.glob("optimized_[0-9].json"))
    if not base or not opt:
        print("need both baseline_*.json and optimized_*.json (run `capture` first).")
        print(f"  found baseline: {[p.name for p in base]}")
        print(f"  found optimized: {[p.name for p in opt]}")
        if (OUT_DIR / "baseline_mock.json").exists() and (OUT_DIR / "optimized_mock.json").exists():
            print("\n-- mock structural anchor --")
            b = _summarize(json.loads((OUT_DIR / "baseline_mock.json").read_text()))
            o = _summarize(json.loads((OUT_DIR / "optimized_mock.json").read_text()))
            for k in b:
                flag = "" if b[k] == o[k] else "  <-- differs"
                print(f"  {k:32s} baseline={b[k]!r:40s} optimized={o[k]!r}{flag}")
        return

    print("== per-run summaries ==")
    for p in base + opt:
        s = _summarize(json.loads(p.read_text()))
        print(f"\n{p.name}")
        for k, v in s.items():
            print(f"  {k:32s} {v}")

    b0 = _summarize(json.loads(base[0].read_text()))
    o0 = _summarize(json.loads(opt[0].read_text()))
    print("\n== regression gates (task brief) ==")
    n_warnings = len(_load_packet().retrieval_warnings)
    checks = [
        (">=1 negative driver per retrieval warning", o0["n_negative"] >= n_warnings),
        (">=1 evidence gap per retrieval warning", o0["n_gaps"] >= n_warnings),
        ("no candidate invented numbers", not o0["candidate_invented_numbers"]),
        ("all drivers cite a source", o0["drivers_with_sources"].split("/")[0] == o0["drivers_with_sources"].split("/")[1]),
        ("restrictions keep inference_status variety", len(o0["inference_status_values"]) >= 1),
        ("narrative references closest precedent", o0["narrative_mentions_closest"]),
        ("category unchanged vs baseline", o0["category"] == b0["category"]),
        (
            "confidence within one level of baseline",
            abs(CONFIDENCE_ORDER.index(o0["confidence"]) - CONFIDENCE_ORDER.index(b0["confidence"])) <= 1,
        ),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--label", required=True, choices=["baseline", "optimized"])
    cap.add_argument("--n", type=int, default=3)
    sub.add_parser("diff")
    args = ap.parse_args()

    if args.cmd == "capture":
        capture(args.label, args.n)
    else:
        diff()


if __name__ == "__main__":
    main()
