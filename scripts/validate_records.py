#!/usr/bin/env python3
"""Validate extraction records against schema/hta_extraction_schema.json.

Two checks, because JSON Schema alone does not catch the failure that actually
happened here:

  1. STRUCTURAL - does the record conform to the schema?
  2. PATH DISCIPLINE - is every dotted path a field the schema defines?

Check 2 exists because free-form extraction produced 97 distinct field paths
across 5 records with only 6 shared by all of them. A path the schema does not
define is an invented field, and invented fields cannot be compared across
appraisals.

Usage: python scripts/validate_records.py [--records data/records]
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "schema" / "hta_extraction_schema.json"


def schema_paths(schema: dict) -> set[str]:
    """Every dotted path the schema legally defines."""
    defs = schema.get("$defs", {})
    out: set[str] = set()

    def walk(node, prefix, seen):
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            name = node["$ref"].split("/")[-1]
            if name in seen:                       # guard against recursion
                return
            walk(defs.get(name, {}), prefix, seen | {name})
            return
        for combo in ("allOf", "anyOf", "oneOf"):
            for sub in node.get(combo, []):
                walk(sub, prefix, seen)
        if "properties" in node:
            for key, sub in node["properties"].items():
                p = f"{prefix}.{key}" if prefix else key
                out.add(p)
                walk(sub, p, seen)
        if "items" in node:
            walk(node["items"], prefix, seen)     # arrays keep the parent path

    walk(schema, "", frozenset())
    return out


def record_paths(obj, prefix="") -> list[str]:
    """Every dotted path that carries a value in the record."""
    out = []
    if isinstance(obj, dict):
        if "provenance" in obj:
            return [prefix]
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (dict, list)):
                out += record_paths(v, p)
            else:
                out.append(p)
    elif isinstance(obj, list):
        for v in obj:
            out += record_paths(v, prefix)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="data/records")
    args = ap.parse_args()

    if not SCHEMA.exists():
        print(f"schema not found: {SCHEMA}")
        return 2
    schema = json.loads(SCHEMA.read_text())
    legal = schema_paths(schema)
    # array instances are written as name[label]; compare on the bare name
    strip = lambda p: re.sub(r"\[[^\]]*\]", "", p)

    try:
        from jsonschema import Draft202012Validator
        validator = Draft202012Validator(schema)
    except ImportError:
        validator = None
        print("jsonschema not installed - structural check skipped\n")

    files = sorted(Path(ROOT / args.records).glob("*.json"))
    if not files:
        print(f"no records in {args.records}")
        return 1

    total_bad = 0
    print(f"schema defines {len(legal)} legal paths\n")
    print(f"{'record':<12}{'paths':>7}{'legal':>7}{'invented':>10}{'structural errors':>19}")
    print("-" * 56)
    invented_all: dict[str, list[str]] = {}

    for f in files:
        rec = json.loads(f.read_text())
        paths = sorted(set(record_paths(rec)))
        bad = sorted(p for p in paths if strip(p) not in legal)
        errs = list(validator.iter_errors(rec)) if validator else []
        total_bad += len(bad) + len(errs)
        invented_all[f.stem] = bad
        print(f"{f.stem:<12}{len(paths):>7}{len(paths)-len(bad):>7}{len(bad):>10}{len(errs):>19}")
        for e in errs[:3]:
            loc = ".".join(str(x) for x in e.absolute_path) or "(root)"
            print(f"      ! {loc}: {e.message[:88]}")

    every = sorted({p for v in invented_all.values() for p in v})
    if every:
        print(f"\ninvented paths ({len(every)} distinct):")
        for p in every[:30]:
            where = [k for k, v in invented_all.items() if p in v]
            print(f"   {p:<62} {','.join(where)}")
        if len(every) > 30:
            print(f"   ... and {len(every)-30} more")

    print(f"\n{'PASS' if total_bad == 0 else f'{total_bad} PROBLEM(S)'}")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
