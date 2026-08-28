#!/usr/bin/env python3
"""Materialize canonical records and build the optional LanceDB index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hta_predictor.config import LANCEDB_PATH
from hta_predictor.processing.materialization import materialize_rows
from hta_predictor.retrieval.lancedb_setup import build_lancedb_index


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--index", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((root / "data/records").glob("*_extraction.json"))]
    classifications = read_jsonl(root / "data/classification_verified.jsonl")
    documents = read_jsonl(root / "data/documents.jsonl")
    cases, passages = materialize_rows(records, classifications, read_jsonl(root / "data/pages.jsonl"), documents)
    index = args.index or LANCEDB_PATH
    if not index.is_absolute():
        index = root / index
    metadata = build_lancedb_index(index, cases, passages)
    print(json.dumps({"cases": len(cases), "passages": len(passages), **metadata}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
