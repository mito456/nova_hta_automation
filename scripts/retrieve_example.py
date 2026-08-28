#!/usr/bin/env python3
"""Run a local retrieval example against a previously built index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.orchestrator import retrieve_evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=Path("data/lancedb"))
    parser.add_argument("--asset", type=Path, required=True, help="JSON asset input")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    packet = retrieve_evidence(json.loads(args.asset.read_text(encoding="utf-8")), index_path=args.index)
    payload = packet.model_dump(mode="json")
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
