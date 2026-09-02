#!/usr/bin/env python3
"""
Workstream 4 — verify a WS3 ReasoningOutput against its EvidencePacket.

Usage:
    # Verify a saved packet + reasoning pair (offline, deterministic critic):
    python scripts/verify_reasoning.py --packet PACKET.json --reasoning REASONING.json --mock

    # Run the whole retrieve -> reason -> verify chain from an asset:
    python scripts/verify_reasoning.py --asset examples/asset_input.json --mock

    # Real Gemini critic (needs GEMINI_API_KEY):
    python scripts/verify_reasoning.py --packet PACKET.json --reasoning REASONING.json

Thin wrapper over pipeline.orchestrator — no business logic here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.orchestrator import reason_over_packet, retrieve_evidence, verify_reasoning


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, default=None, help="Saved EvidencePacket JSON")
    parser.add_argument("--reasoning", type=Path, default=None, help="Saved ReasoningOutput JSON")
    parser.add_argument("--asset", type=Path, default=None, help="AssetInput JSON — runs retrieve + reason + verify")
    parser.add_argument("--index", type=Path, default=None, help="LanceDB index path (with --asset)")
    parser.add_argument("--mock", action="store_true", help="Force the deterministic mock critic")
    parser.add_argument("--real-llm", action="store_true", help="Require the Gemini critic (no mock fallback)")
    parser.add_argument("--model", default=None, help="Gemini model id for the critic")
    parser.add_argument("--out", type=Path, default=None, help="Write the VerificationOutput JSON here")
    args = parser.parse_args()

    use_mock = True if args.mock else False if args.real_llm else None

    if args.asset is not None:
        packet = retrieve_evidence(_load(args.asset), index_path=args.index)
        reasoning = reason_over_packet(packet, use_mock=use_mock, model=args.model)
    elif args.packet is not None and args.reasoning is not None:
        packet = _load(args.packet)
        reasoning = _load(args.reasoning)
    else:
        parser.error("provide either --asset, or both --packet and --reasoning")
        return 2

    verification = verify_reasoning(packet, reasoning, use_mock=use_mock, model=args.model)

    result_json = verification.model_dump_json(indent=2)
    print(result_json)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result_json, encoding="utf-8")
        print(f"\nWritten to {args.out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
