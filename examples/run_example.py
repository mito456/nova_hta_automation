"""
Example / smoke-test runner for Workstream 3.

Usage:
    # Offline, no API key needed — deterministic mock reasoning:
    python run_example.py --mock

    # Real Grok call (requires XAI_API_KEY or GROK_API_KEY in env):
    python run_example.py
    python run_example.py --model grok-4-fast
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hta_predictor.reasoning import EvidencePacket, ReasoningAgent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--packet",
        default=str(Path(__file__).parent / "sample_evidence_packet.json"),
        help="Path to an EvidencePacket JSON file.",
    )
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock reasoning (no API call).")
    parser.add_argument("--model", default=None, help="Grok model name (default: env GROK_MODEL or grok-4-fast).")
    parser.add_argument("--out", default=None, help="Optional path to write the ReasoningOutput JSON.")
    args = parser.parse_args()

    with open(args.packet) as f:
        raw = json.load(f)
    packet = EvidencePacket.model_validate(raw)

    agent = ReasoningAgent(model=args.model, use_mock=args.mock)
    output = agent.run(packet)

    result_json = output.model_dump_json(indent=2)
    print(result_json)

    if args.out:
        Path(args.out).write_text(result_json)
        print(f"\nWritten to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
