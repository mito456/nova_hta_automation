#!/usr/bin/env python3
"""Run the integrated HTA pipeline from one command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.orchestrator import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, default=Path("examples/asset_input.json"))
    parser.add_argument("--packet", type=Path, default=None)
    parser.add_argument("--reasoning", type=Path, default=None, help="Saved ReasoningOutput JSON (verify mode)")
    parser.add_argument(
        "--mode",
        choices=["ingest_and_run", "retrieve_and_run", "reasoning_only", "full", "retrieve", "reasoning", "verify"],
        default="retrieve_and_run",
    )
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--force-ingest", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Force deterministic mock reasoning + verification")
    parser.add_argument("--real-llm", action="store_true", help="Require Gemini reasoning instead of auto mock fallback")
    parser.add_argument("--verify", action="store_true", help="Also run WS4 verification and write a VerificationOutput")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    use_mock = True if args.mock else False if args.real_llm else None
    result = run_pipeline(
        asset_path=args.asset,
        packet_path=args.packet,
        reasoning_path=args.reasoning,
        mode=args.mode,
        index_path=args.index,
        output_dir=args.output_dir,
        source_dir=args.source_dir,
        force_ingest=args.force_ingest,
        rebuild_index=args.rebuild_index,
        use_mock_reasoning=use_mock,
        verify=args.verify,
        model=args.model,
    )
    print(
        json.dumps(
            {
                "mode": result.mode,
                "index_path": str(result.index_path) if result.index_path else None,
                "evidence_packet": str(result.evidence_packet_path) if result.evidence_packet_path else None,
                "reasoning_output": str(result.reasoning_output_path) if result.reasoning_output_path else None,
                "verification_output": str(result.verification_output_path) if result.verification_output_path else None,
                "overall_status": (
                    result.verification_output.overall_status.value
                    if result.verification_output is not None
                    else None
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
