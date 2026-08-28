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
    parser.add_argument("--mode", choices=["ingest_and_run", "retrieve_and_run", "reasoning_only", "full", "retrieve", "reasoning"], default="retrieve_and_run")
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--force-ingest", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Force deterministic mock reasoning")
    parser.add_argument("--real-llm", action="store_true", help="Require Grok/xAI reasoning instead of auto mock fallback")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    use_mock = True if args.mock else False if args.real_llm else None
    result = run_pipeline(
        asset_path=args.asset,
        packet_path=args.packet,
        mode=args.mode,
        index_path=args.index,
        output_dir=args.output_dir,
        source_dir=args.source_dir,
        force_ingest=args.force_ingest,
        rebuild_index=args.rebuild_index,
        use_mock_reasoning=use_mock,
        model=args.model,
    )
    print(
        json.dumps(
            {
                "mode": result.mode,
                "index_path": str(result.index_path) if result.index_path else None,
                "evidence_packet": str(result.evidence_packet_path) if result.evidence_packet_path else None,
                "reasoning_output": str(result.reasoning_output_path) if result.reasoning_output_path else None,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
