"""Measure the WS3 -> Gemini request size (system / user / schema-in-prompt / total).

Pure measurement, no network call. Reconstructs exactly what
``GeminiReasoningClient.generate`` sends today. Run before and after the
prompt/schema optimization to produce the token table for
reports/WS3_PROMPT_OPTIMIZATION_IMPLEMENTATION.md.

    python scripts/measure_ws3_prompt.py [path/to/evidence_packet.json]

Token figures use the standard chars/4 heuristic (+/- ~20%); characters are exact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hta_predictor.reasoning.prompts import SYSTEM_PROMPT, build_user_prompt
from hta_predictor.reasoning.precedent import build_precedent_comparison
from hta_predictor.reasoning.schema import EvidencePacket

# What the live path used to embed in the prompt (now delivered via native
# response_schema instead) -- measured only to report the saving.
try:
    from hta_predictor.reasoning.llm_agent import _payload_json_schema_text

    _SCHEMA_TEXT = _payload_json_schema_text()
except Exception:  # pragma: no cover
    _SCHEMA_TEXT = ""

# Whether the schema is still spelled out in the system message the client sends.
try:
    import inspect

    from hta_predictor.reasoning import llm_agent as _la

    _SCHEMA_IN_PROMPT = "_payload_json_schema_text()" in inspect.getsource(_la.GeminiReasoningClient.generate)
except Exception:  # pragma: no cover
    _SCHEMA_IN_PROMPT = False


def approx_tokens(text: str) -> int:
    return round(len(text) / 4)


def _row(label: str, text: str) -> str:
    return f"  {label:36s} {len(text):8d} | {approx_tokens(text):7d}"


def main() -> None:
    fixture = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "examples" / "sample_evidence_packet.json"
    packet = EvidencePacket.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    precedent_comparison = build_precedent_comparison(packet)
    user_prompt = build_user_prompt(packet, precedent_comparison)

    if _SCHEMA_IN_PROMPT:
        wrapper = (
            "Return exactly one JSON object that conforms to this JSON Schema "
            "(no markdown, no code fences, no prose before or after):\n"
        )
        system_message = f"{SYSTEM_PROMPT}\n\n{wrapper}{_SCHEMA_TEXT}"
        schema_in_prompt = wrapper + _SCHEMA_TEXT
    else:
        system_message = SYSTEM_PROMPT
        schema_in_prompt = ""

    total = system_message + user_prompt

    print(f"fixture: {fixture.relative_to(REPO)}  (request_id={packet.request_id})")
    print()
    print(f"  {'component':36s} {'chars':>8s} | {'~tokens':>7s}")
    print(f"  {'-' * 36} {'-' * 8}-+-{'-' * 7}")
    print(_row("SYSTEM_PROMPT (natural language)", SYSTEM_PROMPT))
    print(_row("schema-in-prompt", schema_in_prompt))
    print(_row("system message (total sent)", system_message))
    print(_row("USER prompt", user_prompt))
    print(f"  {'-' * 36} {'-' * 8}-+-{'-' * 7}")
    print(_row("REQUEST TOTAL (per attempt)", total))
    print()
    print(f"  native response_schema (NOT in prompt): {len(_SCHEMA_TEXT)} chars / "
          f"~{approx_tokens(_SCHEMA_TEXT)} tok delivered out-of-band")


if __name__ == "__main__":
    main()
