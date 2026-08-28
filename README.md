# workstream3 — HTA Reasoning Agent

Workstream 3 of the HTA pipeline. Takes the `EvidencePacket` produced by
Workstream 2 (retrieval) and produces a `ReasoningOutput` for Workstream 4
(verification): a precedent comparison, positive/negative drivers,
evidence gaps, suggested restrictions, and a preliminary recommendation.

```
EvidencePacket (WS2)
      │
      ▼
build_precedent_comparison()   ← deterministic, no LLM
      │
      ▼
prompt construction (asset + evidence + warnings + precedent context)
      │
      ▼
Grok (xAI) structured tool-call  ← drivers / gaps / restrictions / recommendation
      │
      ▼
Pydantic validation
      │
      ▼
ReasoningOutput (→ WS4)
```

## Why hybrid (deterministic + LLM)

Picking the closest precedent and reading off its similarities,
differences and historical restrictions is just "sort by score and read
the top row" — data Workstream 2 already computed. Doing that in plain
Python (`precedent.py`) removes a class of hallucination risk and makes
`precedent_comparison` reproducible/testable without hitting the LLM.
The LLM is reserved for the part that actually needs judgement: *why*
those differences matter, what's missing, what NICE is likely to
require.

## Install

```bash
cd workstream3
pip install -r requirements.txt
export XAI_API_KEY=xai-...          # or GROK_API_KEY
```

## Use

```python
import json
from workstream3 import EvidencePacket, ReasoningAgent

packet = EvidencePacket.model_validate(json.load(open("evidence_packet.json")))

agent = ReasoningAgent()                 # model defaults to grok-4-fast
# agent = ReasoningAgent(model="grok-4") # override model
output = agent.run(packet)

print(output.model_dump_json(indent=2))
```

Offline / no API key (deterministic rule-based mock, useful for CI or
demoing the pipeline shape without burning API calls):

```python
agent = ReasoningAgent(use_mock=True)
output = agent.run(packet)
```

## CLI example

```bash
python examples/run_example.py --mock                     # offline
python examples/run_example.py                             # real Grok call
python examples/run_example.py --model grok-4 --out out.json
```

## Tests

```bash
python -m pytest tests/ -v
# or, no pytest needed:
python tests/test_pipeline.py
```

## Workstream 2 retrieval

Build the optional local LanceDB index from the existing canonical extraction
records (the ingestion pipeline is not modified):

```bash
python -m pip install -e ".[retrieval]"
python scripts/build_lancedb_index.py
python scripts/retrieve_example.py --asset path/to/asset.json --output packet.json
```

The public result is one immutable, JSON-serializable `EvidencePacket`. The
mock store and deterministic hashing embeddings keep unit tests and local
development runnable without LanceDB or network access. Predictive evidence
retrieval excludes post-decision passages and retains provenance, uncertainty,
redaction, and conflict statuses for downstream review.

## Notes / limitations

## Files


| File | Responsibility |
|---|---|
| `schema.py` | Pydantic models for `EvidencePacket` (input, read-only) and `ReasoningOutput` (output) |
| `precedent.py` | Deterministic `precedent_comparison` (no LLM) |
| `prompts.py` | System prompt (prompt rules from the WS3 spec) + user prompt builder |
| `llm_agent.py` | `GrokReasoningClient` — xAI call via OpenAI-compatible SDK, forced tool-use for structured output |
| `mock.py` | Rule-based stand-in for the LLM half, for offline testing |
| `agent.py` | `ReasoningAgent` — orchestrates precedent + LLM/mock into a `ReasoningOutput` |

## Boundary rules enforced

Per the Workstream 3 spec, this code:

- Never invents values not present in the `EvidencePacket` (prompt instructs "not available"/`missing` explicitly; mock path only derives from packet contents).
- Never validates its own citations — that's Workstream 4.
- Never claims to be an official NICE decision (`PreliminaryRecommendation.disclaimer` is always attached).
- Treats the `EvidencePacket` as read-only — nothing in this package mutates `retrieved_evidence` or `precedents`.
- Marks restrictions as *suggestions* via `inference_status` (`directly_precedented` / `pattern_inferred` / `speculative`), never as confirmed requirements.

## Notes on the Grok integration

xAI's API is OpenAI-compatible (`base_url=https://api.x.ai/v1`), so
`llm_agent.py` uses the `openai` SDK pointed at xAI rather than a bespoke
HTTP client. Structured output is enforced via a **forced tool call**
(`tool_choice` pinned to `submit_reasoning_output`) whose JSON Schema is
generated directly from the `LLMReasoningPayload` Pydantic model — so a
malformed response fails Pydantic validation loudly instead of being
silently accepted.

Model is configurable: `GROK_MODEL` env var or `ReasoningAgent(model=...)`,
defaulting to `grok-4-fast`.
