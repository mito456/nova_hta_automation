# WS3 Prompt / Schema Optimization — Implementation Report

Status: **complete**. Native Gemini `response_schema` retained by decision. Token
reduction ~50.5% with valid, provenance-preserving output. One accepted
behavioral change (recommendation category on the reference fixture), attributed
to constrained decoding and explicitly permitted by the reviewer architecture.

---

## 1. What changed and why

### Gemini SDK — `hta_predictor/llm_client.py`
- `GeminiClient` migrated from the **deprecated/EOL `google.generativeai`** to
  **`google-genai` 2.18.1**. The old SDK's gRPC path was hanging on
  `:generateContent` in this environment for ~42 s per attempt (× 3 retries)
  while every other endpoint and a raw HTTP/1.1 `:generateContent` succeeded in
  < 4 s. The new SDK returns fast, structured errors instead of hanging.
- Public surface unchanged: same `provider` / `model_id`, same
  `generate_json(messages, timeout)` semantics (one call, JSON mode,
  `json.loads` of the response text, `ValueError("Empty response from Gemini")`
  on empty), same config keys (`GEMINI_API_KEY` / `GEMINI_MODEL` /
  `GEMINI_TEMPERATURE`). Timeout is converted seconds→ms for
  `HttpOptions(timeout=…)`. AFC disabled (no tools are ever passed).
- New optional field `response_schema` (default `None`): when set it is passed
  to Gemini native structured output. `create_client(...)` and the M3 evidence
  extractor pass nothing and are unaffected.

### Native structured output — `hta_predictor/reasoning/{gemini_schema.py,llm_agent.py}`
- **New** `gemini_schema.py`: `to_gemini_schema(model)` converts a pydantic
  model's JSON Schema into a `google-genai`-compatible schema dict — inlines
  `$defs`/`$ref`, collapses `anyOf:[T,null]` → `nullable:true`, drops
  `title`/`default`/`additionalProperties`, **preserves every `enum` and every
  `required` list**. Pure, no project imports.
- `llm_agent.py`: `GEMINI_RESPONSE_SCHEMA = to_gemini_schema(LLMReasoningPayload)`
  is built once and passed to `GeminiClient`. The **~2,361-token JSON-schema
  text is removed from the prompt** (`GeminiReasoningClient.generate` now sends
  the bare `SYSTEM_PROMPT` as the system message). Retry loop, attempt count,
  backoff, and `LLMReasoningPayload.model_validate` are unchanged.
- `_payload_json_schema_text()` kept for tooling/inspection and for the legacy
  Groq `_tool_schema()`; no longer used on the Gemini path.

### Prompt — `hta_predictor/reasoning/prompts.py`
- **Removed** `FIELD_VALUE_CONSTRAINTS` (~288 tok): the enum value lists it
  restated are now enforced by `response_schema`'s constrained decoding + the
  unchanged `LLMReasoningPayload` validation.
- **Added** `CATEGORY_AND_INFERENCE_GUIDANCE` (~226 tok): compact *semantic*
  guidance only — the 6 `preliminary_recommendation.category` values with a
  one-line `recommended_with_restrictions` vs `managed_access` distinction, and
  the 3 `inference_status` values with "classify honestly by actual basis".
  `response_schema` remains the authoritative structural/enum validator.
- **`PMG36_ALIGNMENT_RULES`**: restored to the **original verbatim wording**
  (an earlier ~20 % prose trim was reverted after an isolation test showed it
  was not the cause of the category shift — see §6).
- `PROMPT_RULES`: dropped only the redundant "return only the required JSON
  object — no prose/markdown/fences" bullet (JSON is already forced by
  `response_mime_type` + `response_schema`). All grounding / citation /
  fact-vs-inference / "don't invent" / "restrictions are suggestions" rules
  kept verbatim.
- `SYSTEM_PROMPT` closing line: "…matching the JSON Schema supplied below" →
  "…Do not include any explanation, markdown or code fences outside the JSON
  object" (there is no schema "below" any more). Role / "You are NOT
  Workstream 4" / source-role weighting paragraph unchanged.
- `build_user_prompt`: serialization-only reductions, no evidence removed —
  - dropped the echoed `request_id` (code sets `ReasoningOutput.request_id`
    from the packet; the model's copy was discarded);
  - retrieved-evidence passages trimmed to
    `{chunk_id, case_id, text, source_role, driver_tags}` — dropped
    `document_type` / `section` / `page_start` / `page_end`, which never appear
    in the output and are not fields of `SourceRef` (which carries only
    `chunk_id` / `case_id` / `note`). Evidence **text** is kept in full;
    `chunk_id` / `case_id` (the actual provenance handles) are kept;
  - retrieval warnings emitted as `{code, severity, message}` — dropped the
    `category` key, which `RetrievalWarning.normalize_warning_code` fills to a
    string identical to `code`;
  - the full deterministic `precedent_comparison.model_dump()` block is passed
    unchanged (an earlier attempt to reduce it to an id-level anchor was
    reverted — "Option A" — after it degraded restriction inference).

### Reviewer/deterministic separation — `hta_predictor/reasoning/{schema.py,agent.py}`
Documentation / handling only, **no logic change**, **no effect on
`GEMINI_RESPONSE_SCHEMA` or the prompt** (`PrecedentComparison` and
`ReasoningOutput` are not part of `LLMReasoningPayload`):
- `PrecedentComparison` docstring: states it is the **deterministic,
  authoritative** layer, never written or altered by the LLM, and that
  `preliminary_recommendation` does not override it — the two are separate
  fields so a divergence is visible, not silently reconciled.
- `ReasoningOutput` docstring: spells out the two layers — deterministic
  `precedent_comparison` (code-owned) vs the LLM's **independent preliminary
  review** (`*_drivers` / `evidence_gaps` / `suggested_restrictions` /
  `preliminary_recommendation` / `reasoning_narrative`). States the LLM's
  `category` **is allowed to diverge** from the closest precedent's historical
  recommendation class and should explain any divergence in its `rationale`;
  it is not an official decision (see `disclaimer`); consumers should present
  both layers rather than collapse the LLM category into "the answer".
- `agent.py::ReasoningAgent.run` comments: label the deterministic vs
  review layers at the point of assembly and note the divergence is preserved,
  not reconciled.

### Not changed
Deterministic engine (`precedent.py`), `EvidencePacket` semantics,
`LLMReasoningPayload` (fields, enums, nesting), validation/retry logic, the
Gemini model, Groq / OpenRouter, retrieval, the decision algorithm.

---

## 2. Files changed

| File | Type | Purpose |
|---|---|---|
| `hta_predictor/llm_client.py` | modified | `google-genai` migration; optional `response_schema` param |
| `hta_predictor/reasoning/gemini_schema.py` | **new** | pydantic-JSON-Schema → Gemini-schema converter |
| `hta_predictor/reasoning/llm_agent.py` | modified | build + pass `GEMINI_RESPONSE_SCHEMA`; drop schema text from prompt |
| `hta_predictor/reasoning/prompts.py` | modified | remove `FIELD_VALUE_CONSTRAINTS`; add compact enum guidance; verbatim PMG36; user-serialization reductions |
| `hta_predictor/reasoning/schema.py` | modified | docstrings: deterministic vs LLM-review layer separation |
| `hta_predictor/reasoning/agent.py` | modified | comments: two-layer separation at assembly |
| `tests/reasoning/test_gemini_schema.py` | **new** | converter parity: SDK acceptance, enums, `required`, nesting, contract unchanged |
| `tests/test_gemini_client_smoke.py` | **new** | opt-in live one-request smoke test for the migrated client |
| `scripts/measure_ws3_prompt.py` | **new** | reproducible token measurement of the real request |
| `scripts/ws3_regression_compare.py` | **new** | capture + semantic diff harness (baseline vs optimized) |
| `scripts/ws3_gemini_probe.py`, `scripts/ws3_gemini_raw_probe.py` | **new** | connectivity/SDK isolation probes (used during the SDK-hang diagnosis) |
| `reports/ws3_regression/*.json` | **new** | captured baseline / optimized runs |

---

## 3. Token impact (fixture `examples/sample_evidence_packet.json`, REQ-001)

| | system | user | schema-in-prompt | total | vs baseline |
|---|--:|--:|--:|--:|--:|
| Original (schema text in prompt + JSON mode) | 3,608 | 1,612 | 2,392 | **5,220** | — |
| **Final (native `response_schema`)** | 1,119 | 1,466 | **0** | **2,586** | **−50.5 %** |

`chars/4` estimate; schema-in-prompt verified 0. The ~2,361-token schema is now
delivered out-of-band via the API, not paid for as prompt tokens (and not on
retries).

---

## 4. Verification

- **Offline test suite** (`tests/` excl. `tests/integration`, which needs
  LanceDB): **all pass, exit 0**. Targeted (`tests/reasoning/` +
  `tests/processing/test_evidence_extraction.py` + smoke): **56 passed, 1
  skipped** (the opt-in live smoke). New `test_gemini_schema.py`: 7/7 — SDK
  accepts the converted schema; no `$defs`/`$ref`/`title`/`default`/`anyOf`;
  every enum and every `required` list preserved; `SourceRef` nesting reachable
  everywhere; `LLMReasoningPayload` validation unchanged (bad enum / extra key
  still rejected).
- **One live WS3 request**, `gemini-flash-lite-latest`:
  - **valid `LLMReasoningPayload`**: OK. Also valid `ReasoningOutput`; JSON
    round-trips losslessly (`model_validate_json(model_dump_json()) == obj`).
  - **provenance preserved**: 12/12 drivers/gaps/restrictions carry ≥ 1
    `sources` entry; `SourceRef` keys exactly `{chunk_id, case_id, note}`;
    citations point at real packet items (asset-profile fields, precedent
    case_ids TA875 / TA1026, retrieval-warning codes). Evidence text passed in
    full.
  - retrieval warnings: 4/4 substantively surfaced as a driver and/or gap.
  - `inference_status`: `directly_precedented` + `pattern_inferred` (differentiated).
  - deterministic layer intact: `precedent_comparison` = closest `TA875`,
    `similarity_score` 0.81, 3 historical restrictions — code-set, untouched by
    the LLM. `preliminary_recommendation` carries its `disclaimer`.
  - `preliminary_recommendation.category` = `managed_access` (see §5–6).

---

## 5. Deterministic vs LLM recommendation — how the system now distinguishes them

There is **no deterministic recommendation category** in WS3. The deterministic
engine (`precedent.py`) produces `PrecedentComparison` — which precedent is
closest, how close, its historical restrictions — and that is the authoritative
context. The LLM produces the only `preliminary_recommendation`, as an
independent, explicitly preliminary review.

`ReasoningOutput` keeps the two as separate fields; `agent.py` assembles them
side by side and never feeds the LLM's category back into the deterministic
object (`LLMReasoningPayload` has no `precedent_comparison` field). The docstring
changes in this step make that contract explicit and instruct consumers to
present both layers. The LLM is permitted to disagree with the closest
precedent's historical outcome and to explain why in its `rationale` — it is not
forced to reproduce any category.

---

## 6. The one accepted behavioral change, and how it was isolated

On the reference fixture the recommendation category shifts:

| Configuration | category (n=3) | output valid? |
|---|---|---|
| Original: 2,361-tok schema text in prompt + JSON mode | `recommended_with_restrictions` 3/3 | yes |
| **Final: native `response_schema`** | `managed_access` 3/3 | yes |
| Isolation: no schema at all (neither in prompt nor native) | `recommended_with_restrictions` 2/3, `managed_access` 1/3 | **no — 72 Pydantic errors** |

Five isolation experiments established the cause is **native constrained
decoding itself**, not any prompt reduction:

1. reverting the added reviewer sentence + preamble wording → no change
2. restoring the full precedent block ("Option A") → no change (fixed a
   separate, real warning-coverage regression)
3. re-adding compact enum guidance naming `recommended_with_restrictions` and
   the distinction → no change
4. restoring `PMG36_ALIGNMENT_RULES` verbatim → no change
5. **disabling native `response_schema`** → category returns to
   `recommended_with_restrictions` (2/3), but output is unusable (72 validation
   errors) because `gemini-flash-lite-latest` will not produce a conformant
   payload without either the schema constraint or the giant in-prompt schema
   text.

`managed_access` is a defensible outcome for this profile: the **unchanged**
PMG36 managed-access rule prescribes it when cost-effectiveness is plausible
(£28k ICER) but the evidence is too uncertain to be confident (missing
comparator, limited durability, no CV data, unvalidated ICER), and the optimized
rationales apply that rule coherently. Per the reviewer architecture this
divergence from the closest precedent's historical class is expected and
preserved, not a bug.

**Decision (given):** keep native `response_schema`. It is structurally
essential for valid output with this model and it delivers the ~50.5 % token
reduction; the category shift is an accepted, rule-consistent consequence.

---

## 7. Remaining notes / risks

- **Model coupling**: `gemini-flash-lite-latest` needs the schema (native or
  in-prompt) to emit a conformant payload — do not disable both.
- **`google-genai` timeout** is in **milliseconds**; `GeminiClient` converts.
- **`google.generativeai`** (old SDK) is still installed as a transitive dep but
  is no longer used by WS3.
- **Housekeeping**: mid-investigation a `git checkout HEAD -- prompts.py
  llm_agent.py` discarded the pre-existing *uncommitted* versions of those two
  files (HEAD held an older Groq/xAI tool-call implementation). Both were
  reconstructed verbatim from copies captured earlier in the session (the
  reconstruction reproduced the original 5,220-token request exactly) and the
  final optimized versions restored. Current on-disk state is verified; `git
  diff` against HEAD is large for these two files only because HEAD is a stale
  different implementation.
- **Regression harness gates**: `scripts/ws3_regression_compare.py`'s built-in
  "≥ N per warning" and "invented numbers" checks are coarse heuristics (they
  flag comma-split figures like `28,000`→`28`/`000` and `PMG36 6.3`→`6.3`, and
  the baseline "fails" them identically) — read the per-run summaries, not just
  the gate line.
