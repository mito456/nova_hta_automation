# WS4 — Reasoning Verification Layer: Implementation Report

Status: **complete**. WS4 runs as an independent verification stage after WS3, on
both the mock and live-Gemini paths, wired into the pipeline behind an opt-in
flag. WS2 retrieval and WS3 reasoning behaviour are unchanged; the Streamlit UI is
untouched.

```
EvidencePacket (WS2) → ReasoningOutput (WS3) → VerificationOutput (WS4)
```

---

## 1. Architecture

WS4 is an **independent critic**, not a second reasoner. It reads the WS2
`EvidencePacket` and the WS3 `ReasoningOutput`, checks the WS3 claims against the
packet, and emits a `VerificationOutput`. It never regenerates an assessment,
never mutates either input, and never rewrites the deterministic
`precedent_comparison` — it only reports on it.

New package `hta_predictor/reasoning_verification/` (named to avoid collision with
the unrelated Milestone-2.5 `hta_predictor/verification_*.py` classification
verifier):

| file | role |
|---|---|
| `schema.py` | `VerificationOutput` Pydantic contract + enums. Reuses `hta_predictor.reasoning.schema.SourceRef` — no second citation model. |
| `deterministic.py` | Cheap no-LLM checks + `DeterministicFindings` (invented ids, untraceable numbers, precedent mismatch). |
| `prompts.py` | Critic `SYSTEM_PROMPT` + `build_user_prompt(packet, reasoning, findings)`. |
| `llm_verifier.py` | `GeminiCriticClient` + `LLMVerificationPayload` — mirrors `reasoning/llm_agent.py`, native `response_schema`, same retry knobs. |
| `mock.py` | Deterministic offline critic (`mock_verification_payload`). |
| `verifier.py` | `ReasoningVerifier` — orchestrates deterministic + LLM/mock, merges, re-checks immutability, derives `overall_status`. |

Data flow inside `ReasoningVerifier.verify()`:

```
snapshot(packet, reasoning, precedent_comparison)          # JSON deep copies
  → run_deterministic_checks()  → det_checks + findings
  → mock_verification_payload()  OR  GeminiCriticClient.generate()
       (LLM RuntimeError → empty payload + llm_failed=True)
  → _assemble_claim_checks(): LLM verdicts, deterministic overrides,
       synthetic per-finding checks
  → re-snapshot → 3 immutability DeterministicChecks
  → _derive_overall_status() + summary + support_level_counts
  → VerificationOutput
```

## 2. Schema (`VerificationOutput`)

All models `extra="forbid"`.

- `request_id`
- `claim_checks[]` — `ClaimCheck`:
  - `claim`, `claim_type` (`ClaimType` enum: positive_driver, negative_driver,
    evidence_gap, suggested_restriction, preliminary_recommendation,
    severity_modifier, reasoning_narrative, precedent_claim, numerical_claim,
    source_citation)
  - `support_level` (`SupportLevel` enum: **verified, partially_supported,
    unsupported, contradicted, unverifiable**)
  - `supported` — derived flag (`True` iff verified/partially_supported), a
    `model_validator` overwrites any supplied value
  - `cited_sources[]` / `checked_against[]` — `SourceRef` (reused from WS3)
  - `reason`, `required_revision` (nullable), `origin` (`deterministic` / `llm` / `combined`)
- `deterministic_checks[]` — `DeterministicCheck` (`name`, `passed`, `detail`, `offending_items[]`)
- `overall_status` (`OverallStatus` enum: **verified, needs_revision, failed**)
- `verification_summary`, `critical_issues[]`, `support_level_counts{}`
- `verified_at` (ISO-8601 UTC), `generated_by`, `verifier_model_used`,
  `reasoning_model_used` (echoed from `ReasoningOutput.model_used`)

Re-export shim `hta_predictor/schemas/verification_output.py` +
`hta_predictor.schemas.VerificationOutput`, matching the existing `reasoning_output.py` pattern.

### `overall_status` derivation

| status | when |
|---|---|
| `failed` | any integrity check false (`evidence_packet_not_mutated` / `reasoning_output_not_mutated` / `precedent_comparison_not_mutated`), **or** the live critic never returned schema-valid JSON after retries |
| `needs_revision` | not failed, and any claim `unsupported`/`contradicted`, or any `required_revision` set, or a non-integrity deterministic check failed, or `critical_issues` non-empty |
| `verified` | everything else |

## 3. Deterministic checks (`deterministic.py`)

Run before the LLM and always, regardless of critic path:

1. **`cited_sources_resolve`** — every `SourceRef` on every driver/gap/restriction/
   severity_modifier is resolved: `chunk_id` ∈ packet `retrieved_evidence`,
   `case_id` ∈ packet precedents ∪ evidence cases, `note: "retrieval_warning: X"`
   → `X` ∈ packet warning codes, `note: "asset profile field: X"` → `X` ∈ `Asset`
   fields. Unresolved ids → check fails, id recorded in `findings.invented_*`.
2. **`numeric_claims_traceable`** — material numbers (magnitude ≥ 10, or a
   decimal, or `%`/`£`/`$` context; identifiers like `PMG36`/`TA875` excluded by a
   leading word-boundary) pulled from every rationale / `likely_impact` /
   `recommended_action` / `historical_basis` / recommendation rationale /
   narrative, then traced to the packet's number pool (numeric leaves + numbers
   embedded in any string leaf of `packet.model_dump()`). Untraceable → fails.
3. **`precedent_comparison_consistent`** — recompute with
   `hta_predictor.reasoning.precedent.build_precedent_comparison(packet)` and
   compare closest case id / similarity score / historical restrictions. Mismatch
   → fails (flags tampering with the authoritative layer; WS4 reports, never rewrites).
4. **`required_fields_present`** — `request_id` matches the packet,
   `reasoning_narrative` non-empty, `preliminary_recommendation` present.
5. **`evidence_packet_not_mutated` / `reasoning_output_not_mutated` /
   `precedent_comparison_not_mutated`** — JSON deep-equal of before/after snapshots,
   added by `verifier.py`.

The findings (invented ids, untraceable numbers per claim, precedent mismatch)
are also passed into the LLM prompt as pre-verified hints, and used in
`verifier.py` to (a) **downgrade** any LLM claim that leans on an invented source
to at best `unsupported` (`origin=combined`), and (b) append synthetic
`source_citation` / `numerical_claim` / `precedent_claim` `ClaimCheck`s so a
finding is represented even if the critic missed it.

## 4. LLM verification (`llm_verifier.py`, `prompts.py`)

- `LLMVerificationPayload` (`claim_checks[]`, `overall_assessment`,
  `critical_issues[]`); `GEMINI_VERIFICATION_RESPONSE_SCHEMA =
  to_gemini_schema(LLMVerificationPayload)` (same converter as WS3).
- `GeminiCriticClient` wraps `hta_predictor.llm_client.GeminiClient` with that
  `response_schema`; retry loop uses `GEMINI_MAX_RETRIES` /
  `GEMINI_RETRY_DELAY_SECONDS` / `GEMINI_TIMEOUT_SECONDS`; JSON-decode and
  `ValidationError` retried; permanent failure raises `RuntimeError`, which
  `verifier.py` maps to `overall_status = failed` **while still running and
  reporting all deterministic checks**.
- Model resolution: `model` arg → `GEMINI_MODEL` env → `gemini-flash-latest`
  (identical to WS3).
- The critic sees **only** the packet context (asset profile, precedents,
  retrieved evidence with citation ids, warnings), the WS3 `ReasoningOutput` (with
  `precedent_comparison` marked read-only), and the deterministic findings. No
  other context. System prompt forbids: inventing a source, inventing/inferring a
  number, rewriting WS3 output, producing a replacement recommendation, being
  charitable to unsupported claims.

## 5. Integration

Integration-only edits — no behavioural change to existing paths:

- **`pipeline/orchestrator.py`**
  - `verify_reasoning(packet_input, reasoning_input, *, use_mock=None, model=None) -> VerificationOutput`
    — accepts objects/dicts, `use_mock` defaults to `not GEMINI_API_KEY` (mirrors
    `reason_over_packet`), `.model_validate` round-trip.
  - `PipelineMode` gains `"verify"`; `PipelineResult` gains `verification_output`
    + `verification_output_path`.
  - `run_pipeline(..., reasoning_path=None, verify=False)` — `verify=True` runs
    WS4 after reasoning and writes
    `outputs/verification_outputs/{request_id}-{timestamp}.json`. `mode="verify"`
    loads a saved packet + `reasoning_path` and runs WS4 only. Existing modes
    unchanged when `verify` is not passed (regression-tested).
- **`scripts/run_pipeline.py`** — `--verify` flag, `--reasoning` path, `"verify"`
  in `--mode`; prints the verification path + `overall_status`.
- **`scripts/verify_reasoning.py`** (new, thin) — `--packet/--reasoning` or
  `--asset` (runs retrieve→reason→verify); `--mock` / `--real-llm` / `--model` /
  `--out`. Calls package APIs only.
- **`hta_predictor/schemas/`** — new `verification_output.py` shim + `__init__` export.

Untouched: `app.py`, `pipeline/ui_adapter.py`, `hta_predictor/retrieval/**`,
`hta_predictor/reasoning/**`, `hta_predictor/verification_*.py`, `precedent.py`
logic, the `EvidencePacket` contract.

## 6. Tests — `tests/reasoning_verification/` (30 tests, all offline)

| file | covers |
|---|---|
| `test_ws4_schema.py` | validates; `extra="forbid"`; `supported` derived-not-trusted; enum JSON round-trip; invalid enum rejected |
| `test_ws4_deterministic.py` | clean fixture passes all; invented `chunk_id` flagged; real number traces / fabricated ICER does not; `precedent_comparison` tamper flagged; inputs not mutated |
| `test_ws4_mock_verifier.py` | fully-supported → verified; assumed-evidence → partially_supported; invented source → unsupported + revision; fabricated number flagged; `directly_precedented` restriction absent from cited precedent → contradicted; precedent tamper → contradicted; `verify()` does not mutate packet/reasoning/precedent_comparison; output JSON round-trips |
| `test_ws4_llm_verifier.py` | fake `GeminiClient`: valid first reply; malformed→retry→success; persistent malformed → `RuntimeError`; `ReasoningVerifier` maps LLM failure → `overall_status=failed` with deterministic checks still run; missing API key raises |
| `test_ws4_integration.py` | WS2-fixture → WS3 mock → WS4 mock: clean → `verified`, every cited source resolves, no contradicted/unsupported; injected invented citation + fake number → `needs_revision` with `source_citation` + `numerical_claim` unsupported; `pipeline.orchestrator.verify_reasoning` matches the direct call |
| `test_ws4_pipeline.py` | real canonical LanceDB retrieval (skips without `lancedb`): `mode="verify"` writes a schema-valid `VerificationOutput`; `verify=True` on `reasoning_only` writes the artifact; **no** artifact when `verify` is not set |

Full repo suite after the change: **413 passed, 2 skipped** (both pre-existing and
unrelated: `data/lancedb_test` demo, opt-in Gemini smoke). No live Gemini call in
the normal suite.

## 7. Live verification (manual)

Command: `python scripts/verify_reasoning.py --packet examples/sample_evidence_packet.json --reasoning <ws3 mock output> --real-llm`

- **Clean fixture, live `gemini-flash-latest`** — `VerificationOutput` schema-valid;
  `overall_status = verified`; 10 claim checks, all cited sources resolve; 7/7
  deterministic checks pass; `verifier_model_used = gemini-flash-latest`.
- **Fault-injected reasoning** (invented `chunk_id TA999_FAKE_C1`; fabricated
  `123456` GBP/QALY in a rationale; a `directly_precedented` restriction —
  "Mandatory quarterly psychiatric review" — TA875 never applied), live
  `gemini-flash-lite-latest`:
  - LLM critic independently flagged **all three** — invented chunk id →
    `unsupported` + critical issue; fabricated number → critical issue; unsupported
    restriction → `unsupported` + critical issue.
  - deterministic layer independently produced synthetic `source_citation` and
    `numerical_claim` `unsupported` checks and failed `cited_sources_resolve` /
    `numeric_claims_traceable`.
  - `overall_status = needs_revision`; every cited source resolved.
- **LLM-unavailable case observed live** — when `gemini-flash-latest` returned
  `503 UNAVAILABLE` on all 3 retries, WS4 set `overall_status = failed`, recorded
  the failure in `critical_issues`, **and still caught both injected faults via the
  deterministic backstop**. This is the designed degradation path.

Mock path on the same fault-injected reasoning: invented source → `unsupported`,
fabricated number → `numerical_claim` unsupported + driver capped to
`partially_supported`, fake `directly_precedented` restriction → `contradicted` +
critical issue, `overall_status = needs_revision`.

## 8. Example output (clean sample fixture, mock critic)

```
overall_status: verified          verifier_model_used: mock   reasoning_model_used: mock
support_level_counts: {verified: 8, partially_supported: 9, unsupported: 0, contradicted: 0, unverifiable: 0}
deterministic_checks: cited_sources_resolve✓  numeric_claims_traceable✓  precedent_comparison_consistent✓
                      required_fields_present✓  evidence_packet_not_mutated✓  reasoning_output_not_mutated✓
                      precedent_comparison_not_mutated✓
critical_issues: []
claim_checks (17): 1 positive_driver verified + 1 partially_supported (evidence_status "assumed");
                   5 negative_drivers partially_supported; 4 evidence_gaps verified;
                   3 suggested_restrictions partially_supported (pattern_inferred, precedent resolvable);
                   preliminary_recommendation partially_supported (disclaimered);
                   severity_modifier verified (not_assessed); reasoning_narrative verified;
                   precedent_claim verified (matches recompute).
```

## 9. Known limitations

- **Numeric tracing is heuristic** (regex + magnitude filter). It can miss a
  fabricated number that coincidentally equals a packet number, or flag a
  legitimately derived quantity. The LLM critic is the backstop; the mock only
  *caps* an otherwise-good claim at `partially_supported` for an untraceable
  number, while the standalone `numerical_claim` synthetic check marks it
  `unsupported`.
- **The mock critic is rule-based, not semantic** — it validates the plumbing and
  the deterministic contract (source resolution, precedent basis, immutability),
  not nuanced clinical reasoning. Use `--real-llm` for substantive critique.
- **WS4 checks grounding and qualification, not domain correctness** of NICE
  precedent interpretation.
- **Live critic quality depends on the Gemini model.** Retries handle malformed
  JSON and transient errors; they do not catch a confidently-wrong-but-schema-valid
  verdict. A 503/allowance failure degrades to `overall_status = failed` with the
  deterministic checks still authoritative.
- `mode="verify"` in `run_pipeline` expects a WS2-contract `EvidencePacket`
  (as produced by `retrieve_evidence`); a hand-written loose packet should go
  through `pipeline.orchestrator.verify_reasoning` / `scripts/verify_reasoning.py`
  instead.
