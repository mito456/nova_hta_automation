# HTA Predictor Integrated Pipeline

This repository contains a single runnable HTA prototype pipeline for NICE-style obesity and weight-management appraisal evidence:

```text
Company Input
  -> Ingestion
  -> Processing / Canonical Records
  -> LanceDB
  -> Workstream 2 Retrieval
  -> EvidencePacket
  -> Workstream 3 Reasoning
  -> ReasoningOutput
```

The implementation preserves the original ingestion, extraction, classification, verification, retrieval, and reasoning modules while adding clean package boundaries and one integrated command.

## Streamlit UI

Run the frontend from the project root:

```bash
streamlit run app.py
```

The UI accepts one PDF, DOCX, or JSON upload. JSON files are validated as the
pipeline `AssetInput` contract and then passed into retrieval and reasoning.
PDF and DOCX files are first parsed through the existing ingestion pipeline; the
current UI then creates a conservative sparse asset profile from the ingested
text so the same LanceDB retrieval and Workstream 3 reasoning APIs can run.

## Repository Structure

```text
hta_predictor/
  ingestion/       Compatibility boundary for scanning, extraction, classification, verification
  processing/      Canonical materialization into AppraisalCase and EvidenceChunk rows
  retrieval/       Workstream 2 contracts, ranking, LanceDB adapter/setup, fusion, packet building
  reasoning/       Workstream 3 agent, mock reasoning, Gemini JSON-mode client, prompts, output schema
  schemas/         Stable imports for AssetInput, EvidencePacket, ReasoningOutput, canonical rows
  *.py             Original ingestion/processing modules retained for backward compatibility
pipeline/
  orchestrator.py  Main integration API for WS1 -> WS2 -> WS3
scripts/
  run_pipeline.py          One-command integrated pipeline
  build_lancedb_index.py   Thin wrapper for canonical LanceDB build
  retrieve_example.py      Thin retrieval-only wrapper
tests/
  ingestion/
  processing/
  retrieval/
  reasoning/
  integration/
data/
  records/         Existing canonical extraction records
  lancedb/         Generated canonical LanceDB index
outputs/
  evidence_packets/
  reasoning_outputs/
examples/
  asset_input.json
```

## Installation

```bash
python -m pip install -e ".[dev,retrieval]"
```

Workstream 3 reasoning runs on Google Gemini via `google-generativeai`, which is
already pulled in by the base install.

## Environment

`.env.example` documents all supported variables. The main `.env` drives
Workstream 3 reasoning through the shared Gemini configuration:

```bash
LANCEDB_PATH=data/lancedb
EMBEDDING_MODEL=hashing-v1
KNOWLEDGE_BASE_VERSION=local-v1
GEMINI_API_KEY=
GEMINI_MODEL=gemini-flash-latest
```

The same `GEMINI_*` variables are used by ingestion, extraction, classification
verification, and benchmarking. OpenRouter remains a backup provider for those
components only and is not used by Workstream 3. Secrets stay in `.env`; do not
commit them.

## Data Flow

Ingestion scans source documents, extracts page text, classifies document roles, verifies classification, and writes source-derived artifacts under `data/`.

Processing is the deterministic handoff into retrieval. `hta_predictor.processing.materialization.materialize_rows()` converts extraction records, page rows, document manifests, and classification rows into:

- `AppraisalCase`
- `EvidencePassage` / canonical evidence chunk

Retrieval consumes only canonical rows and LanceDB tables. It does not parse PDFs or raw source files.

LanceDB has one canonical adapter and one canonical setup module:

- `hta_predictor.retrieval.lancedb_store.LanceRetrievalStore`
- `hta_predictor.retrieval.lancedb_setup.build_lancedb_index`

The logical tables are:

- `appraisal_cases`
- `evidence_chunks`

Workstream 3 consumes only `EvidencePacket`. It does not read raw JSONL, PDFs, ingestion outputs, or LanceDB.

## Asset Contract

`AssetInput` preserves the 15 hard-contract fields:

- `development_phase`
- `mechanism`
- `target_population`
- `bmi_threshold`
- `comorbidities`
- `comparator`
- `mean_weight_loss`
- `trial_follow_up`
- `safety_profile`
- `treatment_duration`
- `weight_regain_assumption`
- `annual_price`
- `icer`
- `specialist_service_requirement`
- `stopping_rule`

Missing values remain explicit as `not_available`, `null`, or a supplied status. The pipeline does not invent missing values.

## Commands

Build or rebuild a LanceDB index:

```bash
python scripts/build_lancedb_index.py --index data/lancedb_test
```

Run retrieval only and write an `EvidencePacket`:

```bash
python scripts/run_pipeline.py --mode retrieve --asset examples/asset_input.json
```

Run reasoning only from a saved packet:

```bash
python scripts/run_pipeline.py --mode reasoning --packet outputs/evidence_packets/<packet>.json
```

Run the complete default pipeline:

```bash
python scripts/run_pipeline.py --asset examples/asset_input.json
```

By default, if no `GEMINI_API_KEY` is present, Workstream 3 uses the deterministic mock reasoning path so local CI and demos still run end to end. Use `--real-llm` to require Gemini.

## Outputs

Generated outputs are written under:

```text
outputs/
  evidence_packets/
  reasoning_outputs/
```

Generated LanceDB indexes are ignored by git via `.gitignore`:

```text
*.lance/
data/lancedb*/
outputs/
```

The root CSV files named `lancedb_appraisal_cases.csv`, `lancedb_evidence_chunks_all.csv`, and `lancedb_evidence_chunks_sample_20.csv` are debugging exports, not source inputs.

## Tests

Run workstream groups:

```bash
python -m pytest tests/ingestion -v
python -m pytest tests/processing -v
python -m pytest tests/retrieval -v
python -m pytest tests/reasoning -v
python -m pytest tests/integration -v
```

Run everything:

```bash
python -m pytest
```

The retrieval tests include a LanceDB/Arrow regression for the previous `StringArray data should contain 2 buffers only` failure. The integration test builds a real temporary LanceDB index from the existing canonical data, retrieves an `EvidencePacket`, and passes it into Workstream 3 reasoning.

## Compatibility

Existing imports such as `hta_predictor.retrieval.*` remain supported. The old `workstream3` package is retained as a thin compatibility wrapper over `hta_predictor.reasoning`.
