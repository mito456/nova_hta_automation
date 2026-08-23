# Features Implemented - novo_pipeline (hta-predictor)

A comprehensive inventory of all features implemented in the hta-predictor pipeline.

---

## Project Overview

**Name**: `hta-predictor` v0.1.0
**Purpose**: Deterministic, traceable ingestion and analysis pipeline for NICE (National Institute for Health and Care Excellence) obesity/weight-management Health Technology Assessment (HTA) source documents.
**Python**: >= 3.10
**Key Dependencies**: PyMuPDF, google-generativeai (Gemini), python-dotenv, pydantic, pytest

---

## Milestone 1: Document Ingestion

### 1. Recursive File Scanner

- **File**: `hta_predictor/scanner.py`
- Recursively scans source directory tree with deterministic `ScanRecord` objects sorted lexicographically
- Auto-descends through single-child wrapper directories to find content root
- System-file filtering: ignores `.DS_Store`, `._*` resource forks, `~$*` Office locks, hidden files
- File-type classification: pdf, html, txt, csv, json, docx, xlsx, unknown
- Windows long-path support via `\\?\` extended-length path prefix

### 2. File Hashing & Deterministic Document IDs

- **File**: `hta_predictor/util.py`
- SHA-256 streaming hashing for large files
- Deterministic document ID: `SHA256(normalized_relative_path + ":" + file_sha256)`
- Cross-platform reproducibility via POSIX path normalization

### 3. Page-Level Text Extraction (Multi-format)

- **File**: `hta_predictor/extractors.py`
- **PDF**: PyMuPDF with whitespace normalization, empty/low-text detection
- **HTML**: Custom `_HTMLTextParser` (stdlib), strips `<script>/<style>/<head>`
- **Plain text**: Multi-encoding fallback (utf-8, utf-16, latin-1)
- **CSV**: Tab-separated row output
- **JSON**: Pretty-print with fallback to raw normalization
- **DOCX**: OOXML ZIP parsing (no python-docx dependency)
- **XLSX**: Shared strings + worksheet XML parsing (no openpyxl dependency)
- OCR flagging for documents with ≥50% empty pages

### 4. Quality Checks & Metadata Enrichment

- Empty page detection (0 non-whitespace characters)
- Low-text page detection (< 25 non-whitespace characters)
- Failed page extraction tracking
- OCR-needed detection (≥50% empty pages)

### 5. Duplicate Detection

- **File**: `hta_predictor/pipeline.py`
- Content-based detection via SHA-256 file hash
- First-in-sorted-order is canonical
- Duplicates recorded with `duplicate_of` reference

### 6. Pipeline Orchestration

- **File**: `hta_predictor/pipeline.py`
- `run_pipeline()`: scan → hash → duplicate detection → parse → quality checks → report → write
- `--limit N`: process first N documents
- `--force`: overwrite existing artifacts
- Custom `--source-dir` and `--output-dir` paths

### 7. Atomic Manifest Writers

- **File**: `hta_predictor/writer.py`
- Atomic writes via temp-file-then-replace
- Pages sorted by `(document_id, page_number)`
- Overwrite protection (raises `RuntimeError` if files exist and `force=False`)

### 8. Ingestion Outputs

- `data/documents.jsonl` — one JSON object per source document
- `data/pages.jsonl` — one JSON object per extracted page
- `data/ingestion_report.json` — aggregate statistics, duplicate map, failure list

### 9. Ingestion CLI

- **File**: `scripts/ingest_documents.py`
- Flags: `--source-dir`, `--output-dir`, `--limit N`, `--force`

---

## Milestone 2: Document Classification & Metadata Enrichment

### 10. Rules-Based Document Classification

- **File**: `hta_predictor/classification.py`
- **Lifecycle stage**: Regex matching → `published`, `in_development`, `awaiting_development`, `topic_prioritisation`, `guideline`, `health_technology_guidance`, `rules`, `unknown`
- **Document type**: ~45+ regex rules → 21 types (final_guidance, draft_guidance, committee_papers, etc.)
- **Document role**: Maps type + stage → `primary_decision`, `primary_evidence`, `supporting_evidence`, `background`, `administrative`, `unknown`
- **Version status**: `final`, `draft`, `consultation`, `historical`, `current`, `unknown`
- **Confidentiality**: `non_confidential`, `confidential`, `public`
- **Relevance**: `high`, `medium`, `low`, `exclude`, `unknown`

### 11. Appraisal ID Extraction

- **Function**: `extract_appraisal_id`
- Regex extraction of NICE identifiers: `TA*`, `HTG*`, `ID*`, `GID-TA*`, `TSID*`

### 12. Asset Name Extraction

- **Function**: `extract_asset_name`
- Extracts drug/technology name from folder structure (e.g., "Semaglutide (TA875)" → "Semaglutide")

### 13. Controlled Vocabulary Validation

- Validates all classification outputs against enum-defined vocabularies

### 14. Cross-Validation & Conflict Detection

- Detects conflicts (e.g., published lifecycle with draft guidance type)
- Low average confidence (< 0.7) triggers `needs_review` flag

### 15. LLM Fallback (Stub)

- **Function**: `llm_fallback_classify`
- Stub for future LLM-based classification of ambiguous documents

### 16. Classification Report

- **Data class**: `ClassificationReport`
- Aggregated statistics: counts by rules/llm/hybrid, needs_review, document types, appraisal IDs, assets

### 17. Classification Outputs

- `data/classified_documents.jsonl` — full classification per document
- `data/classification_report.json` — aggregate statistics
- `data/classification_review.jsonl` — flagged documents only

### 18. Classification Writers

- **File**: `hta_predictor/classification_writer.py`
- Atomic JSONL writers with overwrite protection

### 19. Classification CLI

- **File**: `scripts/classify_documents.py`
- Flags: `--input-dir`, `--output-dir`, `--limit N`, `--force`, `--rules-only`, `--review`, `--reclassify`

---

## Milestone 2.5: Independent AI Classification Verification

### 20. Tiered Verification Strategy

- **File**: `hta_predictor/verification_engine.py`
- **Tier 1**: High-confidence → one Gemini pass
- **Tier 2**: Lower confidence (< 0.8) → two independent verifiers
- **Tier 3**: Review/conflict/unknown → two verifiers + judge tie-breaking

### 21. Gemini Verification Client

- **File**: `hta_predictor/verification_client.py`
- Configurable retry with exponential backoff + jitter
- Request rate limiting and timeout handling
- Structured failure taxonomy (config, API, timeout, invalid response)
- Injectable model factory for test mocking

### 22. Verification Context Selection

- **File**: `hta_predictor/verification_context.py`
- Deterministic page selection with priority scoring
- Keywords: title, NICE/appraisal ID, asset name, recommendations
- Configurable max pages (6) and max chars per page (1500)

### 23. Verification Prompt Engineering

- **File**: `hta_predictor/verification_context.py`
- `build_verification_prompt`: Independent audit instructions
- `build_judge_prompt`: Tie-breaking with competing interpretations

### 24. Deterministic Consensus Logic

- **File**: `hta_predictor/verification_engine.py`
- Per-field consensus across models
- `compare_with_original`: Reconciles model verdicts vs original values
- `vocabulary_ok`: Enforces controlled vocabularies
- Judge pass for split decisions

### 25. Verification Pydantic Models

- **File**: `hta_predictor/verification_models.py`
- `ModelFieldVerdict`, `GeminiVerificationResponse`, `FieldVerificationResult`
- `VerificationFailure`, `DocumentVerificationSummary`

### 26. Verification Outputs

- `data/classification_verification.jsonl` — field-level verification results
- `data/classification_disagreements.jsonl` — disagree/uncertain rows
- `data/classification_verified.jsonl` — original + verification metadata
- `data/verification_failures.jsonl` — API failure records
- `data/verification_report.json` — aggregate audit statistics

### 27. Verification Report Builder

- **File**: `hta_predictor/verification_writer.py`
- Aggregates agreement rates, tier distribution, API call counts

### 28. Resume Support

- **File**: `hta_predictor/verification_writer.py`
- Completed documents skipped on re-run
- API-failed documents retried
- `--force` clears prior results

### 29. Verification CLI

- **File**: `scripts/verify_classification.py`
- Flags: `--limit N`, `--force`, `--appraisal-id TA*`, `--review-only`, `--single-model`

---

## Milestone 3: Evidence Extraction

### 30. LLM-Based Evidence Extraction

- **File**: `hta_predictor/evidence_extraction.py`
- `GeminiExtractor`: temperature 0.1, max tokens 8192, JSON response mode
- System prompt: extract ONLY explicitly stated info with verbatim quotes

### 31. Evidence Field Extraction by Document Type

- **File**: `hta_predictor/config.py`
- 15 HTA-relevant fields: recommendation, patient_population, intervention, comparator, clinical_effectiveness, magnitude_of_benefit, economic_evidence, icer, costs, resource_use, uncertainty, evidence_duration, real_world_evidence, subgroup_information, commercial_arrangement
- Per-document-type field mapping (13 fields for final_guidance, 12 for company_submission, 3 for draft_scope)

### 32. Page Selection for Evidence Extraction

- **Function**: `select_pages_for_extraction`
- Keyword-based scoring with 40+ HTA terms
- First page +5 boost, last page +3 boost
- Max 50 pages per document

### 33. Evidence Validation & Quote Verification

- **File**: `hta_predictor/evidence_utils.py`
- `normalize_quote`: Zero-width char cleanup, whitespace normalization
- `find_quote_in_text`: Fuzzy matching with `difflib.SequenceMatcher` (min ratio 0.85)
- `is_meaningful_quote`: Filters < 5 words, < 30 chars, or low alpha ratio

### 34. Evidence Post-Processing

- **File**: `hta_predictor/evidence_extraction.py`
- `validate_and_verify_evidence`: Field presence, confidence threshold, quote verification
- `detect_conflicts`: Flags materially different values (word overlap < 0.7)

### 35. Evidence Pipeline Orchestration

- **File**: `hta_predictor/evidence_pipeline.py`
- `run_extraction_pipeline`: load → filter → group → extract → aggregate → write
- **Eligibility filtering**: primary/supporting evidence, relevance ≠ exclude, not needs_review

### 36. Evidence Data Models

- **File**: `hta_predictor/models.py`
- `EvidenceItem`: Atomic evidence with all metadata fields
- `ExtractionReport`: Aggregate statistics

### 37. Evidence Outputs

- `data/extracted_evidence.jsonl` — verified evidence items
- `data/evidence_review.jsonl` — items needing review + skipped documents
- `data/extraction_report.json` — aggregate statistics

### 38. Evidence Extraction CLI

- **File**: `scripts/extract_evidence.py`
- Flags: `--input-dir`, `--output-dir`, `--limit N`, `--force`, `--dry-run`
- Requires `GEMINI_API_KEY`

---

## Configuration & Infrastructure

### 39. Central Configuration Module

- **File**: `hta_predictor/config.py`
- All paths resolve relative to project root
- Loads `.env` via python-dotenv
- Gemini API settings, evidence extraction settings, verification settings

### 40. Environment Files

- `.env.example` — template with documented variables
- `.env` — active configuration (in .gitignore)

### 41. Core Data Structures

- **File**: `hta_predictor/models.py`
- `ScanRecord`, `DocumentRecord`, `PageRecord`, `IngestionReport`
- Enums: `ParseStatus`, `ExtractionStatus`, `EvidenceField`, `ExtractionMethod`, `EvidenceStatus`

---

## Testing (13 Test Files, 200+ Tests)

| Test File                        | Coverage                                                |
| -------------------------------- | ------------------------------------------------------- |
| `test_pipeline.py`             | 8 tests: manifest, stable IDs, duplicates, failures     |
| `test_scanner.py`              | 8 tests: discovery, filtering, ordering, classification |
| `test_util.py`                 | 8 tests: ID determinism, hashing, path normalization    |
| `test_extractors.py`           | 10 tests: all formats, OCR flagging, error handling     |
| `test_classification.py`       | ~60 tests: all classification dimensions                |
| `test_verification_engine.py`  | ~30 tests: consensus, tiers, judge logic                |
| `test_verification_client.py`  | ~15 tests: retries, timeouts, API errors                |
| `test_verification_context.py` | ~15 tests: page selection, prompts                      |
| `test_verification_cli.py`     | ~15 tests: CLI flags, resume, exit codes                |
| `test_evidence_extraction.py`  | ~15 tests: extraction, validation, conflicts            |
| `test_evidence_pipeline.py`    | ~10 tests: pipeline orchestration                       |
| `test_evidence_utils.py`       | ~15 tests: quote verification                           |

---

## CLI Entry Points

| Script                               | Milestone | Purpose                                           |
| ------------------------------------ | --------- | ------------------------------------------------- |
| `scripts/ingest_documents.py`      | 1         | Scan, hash, extract, deduplicate, write manifests |
| `scripts/classify_documents.py`    | 2         | Rule-based + optional LLM classification          |
| `scripts/verify_classification.py` | 2.5       | Independent multi-model AI verification audit     |
| `scripts/extract_evidence.py`      | 3         | LLM-based structured evidence extraction          |

---

## Pipeline Data Flow

```
Source Files (NICE obesity/weight-management documents)
    │
    ▼  [Milestone 1: ingest_documents.py]
    ├── Recursive scan + system file filtering
    ├── SHA-256 hashing + deterministic document IDs
    ├── Multi-format page-level text extraction
    ├── Quality checks + duplicate detection
    │
    ▼  data/documents.jsonl + data/pages.jsonl + data/ingestion_report.json
    │
    ▼  [Milestone 2: classify_documents.py]
    ├── Rules-based classification (6 dimensions, 21+ types)
    ├── Appraisal ID + asset name extraction
    ├── Controlled vocabulary validation + cross-validation
    │
    ▼  data/classified_documents.jsonl + data/classification_report.json
    │
    ▼  [Milestone 2.5: verify_classification.py]
    ├── Deterministic page selection for verification context
    ├── Tiered multi-model Gemini verification
    ├── Deterministic consensus + judge tie-breaking
    │
    ▼  data/classification_verification.jsonl + data/verification_report.json
    │
    ▼  [Milestone 3: extract_evidence.py]
    ├── Document eligibility filtering
    ├── HTA-relevant page selection + keyword scoring
    ├── LLM structured extraction (15 fields)
    ├── Quote verification + conflict detection
    │
    ▼  data/extracted_evidence.jsonl + data/extraction_report.json
```

---

## Summary Statistics

- **210 documents** scanned (181 parsed, 29 duplicates, 0 failures)
- **8,494 pages** extracted across PDF, HTML, and other formats
- **20 unique appraisal IDs** detected (TA664, TA875, TA1026, HTG293, ID6516, etc.)
- **20 unique assets** detected (Semaglutide, Liraglutide, Tirzepatide, Orforglipron, etc.)
- **21 documents** flagged for review by classification layer

---

*Generated: 2026-08-21*
