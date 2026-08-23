# hta-predictor

Deterministic, traceable ingestion pipeline for the read-only NICE
obesity / weight-management source dataset.

Milestone 1: **Ingestion**. This stage only converts source documents into
deterministic artifacts. No classification, LLM extraction, RAG,
normalization, or prediction is performed here.

## Pipeline

```text
raw NICE files
    ↓
recursive scanner
    ↓
SHA-256 + stable document ID
    ↓
page-level text extraction
    ↓
quality checks
    ↓
data/documents.jsonl
data/pages.jsonl
data/ingestion_report.json
```

## Run

```bash
python scripts/ingest_documents.py            # full run
python scripts/ingest_documents.py --limit 10 # first 10 docs (deterministic order)
python scripts/ingest_documents.py --force    # overwrite existing artifacts
```

Paths resolve relative to the project root, never the current working
directory. Optional `--source-dir`, `--output-dir`.

## Outputs

* `data/documents.jsonl` — one JSON object per source document.
* `data/pages.jsonl` — one JSON object per extracted page.
* `data/ingestion_report.json` — totals, duplicate map, failure list.

## Tests

```bash
python -m pytest
```

## Notes / limitations

* Source files are **never modified**. The scanner only reads.
* `document_id = SHA256(normalized_relative_path + ":" + file_sha256)`.
  Relative paths use POSIX separators and are always relative to the
  resolved content root.
* Windows-only files whose path exceeds 260 characters are read through the
  extended-length (`\\?\`) path form and PDFs are opened from byte streams.
* Temporary/system files (`.DS_Store`, `._*` resource forks, `~$*`, hidden
  dot-files, `__MACOSX`) are ignored.
* OCR is *not* performed in Milestone 1. Documents whose pages extract to no
  text are flagged `needs_ocr: true` and `ocr_performed: false`.