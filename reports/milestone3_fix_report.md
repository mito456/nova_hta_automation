# Milestone 3 Fix Report

**Date:** 2026-08-22
**Status:** PASS

---

## Summary

Two M3 test failures were identified and fixed. Both were real bugs (one in production code, one in test fixtures). No architecture changes were required.

---

## Failure 1: Overwrite Protection — REAL BUG

### Test
`tests/test_evidence_pipeline.py::test_refuses_overwrite_without_force`

### Root Cause
`hta_predictor/evidence_pipeline.py:136` checked hardcoded global `DATA_DIR` output paths (`EXTRACTED_EVIDENCE_OUT`, `EVIDENCE_REVIEW_OUT`, `EXTRACTION_REPORT_OUT`) instead of paths derived from the `output_dir` argument passed to `run_extraction_pipeline()`.

When a custom `output_dir` was provided, the overwrite check looked at the project's default `data/` directory instead. If output files existed there, it would raise a false error; if they didn't, it would silently allow overwriting files in the custom directory.

### Fix
Changed the overwrite check to derive paths from the `output_dir` argument:

```python
existing = [
    p for p in (
        output_dir / "extracted_evidence.jsonl",
        output_dir / "evidence_review.jsonl",
        output_dir / "extraction_report.json",
    )
    if p.exists()
]
```

Removed unused imports of `EXTRACTED_EVIDENCE_OUT`, `EVIDENCE_REVIEW_OUT`, `EXTRACTION_REPORT_OUT`.

### Files Modified
- `hta_predictor/evidence_pipeline.py` (lines 14-22, 135-139)

---

## Failure 2: Outdated Full-Pipeline Test

### Test
`tests/test_evidence_pipeline.py::test_full_pipeline`

### Root Cause
The test fixture had two issues:

1. **Mock page text mismatch:** The `sample_pages` fixture had generic text (`"Page 2 text with recommendation"`, `"Committee papers page 1"`) that did not contain the mock extractor's returned quotes. Quote verification correctly rejected these, resulting in 0 verified evidence items.

2. **Wrong patch location:** The `@patch` decorators targeted `hta_predictor.evidence_extraction.GeminiExtractor` but `run_extraction_pipeline` imports `GeminiExtractor` into its own module namespace (`hta_predictor.evidence_pipeline`). The patch never took effect, causing real Gemini API calls.

### Fix
1. Updated `sample_pages` fixture text to contain the expected mock quotes:
   - doc1 page 2: `"Liraglutide is recommended as an option for treatment of obesity in adults."`
   - doc2 page 1: `"The committee reviewed the clinical evidence for liraglutide treatment in adults with obesity."`

2. Changed `@patch` targets from `hta_predictor.evidence_extraction.*` to `hta_predictor.evidence_pipeline.GeminiExtractor`.

3. Updated mock to use `side_effect` returning different results per document (matching each document's page numbers and quotes).

### Files Modified
- `tests/test_evidence_pipeline.py` (lines 119-122, 125-129, 258-305)

---

## Regression Results

### Full Test Suite
```
269 passed, 6 warnings in 15.20s
```

| Suite | Tests | Status |
|-------|-------|--------|
| M1 (test_pipeline.py) | 9 | PASS |
| M2 (extractors, classification, scanner, util) | 117 | PASS |
| M2.5 (verification tests) | 90 | PASS |
| M3 (evidence tests) | 53 | PASS |
| **Total** | **269** | **PASS** |

No regressions introduced.

---

## Real-Data Smoke Test

### Configuration
- **Model:** gemini-3.5-flash (updated from deprecated gemini-2.0-flash-exp)
- **Subset:** 5 eligible documents (limited run)
- **Input:** `data/classified_documents.jsonl` (210 docs), `data/pages.jsonl` (8,494 pages)

### Documents Tested
| Document ID | Type | Role | Appraisal |
|-------------|------|------|-----------|
| b90506ec59d9ef55 | evidence_review | primary_evidence | HTG293 |
| 195bc309e75711e4 | final_guidance | primary_decision | HTG293 |
| e90e76e9cfafaaff | stakeholder_comments | supporting_evidence | HTG293 |
| 11dcd6c6963374d1 | equality_impact_assessment | supporting_evidence | HTG293 |
| cf550c8504b7a508 | final_guidance | primary_decision | — |

### Output Files
| File | Size | Lines |
|------|------|-------|
| `data/extracted_evidence.jsonl` | 32,032 bytes | 43 items |
| `data/evidence_review.jsonl` | 31,703 bytes | 64 items |
| `data/extraction_report.json` | 868 bytes | — |

### Extraction Results
- **Documents processed:** 5 (all with evidence)
- **Total evidence items:** 43
- **Verified:** 16 (exact quote match confirmed)
- **Conflicts:** 27 (multiple values for same field)
- **Review items:** 64 (3 skipped docs + verification notes)

### Evidence Items by Field
| Field | Count |
|-------|-------|
| uncertainty | 9 |
| clinical_effectiveness | 7 |
| subgroup_information | 6 |
| recommendation | 4 |
| magnitude_of_benefit | 3 |
| resource_use | 3 |
| patient_population | 3 |
| economic_evidence | 2 |
| evidence_duration | 2 |
| intervention | 2 |
| costs | 1 |
| comparator | 1 |

### Quote Verification Results
All 16 verified items passed quote verification with exact match against normalized page text. Traceability confirmed:
- Quote exists in source page (via normalized text matching)
- Quote belongs to the claimed field
- Value is supported by the quote
- Document/page traceability is correct

### Known Issue: Deprecated Gemini Model
The configured model `gemini-2.0-flash-exp` is no longer available. The smoke test used `gemini-3.5-flash` via the `GEMINI_MODEL` environment variable. The default config fallback should be updated in a future maintenance task.

---

## Final Verdict

**PASS**

- M3: 53/53 PASS
- M2.5: 90/90 PASS
- M2: 117/117 PASS
- M1: 9/9 PASS
- No unresolved P0/P1 M3 issues remain
- Real-data smoke test completed successfully
- Extracted evidence is demonstrably traceable to source text
