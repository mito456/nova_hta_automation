# Milestone 3 Failure Analysis Report

**Date:** 2026-08-22
**Total Failures:** 2 / 40 tests
**Milestone:** 3 (Evidence Extraction Pipeline)

---

## Executive Summary

Of 2 failures, **1 is a real bug** (overwrite protection uses hardcoded paths) and **1 is a stale test** (mock quote does not match mock page text). Neither indicates a fundamental failure in evidence extraction logic.

**No architecture rewrite needed. Both fixes are surgical.**

---

## Failure 1: test_refuses_overwrite_without_force -- REAL_BUG

| Attribute | Value |
|-----------|-------|
| Test | test_refuses_overwrite_without_force |
| File | tests/test_evidence_pipeline.py:348 |
| Expected | RuntimeError with already exist |
| Actual | No exception raised |
| Category | REAL_BUG |
| Severity | P1 |
| Blocks Milestone | No |

### Trace

Test creates output files in tmp_path/output. Calls run_extraction_pipeline(input_dir=..., output_dir=..., force=False). Code checks at evidence_pipeline.py:136 using hardcoded EXTRACTED_EVIDENCE_OUT, EVIDENCE_REVIEW_OUT, EXTRACTION_REPORT_OUT paths which resolve to PROJECT_ROOT/data, not the test output_dir. The check finds 0 existing files at hardcoded paths and proceeds without raising.

### Root Cause

evidence_pipeline.py:136 checks hardcoded global paths instead of the output_dir parameter:
```python
# CURRENT (broken):
existing = [p for p in (EXTRACTED_EVIDENCE_OUT, EVIDENCE_REVIEW_OUT, EXTRACTION_REPORT_OUT) if p.exists()]

# SHOULD BE:
existing = [p for p in (output_dir / "extracted_evidence.jsonl", output_dir / "evidence_review.jsonl", output_dir / "extraction_report.json") if p.exists()]
```

### Impact

Overwrite protection is completely non-functional when output_dir differs from DATA_DIR.

### Fix

One-line change in hta_predictor/evidence_pipeline.py:136.

---

## Failure 2: test_full_pipeline -- OUTDATED_TEST

| Attribute | Value |
|-----------|-------|
| Test | test_full_pipeline |
| File | tests/test_evidence_pipeline.py:301 |
| Expected | report.documents_with_evidence == 2 |
| Actual | report.documents_with_evidence == 0 |
| Category | OUTDATED_TEST |
| Severity | P2 |
| Blocks Milestone | No |

### Trace

Mock extractor returns evidence with quote Liraglutide is recommended as an option but page text is Page 2 text with recommendation. Quote verification fails because the quote does not exist in the page text. All items go to review_items instead of evidence_items. documents_with_evidence stays 0.

### Root Cause

Mock data inconsistency: the mock extractor returns a detailed quote that does not exist in the short placeholder page text from the fixture.

### Fix

Update mock page text to contain the expected quote: Liraglutide is recommended as an option for treatment of obesity in adults.

---

## Summary

| Category | Count | Percentage |
|----------|-------|------------|
| REAL_BUG | 1 | 50% |
| OUTDATED_TEST | 1 | 50% |

| Severity | Count |
|----------|-------|
| P1 | 1 |
| P2 | 1 |

---

## Verdict: CONDITIONAL PASS

- 1 real bug (overwrite protection) is a one-line fix
- 1 stale test (mock data mismatch) is a test data fix
- Core evidence extraction pipeline works correctly
- All 38 other tests pass
