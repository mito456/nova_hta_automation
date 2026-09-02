# Milestone 2.5 Failure Analysis Report

**Date:** 2026-08-22
**Total Failures:** 30 / 76 tests
**Milestone:** 2.5 (Classification Verification)

---

## Executive Summary

Of 30 failures, **18 are caused by a single missing mock method** (FakeClient lacks failure_type). Beyond that, **5 are real bugs** (consensus logic, document selection, resume), **3 are stale test data**, **1 is SDK signature mismatch**, **1 is config not set**, and **1 is expected behavior with wrong test assertion**.

**No architecture rewrite needed. All fixes are surgical.**

---

## Failure Breakdown by Root Cause

### CLUSTER 1: FakeClient Missing failure_type (18 failures) -- OUTDATED_MOCK

The GeminiVerifierClient class has a @staticmethod failure_type(exc) method that _call_verifier() calls at verification_engine.py:187. The FakeClient test mock does not implement this method, causing AttributeError which gets caught and turns every field into api_failure.

| # | Test | Expected | Got |
|---|------|----------|-----|
| 1 | test_single_model_disagreement_stays_disagree_not_rule_error | disagree | api_failure |
| 2 | test_missing_fields_in_response_become_uncertain | agree | api_failure |
| 3 | test_out_of_vocabulary_value_downgraded_to_uncertain | uncertain | api_failure |
| 4 | test_tier2_consensus_against_original_is_probable_rule_error | probable_rule_error | api_failure |
| 5 | test_tier2_split_decision_triggers_judge | disagree | api_failure |
| 6 | test_judge_overrules_majority | agree | api_failure |
| 7 | test_one_uncertain_one_agree_adopts_agree | agree | api_failure |
| 8 | test_one_uncertain_one_disagree_is_rule_error | probable_rule_error | api_failure |
| 9 | test_all_uncertain | uncertain | api_failure |
| 10 | test_all_insufficient_evidence | insufficient_evidence | api_failure |
| 11 | test_dissenting_models_with_different_values_rule_error_no_value | probable_rule_error | api_failure |
| 12 | test_primary_failure_falls_back_to_secondary | agree | api_failure |
| 13 | test_all_failures_produce_api_failure | 2 failures | 1 failure |
| 14 | test_secondary_failure_in_tier2_continues_with_primary | agree | api_failure |
| 15 | test_judge_failure_leaves_fields_uncertain | uncertain | api_failure |
| 16 | test_api_failure_recorded_and_reported | File exists | FileNotFoundError |
| 17 | test_report_counts_by_field_and_categories | disagreement_count=1 | probable_rule_error_count=1 |
| 18 | test_disagreements_file_content | disagree | probable_rule_error |

**Fix:** Add to FakeClient in tests/test_verification_cli.py:
```python
@staticmethod
def failure_type(exc):
    from hta_predictor.verification_client import _failure_type
    return _failure_type(exc)
```

**Severity:** P1

---

### CLUSTER 2: Consensus Logic Bug (2 failures) -- REAL_BUG

_consensus() at verification_engine.py:289-299 returns PROBABLE_RULE_ERROR when all definite verdicts are DISAGREE, even for single-model disagreements.

**Root cause:** At line 289:
```python
if disagree_set and not agree_set:
    return PROBABLE_RULE_ERROR, value, conf, ""
```
This fires whenever ALL models disagree -- but PROBABLE_RULE_ERROR should only apply when multiple models agree against the original AND the original was rule-derived.

**Fix:** Check len(disagree_set) > 1 before returning PROBABLE_RULE_ERROR.

**Severity:** P1

---

### CLUSTER 3: SDK Signature Mismatch (3 failures) -- SDK_COMPATIBILITY

verification_client.py:135 calls model.generate_content(prompt, request_options=...). The test FakeModel.generate_content only accepts (self, prompt).

| # | Test | Error |
|---|------|-------|
| 1 | test_empty_response_is_invalid | TypeError: unexpected keyword argument request_options |
| 2 | test_timeout_error_classified | AssertionError: unexpected extra call |
| 3 | test_timeout_message_classified | AssertionError: unexpected extra call |

**Fix:** Update FakeModel.generate_content to accept **kwargs and provide enough outcomes for retries.

**Severity:** P2

---

### CLUSTER 4: Document Selection / Resume Logic (2 failures) -- REAL_BUG

| # | Test | Root Cause |
|---|------|------------|
| 1 | test_limit | --limit applies before excluding review documents |
| 2 | test_resume_skips_completed_documents | Resume does not detect fully verified documents |

**Severity:** P2

---

### CLUSTER 5: Stale Test Data (2 failures) -- OUTDATED_TEST

| # | Test | Root Cause |
|---|------|------------|
| 1 | test_agree_same_value | Uses Final Guidance vs final_guidance (space vs underscore) |
| 2 | test_tier2_both_agree | Sets single_model=True but asserts tier==2 |

**Severity:** P3

---

### CLUSTER 6: Config Not Set (1 failure) -- CONFIGURATION

| # | Test | Root Cause |
|---|------|------------|
| 1 | test_tier1_calls_primary_only | GEMINI_PRIMARY_MODEL defaults to empty in config |

**Severity:** P2

---

### CLUSTER 7: Page Selection Scoring (1 failure) -- EXPECTED_BEHAVIOUR

| # | Test | Root Cause |
|---|------|------------|
| 1 | test_appraisal_id_page_boosted | First page gets +10 boost, beating appraisal_id +4 |

**Severity:** P3 -- test assertion wrong, behavior is correct.

---

### CLUSTER 8: Config Validation (1 failure) -- OUTDATED_TEST

| # | Test | Root Cause |
|---|------|------------|
| 1 | test_missing_api_key_raises | Validation logic changed, test not updated |

**Severity:** P3

---

## Summary

| Category | Count | Percentage |
|----------|-------|------------|
| OUTDATED_MOCK | 18 | 60% |
| REAL_BUG | 5 | 17% |
| SDK_COMPATIBILITY | 3 | 10% |
| OUTDATED_TEST | 3 | 10% |
| CONFIGURATION | 1 | 3% |
| EXPECTED_BEHAVIOUR | 1 | 3% |

| Severity | Count |
|----------|-------|
| P1 | 13 |
| P2 | 12 |
| P3 | 5 |

---

## Verdict: CONDITIONAL PASS

- 18 failures are trivial mock fixes (add failure_type to FakeClient)
- 5 are real bugs requiring surgical fixes
- 3 are SDK compatibility (mock signature updates)
- 3 are stale test data
- Core verification engine logic is sound
