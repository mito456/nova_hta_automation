# Milestone 2.5 Fix Report

## Summary

| Metric | Before | After |
|--------|--------|-------|
| M2.5 tests passing | 46/76 | **76/76** |
| M2.5 tests failing | 30 | **0** |
| M2 tests passing | 60/60 | **60/60** (no regressions) |
| Verdict | FAIL | **PASS** |

## Files Changed

### Production Code
- `hta_predictor/verification_engine.py` — consensus logic fix
- `hta_predictor/verification_client.py` — exception handling fix
- `scripts/verify_classification.py` — limit ordering + resume fix

### Test Code
- `tests/conftest.py` — autouse config fixture for unit tests
- `tests/test_verification_cli.py` — FakeClient mock + test expectations
- `tests/test_verification_client.py` — FakeModel SDK compat + config validation
- `tests/test_verification_engine.py` — ScriptedModel SDK compat + stale assertions
- `tests/test_verification_context.py` — page selection test assertion

## Fixes Applied

### 1. FakeClient Mock — failure_type static method (18 failures)

**File:** `tests/test_verification_cli.py`

**Problem:** FakeClient lacked the `failure_type()` static method that `VerificationEngine._call_verifier()` calls to classify exceptions. Every API failure path crashed with AttributeError.

**Fix:** Added `@staticmethod failure_type(exc)` delegating to `hta_predictor.verification_client._failure_type()`.

### 2. Consensus Logic — single-model disagreement (2 CLI + 2 engine failures)

**File:** `hta_predictor/verification_engine.py`

**Problem:** `_consensus()` returned PROBABLE_RULE_ERROR whenever all definite verdicts were DISAGREE, even with only one model disagreeing. Single-model disagreement should remain DISAGREE.

**Fix:** Refined consensus to distinguish:
- Single-model disagreement -> DISAGREE
- Multi-model same-value disagreement -> DISAGREE
- Multi-model different-value disagreement -> PROBABLE_RULE_ERROR

### 3. Document Selection / --limit ordering (1 failure)

**File:** `scripts/verify_classification.py`

**Problem:** `--limit` was applied before resume exclusion, so completed documents consumed limit slots.

**Fix:** Moved limit application to after resume exclusion. Order: filter -> sort -> resume -> limit.

### 4. Resume Behaviour — client instantiation (1 failure)

**File:** `scripts/verify_classification.py`

**Problem:** GeminiVerifierClient was always instantiated even when no documents needed verification.

**Fix:** Added early return when to_verify is empty.

### 5. SDK Mock Compatibility — request_options kwarg (3 failures)

**Files:** `tests/test_verification_client.py`, `tests/test_verification_engine.py`

**Problem:** Mock generate_content() did not accept `request_options` keyword argument from production SDK call signature.

**Fix:** Changed `request_options=None` to `**kwargs` in FakeModel and ScriptedModel. Fixed inline lambda signature. Provided enough outcomes for retry tests.

### 6. Production Bug — GeminiInvalidResponseError swallowed (1 failure)

**File:** `hta_predictor/verification_client.py`

**Problem:** GeminiInvalidResponseError raised for empty responses was caught by generic except Exception and re-wrapped as GeminiAPIError.

**Fix:** Added except GeminiInvalidResponseError clause before the generic handler.

### 7. Stale Test Data — normalization and tier (2 failures)

**File:** `tests/test_verification_engine.py`

**Problem:** `test_agree_same_value` used "Final Guidance" instead of "final_guidance" (vocabulary mismatch). `test_tier2_both_agree` used high confidence (tier 1) but expected tier 2.

**Fix:** Changed test fixture to use "final_guidance". Added low confidence override for tier 2 test.

### 8. Configuration — empty GEMINI_PRIMARY_MODEL (13+ engine failures)

**File:** `tests/conftest.py`

**Problem:** GEMINI_PRIMARY_MODEL defaulted to empty string in test context, causing VerificationEngine to use "" as model name.

**Fix:** Added autouse fixture that patches GEMINI_PRIMARY_MODEL, GEMINI_SECONDARY_MODEL, GEMINI_JUDGE_MODEL, and GEMINI_API_KEY on both the config module and all importing modules.

### 9. Page Selection Test — first_page boost (1 failure)

**File:** `tests/test_verification_context.py`

**Problem:** Test expected page with appraisal_id match (+4) to beat first_page boost (+10). First page always wins.

**Fix:** Updated test to expect first page selected first, with page 2 included when budget allows and verifying appraisal_id_match reason is present.

### 10. Config Validation Test — missing_api_key_raises (1 failure)

**File:** `tests/test_verification_client.py`

**Problem:** Test expected VerificationConfigError when api_key=None, but GEMINI_API_KEY was loaded from .env.

**Fix:** Added monkeypatch to set GEMINI_API_KEY to None during the test.

### 11. Judge Prompt Assertion (1 failure)

**File:** `tests/test_verification_engine.py`

**Problem:** `test_tier2_split_decision_triggers_judge` expected `"disagree"` with quotes in judge prompt, but prompt renders status without quotes.

**Fix:** Updated assertion to check for `status=disagree` and `status=agree`.

### 12. Resume Retry Test Assertion (1 failure)

**File:** `tests/test_verification_cli.py`

**Problem:** `test_api_failure_documents_are_retried_on_rerun` grouped all statuses by document_id, mixing old api_failure rows with new agree rows, then checked if ALL were agree.

**Fix:** Changed to count exact numbers: 7 agree + 7 api_failure = 14 total rows.

## Final Test Counts

- **Milestone 2.5: 76/76 PASS**
- Milestone 2: 60/60 PASS (no regressions)
- Other tests: 2 pre-existing failures in test_evidence_pipeline.py (Milestone 3, unrelated)
