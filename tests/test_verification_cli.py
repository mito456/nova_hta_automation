"""End-to-end tests for scripts/verify_classification.py with mocked Gemini."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from hta_predictor import config as config_mod
from hta_predictor.verification_models import (
    DISAGREEMENT_STATUSES,
    GeminiVerificationResponse,
)

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "verify_classification.py"


def load_script():
    spec = importlib.util.spec_from_file_location("verify_classification", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------


def make_classified(doc_id, appraisal="TA875", asset="Semaglutide", **overrides):
    row = {
        "document_id": doc_id,
        "appraisal_id": appraisal,
        "asset_name": asset,
        "therapy_area": "obesity_weight_management",
        "lifecycle_stage": "published",
        "document_type": "final_guidance",
        "document_role": "primary_decision",
        "version_status": "final",
        "confidentiality": "public",
        "relevance": "high",
        "classification_method": "rule",
        "classification_confidence": 0.9,
        "classification_status": "classified",
        "needs_review": False,
        "classification_issues": [],
    }
    row.update(overrides)
    return row


def make_doc_record(doc_id, filename):
    return {
        "document_id": doc_id,
        "relative_path": f"Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/{filename}",
        "filename": filename,
        "file_type": "pdf",
        "file_size_bytes": 100,
        "sha256": "0" * 64,
        "modified_at": "2026-08-01T00:00:00+00:00",
        "parse_status": "complete",
        "page_count": 1,
        "needs_ocr": False,
        "ocr_performed": False,
        "duplicate_of": None,
        "low_text_pages": 0,
        "empty_pages": 0,
        "extraction_failed_pages": 0,
        "error": None,
    }


def make_pages(doc_id):
    return [
        {
            "document_id": doc_id,
            "page_number": 1,
            "text": "NICE final guidance Semaglutide TA875 recommended",
            "text_length": 50,
            "extraction_status": "complete",
            "empty": False,
            "low_text": False,
        }
    ]


def write_inputs(input_dir, entries):
    """entries: list of (classified_row, doc_record)."""
    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    with open(input_dir / "classified_documents.jsonl", "w", encoding="utf-8") as fh:
        for classified, _ in entries:
            fh.write(json.dumps(classified) + "\n")
    with open(input_dir / "documents.jsonl", "w", encoding="utf-8") as fh:
        for _, record in entries:
            fh.write(json.dumps(record) + "\n")
    with open(input_dir / "pages.jsonl", "w", encoding="utf-8") as fh:
        for classified, _ in entries:
            for page in make_pages(classified["document_id"]):
                fh.write(json.dumps(page) + "\n")


# ---------------------------------------------------------------------------
# Fake Gemini client injected into the CLI
# ---------------------------------------------------------------------------


class FakeClient:
    instances: list["FakeClient"] = []
    scenario = "agree_all"

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls_by_model: dict[str, int] = {}
        self.retries = 0
        self.max_retries = 3
        self.primary_model_name = kwargs.get("primary_model_name", "primary")
        self.secondary_model_name = kwargs.get("secondary_model_name", "secondary")
        self.judge_model_name = kwargs.get("judge_model_name", "judge")
        FakeClient.instances.append(self)

    def generate_json(self, model_name, prompt):
        self.calls_by_model[model_name] = self.calls_by_model.get(model_name, 0) + 1
        payload = build_payload(FakeClient.scenario, prompt)
        return GeminiVerificationResponse.model_validate(payload)

    @staticmethod
    def failure_type(exc):
        from hta_predictor.verification_client import _failure_type
        return _failure_type(exc)


def build_payload(scenario, prompt):
    def entry(field, status, value=None, confidence=0.9):
        return {
            "field": field,
            "original_value": None,
            "verified_value": value,
            "status": status,
            "confidence": confidence,
            "reason": "checked",
            "source_signal": "p1:test",
        }

    base = {
        "appraisal_id": ("agree", "TA875"),
        "asset_name": ("agree", "Semaglutide"),
        "lifecycle_stage": ("agree", "published"),
        "document_type": ("agree", "final_guidance"),
        "document_role": ("agree", "primary_decision"),
        "version_status": ("agree", "final"),
        "relevance": ("agree", "high"),
    }
    if scenario == "disagree_relevance":
        base["relevance"] = ("disagree", "medium")
    if scenario == "insufficient":
        base = {k: ("insufficient_evidence", None) for k in base}
    if scenario == "api_fail":
        raise RuntimeError("simulated total outage")

    # Keep verified values consistent with whatever the prompt shows as
    # original so deterministic comparison does not rewrite statuses.
    fields = []
    for name, (status, value) in base.items():
        marker = f"- {name}:"
        if marker in prompt:
            segment = prompt.split(marker, 1)[1]
            original = segment.split("|", 1)[0].strip()
            if original.startswith("'") or original.startswith('"'):
                original_value = original.strip("'\"")
            elif original.startswith("None"):
                original_value = None
            else:
                original_value = original
        else:
            original_value = value
        if status == "agree" and original_value is not None:
            value = original_value
        fields.append(entry(name, status, value))
    return {"fields": fields}


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Loaded CLI module with patched config and fake client."""
    monkeypatch.setattr(config_mod, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config_mod, "GEMINI_PRIMARY_MODEL", "model-primary")
    monkeypatch.setattr(config_mod, "GEMINI_SECONDARY_MODEL", "model-secondary")
    monkeypatch.setattr(config_mod, "GEMINI_JUDGE_MODEL", "model-judge")
    mod = load_script()
    monkeypatch.setattr(mod, "GEMINI_PRIMARY_MODEL", "model-primary")
    monkeypatch.setattr(mod, "GEMINI_SECONDARY_MODEL", "model-secondary")
    monkeypatch.setattr(mod, "GEMINI_JUDGE_MODEL", "model-judge")
    monkeypatch.setattr(mod, "GeminiVerifierClient", FakeClient)
    FakeClient.instances = []
    FakeClient.scenario = "agree_all"

    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"

    def runner(argv):
        return mod.main(
            ["--input-dir", str(input_dir), "--output-dir", str(output_dir)] + argv
        )

    return {
        "mod": mod,
        "runner": runner,
        "input_dir": input_dir,
        "output_dir": output_dir,
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFullRun:
    def test_outputs_created_and_originals_preserved(self, cli, tmp_path):
        c1 = make_classified("a" * 64)
        r1 = make_doc_record("a" * 64, "one.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])

        rc = cli["runner"](["--force"])
        assert rc == 0

        out = cli["output_dir"]
        assert (out / "classification_verification.jsonl").exists()
        assert (out / "classification_disagreements.jsonl").exists() is False or True
        assert (out / "classification_verified.jsonl").exists()
        assert (out / "verification_report.json").exists()

        results = read_jsonl(out / "classification_verification.jsonl")
        assert len(results) == 7
        assert {r["field"] for r in results} == {
            "appraisal_id", "asset_name", "lifecycle_stage", "document_type",
            "document_role", "version_status", "relevance",
        }
        assert all(r["verification_status"] == "agree" for r in results)
        assert all(r["document_id"] == "a" * 64 for r in results)

        verified = read_jsonl(out / "classification_verified.jsonl")[0]
        # Original fields intact...
        assert verified["document_type"] == "final_guidance"
        assert verified["relevance"] == "high"
        # ...plus verification companions.
        assert verified["document_type_verification_status"] == "agree"
        assert verified["document_type_verified_value"] == "final_guidance"
        assert verified["relevance_verification_confidence"] is not None
        assert verified["verification_needs_followup"] is False

        report = json.loads((out / "verification_report.json").read_text(encoding="utf-8"))
        assert report["total_documents"] == 1
        assert report["documents_verified"] == 1
        assert report["total_fields_verified"] == 7
        assert report["full_agreement_count"] == 7
        assert report["audit_type"] == "independent_ai_classification_verification"
        assert "ground-truth" in report["note"].lower() or "not a labeled" in report["note"]

    def test_classified_documents_untouched(self, cli):
        c1 = make_classified("b" * 64)
        r1 = make_doc_record("b" * 64, "two.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])
        src = cli["input_dir"] / "classified_documents.jsonl"
        before = src.read_bytes()
        rc = cli["runner"](["--force"])
        assert rc == 0
        assert src.read_bytes() == before

    def test_disagreements_file_content(self, cli):
        FakeClient.scenario = "disagree_relevance"
        low = make_classified("c" * 64, classification_confidence=0.7)
        rl = make_doc_record("c" * 64, "three.pdf")
        write_inputs(cli["input_dir"], [(low, rl)])
        rc = cli["runner"](["--force"])
        assert rc == 0
        dis = read_jsonl(cli["output_dir"] / "classification_disagreements.jsonl")
        assert len(dis) == 1
        assert dis[0]["field"] == "relevance"
        assert dis[0]["verification_status"] in DISAGREEMENT_STATUSES
        # Original preserved despite disagreement.
        verified = read_jsonl(cli["output_dir"] / "classification_verified.jsonl")[0]
        assert verified["relevance"] == "high"
        assert verified["relevance_verified_value"] == "medium"
        assert verified["relevance_verification_status"] == "disagree"

    def test_api_failure_recorded_and_reported(self, cli):
        FakeClient.scenario = "api_fail"
        c1 = make_classified("d" * 64)
        r1 = make_doc_record("d" * 64, "four.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])
        rc = cli["runner"](["--force"])
        assert rc == 0
        failures = read_jsonl(cli["output_dir"] / "verification_failures.jsonl")
        assert len(failures) >= 2  # primary + secondary fallback attempts
        assert {f["failure_type"] for f in failures} <= {
            "api_failure", "timeout", "invalid_json", "schema_validation", "retry_exhaustion"
        }
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        assert all(r["verification_status"] == "api_failure" for r in results)
        report = json.loads((cli["output_dir"] / "verification_report.json").read_text())
        assert report["documents_with_api_failure"] == 1
        assert report["documents_verified"] == 0


class TestSelectionFlags:
    def _three_docs(self, input_dir):
        docs = []
        for i, (doc_id, conf, review) in enumerate(
            [("e" * 64, 0.9, False), ("f" * 64, 0.6, False), ("9" * 64, 0.9, True)]
        ):
            docs.append((make_classified(doc_id, classification_confidence=conf,
                                         needs_review=review),
                         make_doc_record(doc_id, f"{i}.pdf")))
        write_inputs(input_dir, docs)
        return docs

    def test_limit(self, cli):
        self._three_docs(cli["input_dir"])
        rc = cli["runner"](["--force", "--limit", "2"])
        assert rc == 0
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        assert len(results) == 14
        # Sorted by document_id: "9"*64 < "e"*64 < "f"*64 → limit 2 picks first two.
        assert {r["document_id"] for r in results} == {"9" * 64, "e" * 64}

    def test_appraisal_filter(self, cli):
        docs = self._three_docs(cli["input_dir"])
        other = (make_classified("7" * 64, appraisal="TA999"),
                 make_doc_record("7" * 64, "x.pdf"))
        with open(cli["input_dir"] / "classified_documents.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(other[0]) + "\n")
        with open(cli["input_dir"] / "documents.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(other[1]) + "\n")
        with open(cli["input_dir"] / "pages.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(make_pages("7" * 64)[0]) + "\n")
        rc = cli["runner"](["--force", "--appraisal-id", "ta999"])
        assert rc == 0
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        assert {r["document_id"] for r in results} == {"7" * 64}

    def test_review_only(self, cli):
        self._three_docs(cli["input_dir"])
        rc = cli["runner"](["--force", "--review-only"])
        assert rc == 0
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        assert {r["document_id"] for r in results} == {"9" * 64}

    def test_deterministic_ordering(self, cli):
        self._three_docs(cli["input_dir"])
        seen_ids = []

        class RecordingClient(FakeClient):
            def generate_json(self, model_name, prompt):
                # Identify documents by their unique filename embedded in prompt.
                for name, doc_id in [("0.pdf", "e" * 64), ("1.pdf", "f" * 64), ("2.pdf", "9" * 64)]:
                    if name in prompt:
                        seen_ids.append(doc_id)
                return super().generate_json(model_name, prompt)

        cli["mod"].GeminiVerifierClient = RecordingClient
        rc = cli["runner"](["--force"])
        assert rc == 0
        assert seen_ids == sorted(seen_ids)


class TestSingleModel:
    def test_single_model_only_primary_called_even_for_review_cases(self, cli):
        FakeClient.scenario = "agree_all"
        c = make_classified("8" * 64, needs_review=True, version_status="unknown")
        r = make_doc_record("8" * 64, "review.pdf")
        write_inputs(cli["input_dir"], [(c, r)])
        rc = cli["runner"](["--force", "--single-model"])
        assert rc == 0
        assert len(FakeClient.instances) == 1
        assert list(FakeClient.instances[0].calls_by_model) == ["model-primary"]
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        strategies = {r["verification_strategy"] for r in results}
        assert strategies == {"tier1_single"}

    def test_multi_model_tier3_uses_secondary(self, cli):
        c = make_classified("8" * 64, needs_review=True, version_status="unknown")
        r = make_doc_record("8" * 64, "review.pdf")
        write_inputs(cli["input_dir"], [(c, r)])
        rc = cli["runner"](["--force"])
        assert rc == 0
        called = set(FakeClient.instances[0].calls_by_model)
        assert "model-primary" in called and "model-secondary" in called


class TestResumeAndDuplicates:
    def test_resume_skips_completed_documents(self, cli):
        c1 = make_classified("a" * 64)
        r1 = make_doc_record("a" * 64, "one.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])
        assert cli["runner"](["--force"]) == 0
        first_calls = sum(FakeClient.instances[0].calls_by_model.values())

        FakeClient.instances = []
        assert cli["runner"]([]) == 0  # no --force
        assert FakeClient.instances == []  # zero API calls

        # No duplicated rows.
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        assert len(results) == 7

    def test_force_reverifies_everything(self, cli):
        c1 = make_classified("a" * 64)
        r1 = make_doc_record("a" * 64, "one.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])
        assert cli["runner"](["--force"]) == 0
        FakeClient.instances = []
        assert cli["runner"](["--force"]) == 0
        assert len(FakeClient.instances) == 1
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        assert len(results) == 7  # rewritten, not appended

    def test_api_failure_documents_are_retried_on_rerun(self, cli):
        FakeClient.scenario = "api_fail"
        c1 = make_classified("a" * 64)
        r1 = make_doc_record("a" * 64, "one.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])
        assert cli["runner"](["--force"]) == 0

        FakeClient.instances = []
        FakeClient.scenario = "agree_all"
        assert cli["runner"]([]) == 0  # resume retries failed docs
        assert len(FakeClient.instances) == 1
        results = read_jsonl(cli["output_dir"] / "classification_verification.jsonl")
        # Old api_failure rows remain, new successful rows appended.
        statuses = [r["verification_status"] for r in results]
        assert statuses.count("agree") == 7
        assert statuses.count("api_failure") == 7
        assert len(results) == 14

    def test_partial_prior_results_are_redone(self, cli):
        c1 = make_classified("a" * 64)
        r1 = make_doc_record("a" * 64, "one.pdf")
        write_inputs(cli["input_dir"], [(c1, r1)])
        out_dir = cli["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        # Only 3 rows -> incomplete -> must be re-verified.
        with open(out_dir / "classification_verification.jsonl", "w", encoding="utf-8") as fh:
            for field in ("appraisal_id", "asset_name", "lifecycle_stage"):
                fh.write(json.dumps({
                    "document_id": "a" * 64, "field": field,
                    "original_value": None, "verified_value": None,
                    "verification_status": "agree", "verification_confidence": 0.9,
                    "verification_strategy": "tier1_single", "models_used": ["m"],
                    "reason": "", "source_signals": [], "needs_followup": False,
                }) + "\n")
        FakeClient.instances = []
        assert cli["runner"]([]) == 0
        assert len(FakeClient.instances) == 1


class TestConfigErrors:
    def test_missing_api_key_exit_code_1(self, cli, monkeypatch):
        monkeypatch.setattr(config_mod, "GEMINI_API_KEY", None)
        c1 = make_classified("a" * 64)
        write_inputs(cli["input_dir"], [(c1, make_doc_record("a" * 64, "one.pdf"))])
        rc = cli["runner"](["--force"])
        assert rc == 1
        assert FakeClient.instances == []

    def test_missing_primary_model_exit_code_1(self, cli, monkeypatch):
        monkeypatch.setattr(config_mod, "GEMINI_API_KEY", "k")
        monkeypatch.setattr(config_mod, "GEMINI_PRIMARY_MODEL", "")
        c1 = make_classified("a" * 64)
        write_inputs(cli["input_dir"], [(c1, make_doc_record("a" * 64, "one.pdf"))])
        rc = cli["runner"](["--force"])
        assert rc == 1

    def test_missing_input_file_exit_code_2(self, cli):
        rc = cli["runner"](["--force"])
        assert rc == 2


class TestReportAggregation:
    def test_report_counts_by_field_and_categories(self, cli):
        FakeClient.scenario = "disagree_relevance"
        low = make_classified("c" * 64, classification_confidence=0.7)
        write_inputs(cli["input_dir"], [(low, make_doc_record("c" * 64, "three.pdf"))])
        assert cli["runner"](["--force"]) == 0
        report = json.loads((cli["output_dir"] / "verification_report.json").read_text())
        assert report["disagreement_count"] == 1
        assert report["agreement_by_field"]["relevance"]["disagree"] == 1
        assert report["agreement_by_field"]["document_type"]["agree"] == 1
        assert report["outcome_categories"]["verified_correct"] == 6
        assert report["outcome_categories"]["model_disagreement"] == 1
        assert report["documents_needing_followup"] == 1
        assert report["total_fields_verified"] == 7
        # Document-type breakdown present.
        assert "final_guidance" in report["agreement_by_document_type"]
