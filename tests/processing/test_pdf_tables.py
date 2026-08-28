"""Tests for layout-aware PDF table parsing and worksheet extraction.

Pure-function tests only: the source PDFs are not distributed with the repo,
so anything needing a real file is out of scope here.
"""
import pytest

from hta_predictor.pdf_tables import (
    parse_cell, _is_key_issue_grid, ICER_COL_RE, KEY_ISSUE_LABELS,
)
from hta_predictor.xlsx_sheets import SKIP_TITLES, _fmt


class TestCellParsing:
    def test_blank_cell_is_marked_blank_not_missing(self):
        """The whole point of layout-aware parsing: a blank keeps its column."""
        c = parse_cell("")
        assert c.blank is True and c.value is None and c.redacted is False

    def test_none_is_blank(self):
        assert parse_cell(None).blank is True

    def test_money(self):
        c = parse_cell("£16,337")
        assert c.value == 16337.0 and not c.blank

    def test_plain_number(self):
        assert parse_cell("0.043").value == 0.043

    def test_asterisk_redaction_is_not_blank(self):
        c = parse_cell("******")
        assert c.redacted is True and c.blank is False and c.value is None

    def test_apostrophe_redaction(self):
        assert parse_cell("''''''").redacted is True

    def test_dominant(self):
        assert parse_cell("Dominant").is_dominant is True

    def test_newlines_collapsed(self):
        assert parse_cell("Semaglutide\n2.4 mg").raw == "Semaglutide 2.4 mg"

    def test_prose_cell_has_no_value(self):
        c = parse_cell("Diet and physical activity")
        assert c.value is None and not c.redacted and not c.blank


class TestIcerColumnDetection:
    @pytest.mark.parametrize("header", [
        "ICER (£/QALY)", "icer", "Cost per QALY", "£/QALY",
        "Incremental cost-effectiveness ratio",
    ])
    def test_matches_icer_headers(self, header):
        assert ICER_COL_RE.search(header)

    @pytest.mark.parametrize("header", ["Total QALYs", "Incr. costs (£)", "Technologies"])
    def test_ignores_non_icer_headers(self, header):
        assert not ICER_COL_RE.search(header)


class TestKeyIssueGrid:
    def test_detects_pro_forma(self):
        grid = [["Report section", "2.2.3"],
                ["Description of issue and why", "The company focused..."]]
        assert _is_key_issue_grid(grid) is True

    def test_rejects_economic_table(self):
        grid = [["Technologies", "ICER (£/QALY)"], ["Semaglutide", "£16,337"]]
        assert _is_key_issue_grid(grid) is False

    def test_rejects_wide_grid(self):
        assert _is_key_issue_grid([["Report section", "a", "b"]]) is False

    def test_all_five_labels_recognised(self):
        samples = {
            "report_section": "Report section",
            "description_and_why_important": "Description of issue and why the ERG has identified it",
            "eag_alternative_approach": "What alternative approach has the ERG suggested?",
            "expected_effect_on_cost_effectiveness": "What is the expected effect on the cost-effectiveness estimates?",
            "additional_evidence_that_would_resolve": "What additional evidence or analyses might help",
        }
        for name, text in samples.items():
            assert KEY_ISSUE_LABELS[name].match(text), name


class TestWorksheetHelpers:
    @pytest.mark.parametrize("title", ["Sheet1", "Sheet", "Dropdowns", "lookup", "Lists"])
    def test_scratch_sheets_skipped(self, title):
        assert SKIP_TITLES.match(title)

    @pytest.mark.parametrize("title", ["Unit costs", "Summary", "Inputs and eligible population"])
    def test_content_sheets_kept(self, title):
        assert not SKIP_TITLES.match(title)

    def test_float_integers_render_without_decimal(self):
        assert _fmt(4.0) == "4"

    def test_none_renders_empty(self):
        assert _fmt(None) == ""
