"""Tests for economic-table recovery and key-issue parsing."""
from hta_predictor.table_blocks import extract_table_blocks, parse_cell
from hta_predictor.key_issues import parse_key_issues

ICER_TABLE = """Table 3 Subgroup results for semaglutide 2.4 mg versus liraglutide 3.0mg (list price)
Technologies
Total
costs (£)
Total
QALYs
Incr.
costs (£)
Incr.
QALYs
ICER
(£/QALY)
Diet and
physical
activity
£19,780
14.311
Liraglutide 3.0
mg
£20,867
14.401
£1,087
0.090
£12,077
Semaglutide
2.4 mg
******
14.444
****
0.043
********
Key: ICER, incremental cost-effectiveness ratio
"""


class TestCellParsing:
    def test_money_cell(self):
        c = parse_cell("£21,573")
        assert c.value == 21573.0 and c.currency == "GBP" and not c.redacted

    def test_plain_number(self):
        assert parse_cell("17.288").value == 17.288

    def test_asterisk_redaction(self):
        c = parse_cell("******")
        assert c.redacted is True and c.value is None

    def test_apostrophe_redaction(self):
        c = parse_cell("''''''''")
        assert c.redacted is True and c.value is None

    def test_dominant(self):
        assert parse_cell("Dominant").is_dominant is True


class TestTableRecovery:
    def test_recovers_a_block(self):
        blocks = extract_table_blocks(ICER_TABLE, 243)
        assert len(blocks) == 1

    def test_headers_merge_wrapped_columns(self):
        b = extract_table_blocks(ICER_TABLE, 243)[0]
        assert "Total costs (£)" in b.headers
        assert "ICER (£/QALY)" in b.headers

    def test_price_basis_from_caption(self):
        assert extract_table_blocks(ICER_TABLE, 243)[0].price_basis == "list_price"

    def test_first_row_label_not_swallowed_into_headers(self):
        b = extract_table_blocks(ICER_TABLE, 243)[0]
        assert b.rows[0].label == "Diet and physical activity"

    def test_reported_icer_recovered(self):
        b = extract_table_blocks(ICER_TABLE, 243)[0]
        row = next(r for r in b.rows if r.label.startswith("Liraglutide"))
        assert row.cells[b.icer_column - 1].value == 12077.0

    def test_redacted_icer_kept_not_dropped(self):
        b = extract_table_blocks(ICER_TABLE, 243)[0]
        row = next(r for r in b.rows if r.label.startswith("Semaglutide"))
        cell = row.cells[b.icer_column - 1]
        assert cell.redacted is True and cell.value is None

    def test_page_number_recorded(self):
        assert extract_table_blocks(ICER_TABLE, 243)[0].page == 243

    def test_no_block_without_icer_column(self):
        assert extract_table_blocks("Some prose about cost effectiveness.\n", 1) == []


KEY_ISSUE_DOC = [{
    "page_number": 12,
    "text": """1.3 The decision problem: summary of the ERG's key issues

Issue 1 Decision problem target population
Report section
2.2.3 and 2.3
Description of
issue and why the
ERG has identified
it as important
The company focused on a sub-population of the NICE scope.
What alternative
approach has the
ERG suggested?
To include a scenario analysis for this subgroup.
What is the
expected effect on
the cost-
effectiveness
estimates?
We expect a large effect on the estimates.
What additional
evidence or
analyses might
help to resolve this
key issue?
Provision of an illustrative scenario analysis.
""",
}]


class TestKeyIssues:
    def test_parses_one_issue(self):
        assert len(parse_key_issues(KEY_ISSUE_DOC)) == 1

    def test_number_and_title(self):
        i = parse_key_issues(KEY_ISSUE_DOC)[0]
        assert i.issue_number == 1
        assert i.issue_title == "Decision problem target population"

    def test_all_template_fields_populated(self):
        i = parse_key_issues(KEY_ISSUE_DOC)[0]
        assert i.report_section == "2.2.3 and 2.3"
        assert "sub-population" in i.description_and_why_important
        assert "scenario analysis" in i.eag_alternative_approach
        assert "large effect" in i.expected_effect_on_cost_effectiveness
        assert "illustrative" in i.additional_evidence_that_would_resolve

    def test_magnitude_inferred(self):
        assert parse_key_issues(KEY_ISSUE_DOC)[0].icer_impact_magnitude == "large"

    def test_domain_from_nearest_heading(self):
        assert parse_key_issues(KEY_ISSUE_DOC)[0].domain == "decision_problem"

    def test_start_page_recorded(self):
        assert parse_key_issues(KEY_ISSUE_DOC)[0].page == 12

    def test_no_issues_in_plain_prose(self):
        assert parse_key_issues([{"page_number": 1, "text": "No issues here."}]) == []
