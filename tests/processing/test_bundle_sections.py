"""Tests for committee-papers bundle segmentation."""
from hta_predictor.bundle_sections import (
    segment, section_for_page, _classify_header, _header_lines, PRE_DECISION_STAGES,
)


def _bundle():
    """A miniature bundle: company submission, then ERG report."""
    pages = {}
    for p in range(1, 7):
        pages[p] = "CONFIDENTIAL\nCompany evidence submission for semaglutide\nbody text here"
    for p in range(7, 13):
        pages[p] = ("CONFIDENTIAL UNTIL PUBLISHED\n"
                    "Evidence Review Group Report commissioned by NIHR\nbody text")
    return pages


class TestHeaderClassification:
    def test_company_submission_header(self):
        assert _classify_header("Company evidence submission for semaglutide")[0] == \
            "company_submission_document_b"

    def test_erg_report_header(self):
        assert _classify_header("Evidence Review Group Report commissioned by")[0] == \
            "eag_erg_report"

    def test_phrase_inside_prose_is_rejected(self):
        """An interior page names other parts of the bundle in body text."""
        head = ("34 these or PDFs of the references. These were requested in "
                "clarification question A2.")
        assert _classify_header(head) is None

    def test_title_with_no_sentence_break_is_accepted(self):
        head = ("National Institute for Health and Care Excellence Centre for Health "
                "Technology Evaluation ERG report - factual accuracy check")
        assert _classify_header(head)[0] == "eag_erg_factual_accuracy_check"

    def test_unrecognised_header(self):
        assert _classify_header("Some entirely unrelated heading") is None


class TestHeaderLines:
    def test_takes_first_non_empty_lines(self):
        assert _header_lines("\n\nfirst\n\nsecond\nthird\nfourth", n=3) == "first second third"

    def test_handles_short_page(self):
        assert _header_lines("only line") == "only line"


class TestSegmentation:
    def test_splits_at_the_boundary(self):
        secs = segment(_bundle(), min_run=3)
        assert [s.document_type for s in secs] == [
            "company_submission_document_b", "eag_erg_report"]

    def test_page_ranges_are_contiguous_and_complete(self):
        secs = segment(_bundle(), min_run=3)
        assert secs[0].start_page == 1 and secs[-1].end_page == 12
        for a, b in zip(secs, secs[1:]):
            assert b.start_page == a.end_page + 1

    def test_asserter_follows_the_section(self):
        secs = segment(_bundle(), min_run=3)
        assert secs[0].asserted_by == "company"
        assert secs[1].asserted_by == "eag_erg"

    def test_short_runs_are_absorbed(self):
        pages = _bundle()
        pages[4] = "Technical engagement response from company\nbody"   # 1-page blip
        secs = segment(pages, min_run=3)
        assert "technical_engagement_response" not in [s.document_type for s in secs]

    def test_lookup_by_page(self):
        secs = segment(_bundle(), min_run=3)
        assert section_for_page(secs, 3).document_type == "company_submission_document_b"
        assert section_for_page(secs, 9).document_type == "eag_erg_report"
        assert section_for_page(secs, 99) is None

    def test_empty_bundle(self):
        assert segment({}) == []


class TestLeakageStages:
    def test_submission_stages_are_pre_decision(self):
        for s in ("scoping", "submission", "clarification", "eag_assessment",
                  "technical_engagement"):
            assert s in PRE_DECISION_STAGES

    def test_decision_stages_are_not_pre_decision(self):
        for s in ("acd_consultation", "fad_fdg", "final_publication"):
            assert s not in PRE_DECISION_STAGES

    def test_section_exposes_pre_decision_flag(self):
        secs = segment(_bundle(), min_run=3)
        assert all(s.is_pre_decision for s in secs)
