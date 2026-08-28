"""Tests for evidence extraction utilities."""

from __future__ import annotations

import pytest

from hta_predictor.evidence_utils import (
    normalize_quote,
    find_quote_in_text,
    verify_quote,
    verify_quote_detailed,
    truncate_quote,
    extract_snippet_around,
    is_meaningful_quote,
)


class TestNormalizeQuote:
    def test_basic_normalization(self):
        text = "  Hello   world  \n\t  test  "
        assert normalize_quote(text) == "Hello world test"

    def test_unicode_cleaning(self):
        text = "Hello\u200bWorld\ufeffTest"
        assert normalize_quote(text) == "HelloWorldTest"

    def test_empty_string(self):
        assert normalize_quote("") == ""
        assert normalize_quote("   \n\t  ") == ""


class TestFindQuoteInText:
    def test_exact_match(self):
        quote = "Liraglutide is recommended"
        page = "Some text. Liraglutide is recommended for patients. More text."
        found, pos, match = find_quote_in_text(quote, page)
        assert found
        assert match == "Liraglutide is recommended"

    def test_fuzzy_match(self):
        quote = "Liraglutide is recommended as an option"
        page = "Liraglutide is recommended as an option for managing overweight and obesity"
        found, pos, match = find_quote_in_text(quote, page, min_ratio=0.8)
        assert found
        assert "recommended as an option" in match

    def test_no_match(self):
        quote = "This quote does not exist in the page"
        page = "Some completely different text here"
        found, pos, match = find_quote_in_text(quote, page, min_ratio=0.85)
        assert not found

    def test_short_quote_rejected(self):
        quote = "Hi"
        page = "Hi there"
        found, pos, match = find_quote_in_text(quote, page, min_ratio=0.85)
        assert not found  # Too short for reliable fuzzy matching


class TestVerifyQuote:
    def test_verified(self):
        quote = "Liraglutide is recommended"
        page = "Liraglutide is recommended as an option for managing overweight and obesity"
        verified, note = verify_quote(quote, page)
        assert verified
        assert "Verified" in note

    def test_not_verified(self):
        quote = "This quote is not in the page"
        page = "Completely different content"
        verified, note = verify_quote(quote, page)
        assert not verified


class TestVerifyQuoteDetailed:
    def test_exact_match_detail(self):
        quote = "Liraglutide is recommended"
        page = "Liraglutide is recommended as an option"
        result = verify_quote_detailed(quote, page)
        assert result.verified
        assert result.similarity_ratio == 1.0
        assert result.matched_text == "Liraglutide is recommended"

    def test_fuzzy_match_detail(self):
        quote = "Liraglutide recommended option"
        page = "Liraglutide is recommended as an option for patients"
        result = verify_quote_detailed(quote, page, min_ratio=0.7)
        assert result.verified
        assert result.similarity_ratio >= 0.7

    def test_short_quote_rejected_detail(self):
        quote = "Hi"
        page = "Hi there"
        result = verify_quote_detailed(quote, page)
        assert not result.verified
        assert "too short" in result.note.lower()


class TestTruncateQuote:
    def test_no_truncation_needed(self):
        quote = "Short quote"
        assert truncate_quote(quote, 500) == "Short quote"

    def test_truncation_at_word_boundary(self):
        quote = "This is a very long quote that should be truncated at a word boundary"
        result = truncate_quote(quote, 30)
        assert len(result) <= 33  # 30 + "..."
        assert result.endswith("...")
        assert not result.endswith("long ...")  # Should not cut mid-word if possible


class TestExtractSnippetAround:
    def test_basic_extraction(self):
        text = "A" * 100 + "TARGET" + "B" * 100
        pos = 100
        snippet = extract_snippet_around(text, pos, radius=10)
        assert "TARGET" in snippet
        assert len(snippet) <= 25  # radius*2 + some

    def test_edge_cases(self):
        text = "Hello world"
        # Position 0 includes first character + radius
        assert extract_snippet_around(text, 0, 5) == "Hello "
        # Position at 'd' in 'world' (index 10) includes 5 chars before
        assert extract_snippet_around(text, 10, 5) == " world"


class TestIsMeaningfulQuote:
    def test_meaningful_quote(self):
        quote = "Liraglutide is recommended as an option for managing overweight and obesity in adults"
        assert is_meaningful_quote(quote)

    def test_too_few_words(self):
        quote = "Liraglutide recommended"
        assert not is_meaningful_quote(quote, min_words=5)

    def test_too_few_chars(self):
        quote = "Short"
        assert not is_meaningful_quote(quote, min_chars=30)

    def test_low_alpha_ratio(self):
        quote = "123 456 789 !@# $%^"
        assert not is_meaningful_quote(quote)

    def test_mixed_content(self):
        quote = "The ICER is £11,293 per QALY gained"
        assert is_meaningful_quote(quote)