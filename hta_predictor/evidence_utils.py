"""Evidence extraction utilities: quote verification, text normalization, fuzzy matching."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass


def normalize_quote(text: str) -> str:
    """Normalize text for quote comparison.

    Removes extra whitespace, normalizes unicode, preserves case for matching.
    """
    # Replace various whitespace with single space
    text = re.sub(r"\s+", " ", text)
    # Remove zero-width chars
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return text.strip()


def find_quote_in_text(quote: str, page_text: str, min_ratio: float = 0.85) -> tuple[bool, int, str]:
    """Find a quote in page text using fuzzy matching.

    Args:
        quote: The quote to find
        page_text: The full page text to search in
        min_ratio: Minimum similarity ratio (0-1) to consider a match

    Returns:
        (found, start_position, matched_text)
    """
    if not quote or not page_text:
        return False, -1, ""

    norm_quote = normalize_quote(quote)
    norm_page = normalize_quote(page_text)

    # Reject very short quotes early (not meaningful for verification)
    if len(norm_quote) < 20:
        return False, -1, ""

    # Try exact substring first (fastest)
    if norm_quote in norm_page:
        pos = norm_page.index(norm_quote)
        return True, pos, norm_quote

    # Try fuzzy matching with sliding window
    quote_len = len(norm_quote)
    best_ratio = 0.0
    best_pos = -1
    best_match = ""

    step = max(1, quote_len // 10)
    for i in range(0, len(norm_page) - quote_len + 1, step):
        window = norm_page[i : i + quote_len]
        ratio = difflib.SequenceMatcher(None, norm_quote, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_pos = i
            best_match = window
            if ratio >= min_ratio:
                return True, best_pos, best_match

    return best_ratio >= min_ratio, best_pos if best_ratio >= min_ratio else -1, best_match


def verify_quote(quote: str, page_text: str, min_ratio: float = 0.85) -> tuple[bool, str | None]:
    """Verify that a quote exists in the page text.

    Returns:
        (is_verified, verification_note)
    """
    found, pos, match = find_quote_in_text(quote, page_text, min_ratio)
    if found:
        return True, f"Verified at position {pos} (similarity: {difflib.SequenceMatcher(None, normalize_quote(quote), match).ratio():.2f})"
    else:
        return False, f"Quote not found in page text (best similarity: {best_ratio if 'best_ratio' in locals() else 0:.2f})"


@dataclass
class QuoteVerificationResult:
    verified: bool
    match_position: int
    matched_text: str
    similarity_ratio: float
    note: str


def verify_quote_detailed(quote: str, page_text: str, min_ratio: float = 0.85) -> QuoteVerificationResult:
    """Detailed quote verification with full result info."""
    norm_quote = normalize_quote(quote)
    norm_page = normalize_quote(page_text)

    # Reject very short quotes early (not meaningful for verification)
    if len(norm_quote) < 20:
        return QuoteVerificationResult(
            verified=False,
            match_position=-1,
            matched_text="",
            similarity_ratio=0.0,
            note="Quote too short for reliable verification",
        )

    if norm_quote in norm_page:
        pos = norm_page.index(norm_quote)
        return QuoteVerificationResult(
            verified=True,
            match_position=pos,
            matched_text=norm_quote,
            similarity_ratio=1.0,
            note="Exact match found",
        )

    quote_len = len(norm_quote)
    best_ratio = 0.0
    best_pos = -1
    best_match = ""

    step = max(1, quote_len // 10)
    for i in range(0, len(norm_page) - quote_len + 1, step):
        window = norm_page[i : i + quote_len]
        ratio = difflib.SequenceMatcher(None, norm_quote, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_pos = i
            best_match = window

    verified = best_ratio >= min_ratio
    return QuoteVerificationResult(
        verified=verified,
        match_position=best_pos if verified else -1,
        matched_text=best_match,
        similarity_ratio=best_ratio,
        note="Fuzzy match" if verified else f"Best similarity {best_ratio:.2f} below threshold {min_ratio}",
    )


def truncate_quote(quote: str, max_length: int = 500) -> str:
    """Truncate quote to max length, preserving word boundaries."""
    if len(quote) <= max_length:
        return quote
    truncated = quote[:max_length]
    # Find last space to avoid cutting words
    last_space = truncated.rfind(" ")
    if last_space > max_length * 0.8:
        truncated = truncated[:last_space]
    return truncated + "..."


def extract_snippet_around(text: str, position: int, radius: int = 200) -> str:
    """Extract a snippet of text around a given position."""
    start = max(0, position - radius)
    end = min(len(text), position + radius + 1)  # Include character at position
    return text[start:end]


def is_meaningful_quote(quote: str, min_words: int = 5, min_chars: int = 30) -> bool:
    """Check if a quote is meaningful (not just headers, numbers, etc.)."""
    norm = normalize_quote(quote)
    words = norm.split()
    if len(words) < min_words:
        return False
    if len(norm) < min_chars:
        return False
    # Filter out quotes that are mostly numbers/punctuation
    alpha_ratio = sum(1 for c in norm if c.isalpha()) / len(norm)
    if alpha_ratio < 0.3:
        return False
    return True