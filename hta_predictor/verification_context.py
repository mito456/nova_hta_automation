"""Deterministic verification context selection for Milestone 2.5.

Builds a compact, reproducible source context from documents.jsonl +
pages.jsonl + the existing classification. The whole document is never sent;
pages are chosen by a deterministic priority strategy:

1. First meaningful page
2. Pages containing title / heading information
3. Pages containing NICE / appraisal identifiers
4. Pages containing recommendation or document-type signals
5. Additional pages (highest remaining score) if still under budget

Selection is fully deterministic: stable keyword scores, ties broken by page
number ascending.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .config import VERIFICATION_MAX_CHARS_PER_PAGE, VERIFICATION_MAX_PAGES
from .verification_models import CONTROLLED_VOCABULARIES, VERIFIED_FIELDS

APPRAISAL_ID_RE = re.compile(r"\b(?:TA|HTG|ID|GID-TA|TSID)\s?-?\d+\b", re.IGNORECASE)

# Priority 2: title / heading signals.
TITLE_KEYWORDS = (
    "title",
    "guidance",
    "scope",
    "consultation",
    "draft",
    "final",
    "overview",
    "information for the public",
    "information to the public",
    "committee papers",
    "project information",
    "company evidence",
)

# Priority 3: identifier signals (regex based).
IDENTIFIER_PATTERNS = (
    APPRAISAL_ID_RE,
    re.compile(r"\bNICE\b", re.IGNORECASE),
    re.compile(r"national institute for health", re.IGNORECASE),
    re.compile(r"highly specialised technologies", re.IGNORECASE),
)

# Priority 4: recommendation / document-type signals.
TYPE_SIGNAL_KEYWORDS = (
    "recommend",
    "recommendation",
    "the committee",
    "appraisal committee",
    "stakeholder",
    "evidence review",
    "company submission",
    "cost effectiveness",
    "cost-effectiveness",
    "icer",
    "qaly",
    "equality impact",
    "resource impact",
    "implementation",
    "declaration of interest",
    "invitation to participate",
    "market authorisation",
    "marketing authorisation",
    "clinical trial",
    "systematic review",
)


@dataclass
class SelectedPage:
    """One page selected into the verification context."""

    page_number: int
    text: str  # truncated
    selection_reasons: list[str] = field(default_factory=list)
    score: float = 0.0


@dataclass
class VerificationContext:
    """Compact source context handed to the verifier models."""

    document_id: str
    relative_path: str
    filename: str
    file_type: str
    page_count: int
    classified: dict
    pages: list[SelectedPage] = field(default_factory=list)
    source_signals: list[str] = field(default_factory=list)
    has_source_text: bool = False

    def fields_to_verify(self) -> list[str]:
        """Fields applicable to this document, in canonical order."""
        return list(VERIFIED_FIELDS)


def _normalise(value: Optional[str]) -> str:
    return (value or "").strip().lower()


def _score_page(
    text: str,
    appraisal_id: Optional[str],
    asset_name: Optional[str],
) -> tuple[float, list[str]]:
    """Score one page and return (score, reasons). Deterministic."""
    score = 0.0
    reasons: list[str] = []
    lowered = text.lower()

    # Priority 2: title/heading information.
    title_hits = sum(1 for kw in TITLE_KEYWORDS if kw in lowered)
    if title_hits:
        score += min(title_hits, 3) * 1.0
        reasons.append("title_or_heading")

    # Priority 3: NICE / appraisal identifiers.
    id_hits = 0
    for pattern in IDENTIFIER_PATTERNS:
        if pattern.search(text):
            id_hits += 1
    if appraisal_id:
        if re.search(re.escape(appraisal_id), text, re.IGNORECASE):
            score += 4.0
            reasons.append("appraisal_id_match")
            id_hits += 1
    if asset_name and _normalise(asset_name) in lowered:
        score += 3.0
        reasons.append("asset_name_match")
        id_hits += 1
    if id_hits:
        score += min(id_hits, 2) * 0.5

    # Priority 4: recommendation / document-type signals.
    type_hits = sum(1 for kw in TYPE_SIGNAL_KEYWORDS if kw in lowered)
    if type_hits:
        score += min(type_hits, 5) * 0.6
        reasons.append("type_signal")

    return score, reasons


def select_pages_for_verification(
    pages: list[dict],
    appraisal_id: Optional[str] = None,
    asset_name: Optional[str] = None,
    max_pages: int = VERIFICATION_MAX_PAGES,
    max_chars_per_page: int = VERIFICATION_MAX_CHARS_PER_PAGE,
) -> list[SelectedPage]:
    """Deterministically pick the most informative pages.

    ``pages`` is a list of page dicts (document_id, page_number, text, ...).
    """
    meaningful: list[tuple[int, dict]] = []
    for page in pages:
        text = page.get("text") or ""
        if text.strip():
            meaningful.append((int(page.get("page_number", 0)), page))
    meaningful.sort(key=lambda x: x[0])

    if not meaningful:
        return []

    scored: list[tuple[float, int, list[str], dict]] = []
    first_page_number = meaningful[0][0]
    for number, page in meaningful:
        text = page.get("text") or ""
        score, reasons = _score_page(text, appraisal_id, asset_name)
        if number == first_page_number:
            score += 10.0
            reasons.insert(0, "first_meaningful_page")
        scored.append((score, number, reasons, page))

    # Deterministic order: score desc, then page number asc.
    scored.sort(key=lambda item: (-item[0], item[1]))

    selected = scored[:max_pages]
    selected.sort(key=lambda item: item[1])  # restore reading order

    out: list[SelectedPage] = []
    for score, number, reasons, page in selected:
        text = (page.get("text") or "").strip()
        if len(text) > max_chars_per_page:
            text = text[:max_chars_per_page].rstrip() + " …"
        out.append(
            SelectedPage(
                page_number=number,
                text=text,
                selection_reasons=reasons,
                score=round(score, 2),
            )
        )
    return out


def build_verification_context(
    doc_record: dict,
    classified: dict,
    pages: list[dict],
    max_pages: int = VERIFICATION_MAX_PAGES,
    max_chars_per_page: int = VERIFICATION_MAX_CHARS_PER_PAGE,
) -> VerificationContext:
    """Assemble the full verification context for one document.

    Args:
        doc_record: row from documents.jsonl.
        classified: row from classified_documents.jsonl.
        pages: all page rows for this document from pages.jsonl.
    """
    appraisal_id = classified.get("appraisal_id")
    asset_name = classified.get("asset_name")
    selected = select_pages_for_verification(
        pages,
        appraisal_id=appraisal_id,
        asset_name=asset_name,
        max_pages=max_pages,
        max_chars_per_page=max_chars_per_page,
    )

    source_signals: list[str] = []
    for page in selected:
        source_signals.extend(f"p{page.page_number}:{reason}" for reason in page.selection_reasons)

    return VerificationContext(
        document_id=classified.get("document_id") or doc_record.get("document_id", ""),
        relative_path=doc_record.get("relative_path", ""),
        filename=doc_record.get("filename", ""),
        file_type=doc_record.get("file_type", ""),
        page_count=int(doc_record.get("page_count", 0) or 0),
        classified=classified,
        pages=selected,
        source_signals=source_signals,
        has_source_text=bool(selected),
    )


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------

AUDIT_INSTRUCTIONS = """You are independently auditing an existing automatic classification of a NICE document.

Rules:
- Do not assume the original classification is correct.
- Use only the supplied source context. Do not use external knowledge.
- Do not infer unsupported appraisal IDs or asset names; only return values explicitly present in the context.
- If the evidence is insufficient, set status to "insufficient_evidence".
- If the original classification cannot be verified, do not force agreement; use "uncertain".
- Evaluate each field independently.
- For lifecycle_stage, document_type, document_role, version_status and relevance you MUST choose verified_value from the allowed vocabulary given per field (or null with status "not_applicable").
- status must be one of: agree, disagree, uncertain, insufficient_evidence, not_applicable.
- Explain disagreements in one short sentence and cite the source signal (page number).
Keep answers compact."""


def render_context_block(context: VerificationContext) -> str:
    """Render the deterministic source context as prompt text."""
    lines = [
        "SOURCE METADATA:",
        f"- relative_path: {context.relative_path}",
        f"- filename: {context.filename}",
        f"- file_type: {context.file_type}",
        f"- page_count: {context.page_count}",
    ]
    lines.append("SELECTED SOURCE PAGES:")
    if not context.pages:
        lines.append("(no extractable text available for this document)")
    for page in context.pages:
        lines.append(f"--- PAGE {page.page_number} ---")
        lines.append(page.text)
    return "\n".join(lines)


def render_fields_block(context: VerificationContext) -> str:
    """Render original values plus controlled vocabularies."""
    classified = context.classified
    lines = ["FIELDS TO VERIFY (original value -> allowed vocabulary):"]
    for name in VERIFIED_FIELDS:
        original = classified.get(name)
        vocab = CONTROLLED_VOCABULARIES.get(name)
        if vocab:
            lines.append(f"- {name}: {original!r} | allowed: {', '.join(vocab)}")
        else:
            lines.append(
                f"- {name}: {original!r} | allowed: only values explicitly supported by the supplied context"
            )
    return "\n".join(lines)


def build_verification_prompt(context: VerificationContext) -> str:
    """Build the independent-audit prompt for primary/secondary verifiers."""
    parts = [
        AUDIT_INSTRUCTIONS,
        "",
        render_context_block(context),
        "",
        render_fields_block(context),
        "",
        'Respond with JSON only: {"fields": [{"field": "<name>", '
        '"original_value": <as shown>, "verified_value": <string|null>, '
        '"status": "<agree|disagree|uncertain|insufficient_evidence|not_applicable>", '
        '"confidence": <0.0-1.0>, "reason": "<one short sentence>", '
        '"source_signal": "<short citation e.g. p3:type_signal>"}]}',
        "Include exactly one entry for every field listed above.",
    ]
    return "\n".join(parts)


JUDGE_INSTRUCTIONS = """You are the tie-breaking judge in an independent audit of an automatic NICE document classification.

Two auditor models reviewed the same source context and disagreed with each other on some fields. You must settle each disputed field yourself.

Rules:
- Inspect the source context and BOTH competing interpretations before deciding.
- Do not simply choose the majority or either auditor's answer by default.
- Use only the supplied source context. Do not use external knowledge.
- Do not infer unsupported appraisal IDs or asset names.
- If the evidence is insufficient, use "insufficient_evidence"; if it cannot be resolved, use "uncertain".
- For vocabulary-controlled fields, verified_value MUST come from the allowed vocabulary.
- Cite the decisive source signal briefly.
"""


def build_judge_prompt(
    context: VerificationContext,
    disputes: list[dict],
) -> str:
    """Build the judge prompt for disputed fields.

    ``disputes`` is a list of dicts: {"field", "original_value", "candidates":
    [{"model": ..., "verified_value": ..., "status": ..., "reason": ...}]}.
    """
    lines = [JUDGE_INSTRUCTIONS, "", render_context_block(context), "", "DISPUTED FIELDS:"]
    for d in disputes:
        lines.append(f"- field: {d['field']} | original_value: {d['original_value']!r}")
        for cand in d["candidates"]:
            lines.append(
                f"    * model {cand['model']}: verified_value={cand['verified_value']!r} "
                f"status={cand['status']} reason={cand['reason']!r}"
            )
    lines.append("")
    lines.append(
        'Respond with JSON only: {"fields": [{"field": "<name>", '
        '"verified_value": <string|null>, "status": "<agree|disagree|uncertain|'
        'insufficient_evidence|not_applicable>", "confidence": <0.0-1.0>, '
        '"reason": "<one short sentence>", "source_signal": "<citation>"}]}'
    )
    lines.append("Include exactly one entry for every disputed field listed above.")
    return "\n".join(lines)
