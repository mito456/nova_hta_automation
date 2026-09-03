"""LLM-based evidence extraction for NICE HTA documents.

Uses Gemini/OpenRouter with structured output to extract atomic, source-grounded evidence items.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .classification import ClassifiedDocument
from .config import (
    EVIDENCE_FIELDS_BY_DOC_TYPE,
    EVIDENCE_MAX_QUOTE_LENGTH,
    EVIDENCE_MIN_CONFIDENCE,
    EXTRACTION_BATCH_SIZE,
    GEMINI_MAX_RETRIES,
    GEMINI_MODEL,
    GEMINI_RETRY_DELAY_SECONDS,
    GEMINI_TIMEOUT_SECONDS,
    MODEL_REGISTRY,
    ModelConfig,
    ORCHESTRATOR_COOLDOWN_SECONDS,
    ORCHESTRATOR_MAX_MODEL_RETRIES,
    validate_gemini_config,
)
from .evidence_utils import is_meaningful_quote, truncate_quote, verify_quote_detailed
from .llm_client import (
    GeminiClient,
    GeminiModelsExhausted,
    LLMClient,
    OpenRouterClient,
    create_client,
)
from .models import EvidenceItem, EvidenceStatus, ExtractionMethod, PageRecord


@dataclass
class ExtractionResult:
    """Result of extracting evidence from a single document."""
    document_id: str
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    review_items: list[EvidenceItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    pages_processed: int = 0
    llm_calls: int = 0
    extraction_method: str = ExtractionMethod.LLM_STRUCTURED.value


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert HTA (Health Technology Assessment) analyst extracting evidence from NICE (National Institute for Health and Care Excellence) documents.

Your task: Extract ATOMIC, SOURCE-GROUNDED evidence items. Each item must include a verbatim quote from the provided text.

Rules:
1. Extract ONLY information explicitly stated in the text. Do not infer, summarize, or hallucinate.
2. Every evidence item MUST include a verbatim quote that exists in the provided page text.
3. Quote must be substantial (at least 30 characters, 5+ words) and meaningful.
4. Assign a confidence score (0.0-1.0) based on how directly the quote supports the value.
5. If a field has multiple distinct values in the document, create SEPARATE evidence items for each.
6. If information for a field is not present, do NOT create an item for that field.
7. Focus on HTA-relevant fields: recommendations, populations, interventions, comparators, clinical/economic evidence, ICERs, costs, uncertainties, subgroups, commercial arrangements.
8. Output structured JSON only. No explanatory text."""


def build_extraction_prompt(
    doc: ClassifiedDocument,
    pages: list[PageRecord],
    target_fields: list[str],
) -> str:
    """Build the extraction prompt for a document."""
    # Prepare page texts with page numbers
    page_texts = []
    for p in pages:
        if p.text.strip():
            page_texts.append(f"--- PAGE {p.page_number} ---\n{p.text}")

    context = "\n\n".join(page_texts)

    fields_desc = ", ".join(target_fields)

    prompt = f"""Document Metadata:
- Document ID: {doc.document_id}
- Appraisal ID: {doc.appraisal_id or 'N/A'}
- Asset/Technology: {doc.asset_name or 'N/A'}
- Document Type: {doc.document_type}
- Document Role: {doc.document_role}
- Version Status: {doc.version_status}
- Lifecycle Stage: {doc.lifecycle_stage}

Target Fields to Extract: {fields_desc}

Document Text (pages with content):
{context}

Extract evidence items for the target fields. Output as JSON array:

[
  {{
    "field": "field_name",
    "value": "extracted value",
    "page": page_number,
    "quote": "verbatim quote from that page",
    "confidence": 0.0-1.0
  }},
  ...
]

Only include items where you can provide a verbatim quote from the page text. If a field has multiple distinct values, create separate items for each.
"""
    return prompt


def build_batch_extraction_prompt(
    documents: list[tuple[ClassifiedDocument, list[PageRecord], list[str]]],
) -> str:
    """Build a batch extraction prompt for multiple documents.

    Args:
        documents: List of (doc, pages, target_fields) tuples.

    Returns:
        Prompt string with all documents separated, requesting dict response.
    """
    doc_sections = []
    for doc, pages, target_fields in documents:
        page_texts = []
        for p in pages:
            if p.text.strip():
                page_texts.append(f"--- PAGE {p.page_number} ---\n{p.text}")

        context = "\n\n".join(page_texts)
        fields_desc = ", ".join(target_fields)

        doc_sections.append(f"""=== DOCUMENT {doc.document_id} ===
Document Metadata:
- Document ID: {doc.document_id}
- Appraisal ID: {doc.appraisal_id or 'N/A'}
- Asset/Technology: {doc.asset_name or 'N/A'}
- Document Type: {doc.document_type}
- Document Role: {doc.document_role}
- Version Status: {doc.version_status}
- Lifecycle Stage: {doc.lifecycle_stage}

Target Fields to Extract: {fields_desc}

Document Text (pages with content):
{context}
""")

    combined = "\n\n".join(doc_sections)

    doc_ids = [doc.document_id for doc, _, _ in documents]

    prompt = f"""Extract evidence from the following {len(documents)} documents. Output a JSON object keyed by document_id, where each value is an array of evidence items.

Documents:
{combined}

Output format (JSON object keyed by document_id):
{{
  "{doc_ids[0]}": [
    {{
      "field": "field_name",
      "value": "extracted value",
      "page": page_number,
      "quote": "verbatim quote from that page",
      "confidence": 0.0-1.0
    }}
  ],
  "{doc_ids[1] if len(doc_ids) > 1 else 'document_id_2'}": [
    {{
      "field": "field_name",
      "value": "extracted value",
      "page": page_number,
      "quote": "verbatim quote from that page",
      "confidence": 0.0-1.0
    }}
  ]
}}

Rules:
- Extract ONLY information explicitly stated in the text. Do not infer, summarize, or hallucinate.
- Every evidence item MUST include a verbatim quote that exists in the provided page text.
- Quote must be substantial (at least 30 characters, 5+ words) and meaningful.
- Assign a confidence score (0.0-1.0) based on how directly the quote supports the value.
- If a field has multiple distinct values in the document, create SEPARATE evidence items for each.
- If information for a field is not present, do NOT create an item for that field.
- Each document's evidence must be keyed by its document_id. Do NOT assign evidence from one document to another.
- Output structured JSON only. No explanatory text.
"""
    return prompt


# ---------------------------------------------------------------------------
# LLM Client Wrapper (backward-compatible alias)
# ---------------------------------------------------------------------------

class GeminiExtractor:
    """Backward-compatible wrapper around LLM clients.

    Maintains the same interface as the original GeminiExtractor but delegates
    to the new LLMClient implementations.
    """

    def __init__(self, model_name: str | None = None, provider: str | None = None):
        explicit_model = model_name is not None
        self.model_name = model_name or GEMINI_MODEL

        # Auto-detect provider from model name if not specified
        if provider is None:
            if self.model_name.startswith("gemini"):
                provider = "gemini"
            else:
                provider = "openrouter"

        self.provider = provider
        if provider == "gemini" and not explicit_model:
            # Default M3 path: use the shared ordered Gemini fallback chain
            # (429/404 -> next model; 503/timeout -> retry then next model).
            from .config import GEMINI_MODELS

            self._client = GeminiClient(models=tuple(GEMINI_MODELS), log_tag="M3")
            self.model_name = self._client.model_id
        else:
            self._client = create_client(provider, self.model_name)

    def extract(self, prompt: str) -> list[dict[str, Any]]:
        """Call LLM with retry logic and return parsed JSON list."""
        last_error = None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        for attempt in range(GEMINI_MAX_RETRIES):
            try:
                data = self._client.generate_json(messages, timeout=GEMINI_TIMEOUT_SECONDS)
                if not isinstance(data, list):
                    raise ValueError(f"Expected JSON array, got {type(data)}")
                return data
            except json.JSONDecodeError as e:
                last_error = f"JSON decode error: {e}"
            except GeminiModelsExhausted as e:
                # Fallback chain already tried every model; no point re-looping.
                last_error = f"{type(e).__name__}: {e}"
                break
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"

            if attempt < GEMINI_MAX_RETRIES - 1:
                time.sleep(GEMINI_RETRY_DELAY_SECONDS * (attempt + 1))

        raise RuntimeError(f"LLM extraction failed after {GEMINI_MAX_RETRIES} attempts: {last_error}")

    def extract_batch(self, prompt: str) -> dict[str, list[dict[str, Any]]]:
        """Call LLM with retry logic and return parsed JSON dict keyed by document_id."""
        last_error = None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        for attempt in range(GEMINI_MAX_RETRIES):
            try:
                data = self._client.generate_json(messages, timeout=GEMINI_TIMEOUT_SECONDS)
                if not isinstance(data, dict):
                    raise ValueError(f"Expected JSON dict, got {type(data)}")

                for doc_id, items in data.items():
                    if not isinstance(items, list):
                        raise ValueError(f"Expected list for document {doc_id}, got {type(items)}")

                return data
            except json.JSONDecodeError as e:
                last_error = f"JSON decode error: {e}"
            except GeminiModelsExhausted as e:
                # Fallback chain already tried every model; no point re-looping.
                last_error = f"{type(e).__name__}: {e}"
                break
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"

            if attempt < GEMINI_MAX_RETRIES - 1:
                time.sleep(GEMINI_RETRY_DELAY_SECONDS * (attempt + 1))

        raise RuntimeError(f"LLM batch extraction failed after {GEMINI_MAX_RETRIES} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Multi-Model Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class ModelCooldown:
    """Tracks cooldown state for a rate-limited model."""
    model_name: str
    unavailable_until: float = 0.0
    consecutive_failures: int = 0

    @property
    def is_available(self) -> bool:
        return time.time() >= self.unavailable_until

    def mark_limited(self, cooldown_seconds: float) -> None:
        self.unavailable_until = time.time() + cooldown_seconds
        self.consecutive_failures += 1

    def mark_success(self) -> None:
        self.consecutive_failures = 0
        self.unavailable_until = 0.0

    def mark_permanently_unavailable(self) -> None:
        self.unavailable_until = float("inf")


@dataclass
class BatchResult:
    """Result of a batch extraction attempt with model tracking."""
    batch_id: int
    document_ids: list[str]
    model: str
    attempt: int
    status: str  # "success", "failed", "fallback"
    results: list[ExtractionResult] = field(default_factory=list)
    error: str | None = None
    latency_seconds: float = 0.0


class ModelOrchestrator:
    """Manages multi-model failover for evidence extraction.

    Handles:
    - Multi-provider model priority queue (Gemini + OpenRouter)
    - Rate limit detection (429) with exponential backoff
    - 404 model unavailable detection
    - Authentication error detection (stops cascade)
    - Batch-level model tracking
    - Free-only model enforcement
    """

    def __init__(
        self,
        model_registry: list[ModelConfig] | None = None,
        on_log=None,
    ):
        self.model_registry = model_registry or MODEL_REGISTRY
        self.on_log = on_log

        # Build ordered model list from registry (sorted by tier, then enabled)
        enabled_models = [m for m in self.model_registry if m.enabled]
        enabled_models.sort(key=lambda m: m.tier)
        self._models = enabled_models

        # Cooldown tracking per model
        self._cooldowns: dict[str, ModelCooldown] = {}
        for m in self._models:
            self._cooldowns[m.model_id] = ModelCooldown(model_name=m.model_id)

        # Track which models are permanently unavailable
        self._unavailable_models: set[str] = set()

        # Cache of initialized clients per model
        self._clients: dict[str, LLMClient] = {}

        # Model config lookup
        self._model_configs: dict[str, ModelConfig] = {m.model_id: m for m in self._models}

    def _log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg)

    def _get_client(self, model_id: str) -> LLMClient:
        """Get or create an LLM client for a specific model."""
        if model_id not in self._clients:
            config = self._model_configs[model_id]
            self._clients[model_id] = create_client(config.provider, config.model_id)
        return self._clients[model_id]

    def _is_model_usable(self, model_id: str) -> bool:
        """Check if a model is available (not excluded, not on cooldown)."""
        if model_id in self._unavailable_models:
            return False
        cooldown = self._cooldowns.get(model_id)
        if cooldown and not cooldown.is_available:
            return False
        return True

    def _classify_error(self, error: Exception) -> str:
        """Classify an API error into categories for handling.

        Returns: "rate_limit", "unavailable", "auth_error", "malformed", "unknown"
        """
        err_str = str(error).lower()
        if "429" in err_str or "rate" in err_str and "limit" in err_str:
            return "rate_limit"
        if "404" in err_str or "not found" in err_str:
            return "unavailable"
        if "503" in err_str or "unavailable" in err_str or "overloaded" in err_str:
            return "unavailable"
        if "auth" in err_str or "api key" in err_str or "permission" in err_str:
            return "auth_error"
        if "json" in err_str or "malformed" in err_str or "decode" in err_str:
            return "malformed"
        return "unknown"

    def extract_batch(
        self,
        documents: list[tuple[ClassifiedDocument, list[PageRecord]]],
        batch_id: int = 0,
    ) -> BatchResult:
        """Extract evidence from a batch of documents with model failover.

        Tries models in priority order. On failure, classifies the error
        and either retries the same model, applies cooldown, or moves to
        the next model.
        """
        doc_ids = [doc.document_id for doc, _ in documents]
        start_time = time.time()

        # Try models in priority order
        models_to_try = [m for m in self._models if self._is_model_usable(m.model_id)]

        if not models_to_try:
            return BatchResult(
                batch_id=batch_id,
                document_ids=doc_ids,
                model="none",
                attempt=0,
                status="failed",
                error="All models unavailable",
            )

        for model_config in models_to_try:
            model_id = model_config.model_id
            client = self._get_client(model_id)

            for attempt in range(ORCHESTRATOR_MAX_MODEL_RETRIES):
                try:
                    self._log(f"    Trying {model_id} ({model_config.provider}, attempt {attempt + 1})")
                    batch_start = time.time()

                    batch_results = extract_evidence_from_batch(documents, client, raise_on_error=True, context_limit=model_config.context_limit)

                    latency = time.time() - batch_start
                    self._cooldowns[model_id].mark_success()

                    return BatchResult(
                        batch_id=batch_id,
                        document_ids=doc_ids,
                        model=model_id,
                        attempt=attempt + 1,
                        status="success",
                        results=batch_results,
                        latency_seconds=latency,
                    )

                except Exception as e:
                    error_type = self._classify_error(e)

                    if error_type == "auth_error":
                        self._log(f"    AUTH ERROR on {model_id}: {e}")
                        self._unavailable_models.add(model_id)
                        break  # Stop cascade, don't try other models

                    if error_type == "unavailable":
                        self._log(f"    Model {model_id} unavailable: {e}")
                        self._cooldowns[model_id].mark_permanently_unavailable()
                        break  # Move to next model

                    if error_type == "rate_limit":
                        cooldown = ORCHESTRATOR_COOLDOWN_SECONDS * (2 ** attempt)
                        self._log(f"    Rate limited on {model_id}, cooldown {cooldown:.0f}s")
                        self._cooldowns[model_id].mark_limited(cooldown)
                        if attempt < ORCHESTRATOR_MAX_MODEL_RETRIES - 1:
                            time.sleep(min(cooldown, 10.0))  # Cap sleep at 10s
                        continue  # Retry same model

                    # Unknown or malformed error — retry
                    self._log(f"    Error on {model_id}: {e}")
                    if attempt < ORCHESTRATOR_MAX_MODEL_RETRIES - 1:
                        time.sleep(GEMINI_RETRY_DELAY_SECONDS * (attempt + 1))

        # All models exhausted
        elapsed = time.time() - start_time
        return BatchResult(
            batch_id=batch_id,
            document_ids=doc_ids,
            model="exhausted",
            attempt=0,
            status="failed",
            error=f"All models exhausted after {elapsed:.1f}s",
        )

    def get_model_usage(self) -> dict[str, int]:
        """Return count of clients created per model (for reporting)."""
        return {m: 1 for m in self._clients}

    def get_available_models(self) -> list[str]:
        """Return list of currently available model IDs."""
        return [m.model_id for m in self._models if self._is_model_usable(m.model_id)]

    def reset_cooldowns(self) -> None:
        """Reset all model cooldowns so they can be retried fresh."""
        for cooldown in self._cooldowns.values():
            if cooldown.unavailable_until != float("inf"):
                cooldown.unavailable_until = 0.0
                cooldown.consecutive_failures = 0


# ---------------------------------------------------------------------------
# Page Selection Strategy
# ---------------------------------------------------------------------------

def _estimate_tokens(text: str) -> int:
    """Estimate token count for text (roughly 4 chars per token for English)."""
    return len(text) // 4


def select_pages_for_extraction(
    pages: list[PageRecord],
    doc: ClassifiedDocument,
    max_tokens: int = 800_000,
    prompt_overhead_tokens: int = 2_000,
) -> list[PageRecord]:
    """Select pages for evidence extraction, respecting token budget.

    Args:
        pages: All page records for the document.
        doc: Classified document metadata.
        max_tokens: Maximum tokens for page content (default 800K, leaving room
                    for prompt template and response).
        prompt_overhead_tokens: Estimated tokens for prompt template overhead.

    Returns:
        Selected pages that fit within the token budget.
    """
    text_pages = [p for p in pages if p.text.strip()]

    if not text_pages:
        return []

    # Calculate available budget for page content
    available_tokens = max_tokens - prompt_overhead_tokens

    # Estimate total tokens for all pages
    total_tokens = sum(_estimate_tokens(p.text) for p in text_pages)

    # If all pages fit, return them all
    if total_tokens <= available_tokens:
        return text_pages

    # Otherwise, select pages that fit within budget
    # Prioritize: first page always included, then by text density (chars/page)
    selected = []
    used_tokens = 0

    # Always include first page
    if text_pages:
        first_page = text_pages[0]
        first_tokens = _estimate_tokens(first_page.text)
        if first_tokens <= available_tokens:
            selected.append(first_page)
            used_tokens += first_tokens

    # Sort remaining pages by text length (shorter first to maximize coverage)
    remaining = text_pages[1:]
    remaining.sort(key=lambda p: len(p.text))

    for page in remaining:
        page_tokens = _estimate_tokens(page.text)
        if used_tokens + page_tokens <= available_tokens:
            selected.append(page)
            used_tokens += page_tokens

    # Sort selected pages by page number for consistent output
    selected.sort(key=lambda p: p.page_number)

    return selected


# ---------------------------------------------------------------------------
# Evidence Validation & Post-Processing
# ---------------------------------------------------------------------------

def validate_and_verify_evidence(
    raw_items: list[dict[str, Any]],
    pages: list[PageRecord],
    doc: ClassifiedDocument,
    min_confidence: float = EVIDENCE_MIN_CONFIDENCE,
    verify_quotes: bool = True,
) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    """Validate LLM output, verify quotes, separate verified vs review items."""
    verified_items = []
    review_items = []

    # Build page lookup
    page_map = {p.page_number: p for p in pages}

    for item in raw_items:
        try:
            field = item.get("field", "").strip()
            value = item.get("value", "").strip()
            page_num = int(item.get("page", 0))
            quote = item.get("quote", "").strip()
            confidence = float(item.get("confidence", 0.0))

            # Basic validation
            if not field or not value or not quote or page_num <= 0:
                review_items.append(_make_review_item(doc, item, "Missing required fields"))
                continue

            if confidence < min_confidence:
                review_items.append(_make_review_item(doc, item, f"Confidence {confidence:.2f} below threshold {min_confidence}"))
                continue

            # Check page exists
            page_record = page_map.get(page_num)
            if not page_record:
                review_items.append(_make_review_item(doc, item, f"Page {page_num} not found in document"))
                continue

            # Verify quote exists in page text
            if verify_quotes:
                verification = verify_quote_detailed(quote, page_record.text)
                if not verification.verified:
                    # Try to find a better match nearby
                    review_items.append(_make_review_item(
                        doc, item,
                        f"Quote verification failed: {verification.note}",
                        verification=verification
                    ))
                    continue

                # Use the verified matched text (may be slightly different due to normalization)
                quote = verification.matched_text
                if len(quote) > EVIDENCE_MAX_QUOTE_LENGTH:
                    quote = truncate_quote(quote, EVIDENCE_MAX_QUOTE_LENGTH)

            # Check quote is meaningful
            if not is_meaningful_quote(quote):
                review_items.append(_make_review_item(doc, item, "Quote not meaningful (too short or low alpha ratio)"))
                continue

            # Create verified evidence item
            evidence = EvidenceItem(
                document_id=doc.document_id,
                field=field,
                value=value,
                page=page_num,
                quote=quote,
                confidence=confidence,
                appraisal_id=doc.appraisal_id,
                asset_name=doc.asset_name,
                document_type=doc.document_type,
                document_role=doc.document_role,
                extraction_method=ExtractionMethod.LLM_STRUCTURED.value,
                status=EvidenceStatus.VERIFIED.value,
                verification_status="verified",
                verification_note=verification.note if verify_quotes else "quote_verification_disabled",
            )
            verified_items.append(evidence)

        except (ValueError, TypeError, KeyError) as e:
            review_items.append(_make_review_item(doc, item, f"Validation error: {e}"))

    return verified_items, review_items


def _make_review_item(doc: ClassifiedDocument, raw_item: dict, reason: str, verification=None) -> EvidenceItem:
    """Create an evidence item flagged for review."""
    return EvidenceItem(
        document_id=doc.document_id,
        field=raw_item.get("field", "unknown"),
        value=raw_item.get("value", ""),
        page=raw_item.get("page", 0),
        quote=raw_item.get("quote", ""),
        confidence=raw_item.get("confidence", 0.0),
        appraisal_id=doc.appraisal_id,
        asset_name=doc.asset_name,
        document_type=doc.document_type,
        document_role=doc.document_role,
        extraction_method=ExtractionMethod.LLM_STRUCTURED.value,
        status=EvidenceStatus.NEEDS_REVIEW.value,
        verification_status="failed" if verification and not verification.verified else "pending",
        verification_note=reason + (f" | {verification.note}" if verification else ""),
    )


def detect_conflicts(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """Flag conflicts where same field has materially different values."""
    by_field: dict[str, list[EvidenceItem]] = {}
    for item in items:
        by_field.setdefault(item.field, []).append(item)

    for field, field_items in by_field.items():
        if len(field_items) <= 1:
            continue

        # Compare values for material differences
        values = [item.value.lower().strip() for item in field_items]
        unique_values = set(values)

        if len(unique_values) > 1:
            # Check if differences are material (not just formatting)
            # Simple heuristic: if values share < 70% word overlap, flag as conflict
            for i, item in enumerate(field_items):
                for j, other in enumerate(field_items):
                    if i >= j:
                        continue
                    if _values_materially_different(item.value, other.value):
                        item.conflict_flag = True
                        other.conflict_flag = True
                        item.status = EvidenceStatus.CONFLICT.value
                        other.status = EvidenceStatus.CONFLICT.value

    return items


def _values_materially_different(v1: str, v2: str) -> bool:
    """Check if two values are materially different (not just formatting)."""
    v1_norm = v1.lower().strip()
    v2_norm = v2.lower().strip()

    if v1_norm == v2_norm:
        return False

    # If one is substring of other, likely not a conflict
    if v1_norm in v2_norm or v2_norm in v1_norm:
        return False

    # Word overlap check
    words1 = set(v1_norm.split())
    words2 = set(v2_norm.split())
    if not words1 or not words2:
        return True

    overlap = len(words1 & words2) / max(len(words1), len(words2))
    return overlap < 0.7


# ---------------------------------------------------------------------------
# Main Extraction Function
# ---------------------------------------------------------------------------

def extract_evidence_from_document(
    doc: ClassifiedDocument,
    pages: list[PageRecord],
    extractor: GeminiExtractor | None = None,
    context_limit: int = 800_000,
) -> ExtractionResult:
    """Extract evidence from a single classified document."""
    result = ExtractionResult(document_id=doc.document_id)

    # Determine target fields based on document type
    target_fields = EVIDENCE_FIELDS_BY_DOC_TYPE.get(doc.document_type, [])
    if not target_fields:
        result.errors.append(f"No target fields defined for document_type: {doc.document_type}")
        return result

    # Select pages
    selected_pages = select_pages_for_extraction(pages, doc, max_tokens=context_limit)
    result.pages_processed = len(selected_pages)

    if not selected_pages:
        result.errors.append("No pages with text content available")
        return result

    # Build prompt and call LLM
    if extractor is None:
        extractor = GeminiExtractor()

    prompt = build_extraction_prompt(doc, selected_pages, target_fields)
    result.llm_calls = 1

    try:
        raw_items = extractor.extract(prompt)
    except Exception as e:
        result.errors.append(f"LLM extraction failed: {e}")
        return result

    # Validate and verify
    verified, review = validate_and_verify_evidence(raw_items, selected_pages, doc)
    result.evidence_items = verified
    result.review_items = review

    # Detect conflicts among verified items
    result.evidence_items = detect_conflicts(result.evidence_items)

    return result


# ---------------------------------------------------------------------------
# Batch Extraction Function
# ---------------------------------------------------------------------------

def extract_evidence_from_batch(
    documents: list[tuple[ClassifiedDocument, list[PageRecord]]],
    extractor: GeminiExtractor | LLMClient | None = None,
    raise_on_error: bool = False,
    context_limit: int = 800_000,
) -> list[ExtractionResult]:
    """Extract evidence from multiple documents in a single LLM call.

    Args:
        documents: List of (doc, pages) tuples. Typically 2 documents.
        extractor: Reusable GeminiExtractor or LLMClient instance.
        raise_on_error: If True, re-raise transport/API errors (for orchestrator failover).
                        If False, catch errors and return ExtractionResults with errors (default).
        context_limit: Maximum tokens for page content (default 800K).

    Returns:
        List of ExtractionResult, one per document, in the same order as input.
    """
    if not documents:
        return []

    # Wrap raw LLMClient in GeminiExtractor if needed
    if extractor is None:
        extractor = GeminiExtractor()
    elif isinstance(extractor, (GeminiClient, OpenRouterClient)):
        # Wrap raw LLMClient in GeminiExtractor for backward compatibility
        wrapper = GeminiExtractor.__new__(GeminiExtractor)
        wrapper.model_id = extractor.model_id
        wrapper.provider = extractor.provider
        wrapper._client = extractor
        extractor = wrapper

    # Prepare data: select pages and determine target fields for each doc
    prepared: list[tuple[ClassifiedDocument, list[PageRecord], list[str]]] = []
    results: list[ExtractionResult] = []

    for doc, pages in documents:
        result = ExtractionResult(document_id=doc.document_id)

        target_fields = EVIDENCE_FIELDS_BY_DOC_TYPE.get(doc.document_type, [])
        if not target_fields:
            result.errors.append(f"No target fields defined for document_type: {doc.document_type}")
            results.append(result)
            continue

        selected_pages = select_pages_for_extraction(pages, doc, max_tokens=context_limit)
        result.pages_processed = len(selected_pages)

        if not selected_pages:
            result.errors.append("No pages with text content available")
            results.append(result)
            continue

        prepared.append((doc, selected_pages, target_fields))
        results.append(result)

    # If no documents have valid data, return early
    if not prepared:
        return results

    # Build batch prompt and call Gemini
    prompt = build_batch_extraction_prompt(prepared)

    try:
        batch_response = extractor.extract_batch(prompt)
    except Exception as e:
        if raise_on_error:
            raise  # Re-raise for orchestrator failover
        for result in results:
            if not result.errors:  # Only add error if not already failed
                result.errors.append(f"LLM batch extraction failed: {e}")
        return results

    # Split response by document_id and validate independently
    for doc, selected_pages, target_fields in prepared:
        # Find the corresponding result
        result = next(r for r in results if r.document_id == doc.document_id)
        result.llm_calls = 1

        raw_items = batch_response.get(doc.document_id, [])
        if not raw_items:
            result.errors.append(f"No evidence returned for document {doc.document_id}")
            continue

        # Validate and verify independently
        verified, review = validate_and_verify_evidence(raw_items, selected_pages, doc)
        result.evidence_items = verified
        result.review_items = review

        # Detect conflicts among verified items
        result.evidence_items = detect_conflicts(result.evidence_items)

    return results