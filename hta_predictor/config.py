"""Central configuration and project path resolution.

All paths inside the package resolve relative to the project root, never the
caller's current working directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional; env vars must be set externally

VERSION = "0.1.0"

# Workstream 2 retrieval configuration. The canonical environment variable
# names are supported first; legacy RETRIEVAL_* names remain as compatibility
# aliases for existing scripts.
KNOWLEDGE_BASE_VERSION = os.getenv("KNOWLEDGE_BASE_VERSION") or os.getenv("RETRIEVAL_KB_VERSION", "local-v1")
LANCEDB_PATH = Path(os.getenv("LANCEDB_PATH") or os.getenv("RETRIEVAL_INDEX_PATH", "data/lancedb"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or os.getenv("RETRIEVAL_EMBEDDING_MODEL", "hashing-v1")
RETRIEVAL_EMBEDDING_DIMENSIONS = int(os.getenv("RETRIEVAL_EMBEDDING_DIMENSIONS", "128"))
RETRIEVAL_KB_VERSION = KNOWLEDGE_BASE_VERSION
RETRIEVAL_INDEX_PATH = LANCEDB_PATH
RETRIEVAL_EMBEDDING_MODEL = EMBEDDING_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_OUT = DATA_DIR / "documents.jsonl"
PAGES_OUT = DATA_DIR / "pages.jsonl"
REPORT_OUT = DATA_DIR / "ingestion_report.json"

# Milestone 3 outputs
CLASSIFIED_DOCUMENTS_OUT = DATA_DIR / "classified_documents.jsonl"
CLASSIFICATION_REPORT_OUT = DATA_DIR / "classification_report.json"
CLASSIFICATION_REVIEW_OUT = DATA_DIR / "classification_review.jsonl"

# Milestone 2.5 outputs (classification verification layer)
CLASSIFICATION_VERIFICATION_OUT = DATA_DIR / "classification_verification.jsonl"
CLASSIFICATION_DISAGREEMENTS_OUT = DATA_DIR / "classification_disagreements.jsonl"
CLASSIFICATION_VERIFIED_OUT = DATA_DIR / "classification_verified.jsonl"
VERIFICATION_FAILURES_OUT = DATA_DIR / "verification_failures.jsonl"
VERIFICATION_REPORT_OUT = DATA_DIR / "verification_report.json"

EXTRACTED_EVIDENCE_OUT = DATA_DIR / "extracted_evidence.jsonl"
EVIDENCE_REVIEW_OUT = DATA_DIR / "evidence_review.jsonl"
EXTRACTION_REPORT_OUT = DATA_DIR / "extraction_report.json"
PROCESSED_DOCS_OUT = DATA_DIR / "processed_documents.jsonl"
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
BENCHMARK_REPORT_MD = REPORTS_DIR / "milestone3_model_benchmark.md"
BENCHMARK_REPORT_JSON = REPORTS_DIR / "milestone3_model_benchmark.json"

# Candidate source directory names. The first existing one is used.
SOURCE_DIR_NAMES = (
    "Diet Nutrition and Obesity Produts 2",
    "Diet Nutrition and Obesity Produts",
)
DEFAULT_SOURCE_DIR = PROJECT_ROOT / SOURCE_DIR_NAMES[0]

# File types / extraction targets.
PDF_EXTENSIONS = {"pdf"}
HTML_EXTENSIONS = {"html", "htm"}
TEXT_EXTENSIONS = {"txt", "csv", "json"}
OFFICE_EXTENSIONS = {"docx", "xlsx"}
SUPPORTED_EXTENSIONS = (
    PDF_EXTENSIONS | HTML_EXTENSIONS | TEXT_EXTENSIONS | OFFICE_EXTENSIONS
)

# Directories and files never scanned (temporary / system artifacts).
IGNORED_DIR_NAMES = frozenset({"__MACOSX", "node_modules", ".git", ".venv", "venv"})

# Character thresholds used by quality checks (non-whitespace chars).
EMPTY_PAGE_NON_WS = 0
LOW_TEXT_PAGE_NON_WS = 25

# Magic bytes to sniff document types on ambiguous/unknown extensions.
MAGIC_SIGNATURES = (
    (b"%PDF-", "pdf"),
    (b"PK\x03\x04", "zip"),
)

DOCUMENT_ID_ALGORITHM = "SHA256(relative_path + \":\" + file_sha256)"
ID_JOINER = ":"

# =============================================================================
# Milestone 3: Evidence Extraction Configuration
# =============================================================================

# LLM Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))

# ---------------------------------------------------------------------------
# Ordered Gemini model fallback chain (WS3 reasoning / WS4 verification /
# M3 extraction all share it).
#
# The first entry is always preferred. A request advances to the next entry on
#   * 429 RESOURCE_EXHAUSTED  (quota is per-project-per-model, so another model
#     frequently still has capacity)   -> immediate move, no per-model retry
#   * 404 model unavailable            -> immediate move
#   * 503 / timeout / network          -> normal per-model retries first, then
#                                         move once those are exhausted
# A successful response stops the chain immediately.
#
# Set GEMINI_MODELS (comma-separated) to override. When unset, the chain is
# GEMINI_MODEL followed by the verified fallbacks below. Every model in the
# default chain has been checked for: generateContent support, JSON mode,
# native response_schema, and a 1,048,576-token input window (>> WS3/WS4/M3
# prompts; output cap 65,536 >> GEMINI_MAX_TOKENS).
# ---------------------------------------------------------------------------
_DEFAULT_GEMINI_FALLBACKS = ("gemini-3.5-flash", "gemini-flash-lite-latest")


def _resolve_gemini_model_chain() -> list[str]:
    raw = os.getenv("GEMINI_MODELS")
    if raw and raw.strip():
        items = [m.strip() for m in raw.split(",") if m.strip()]
    else:
        items = [GEMINI_MODEL, *_DEFAULT_GEMINI_FALLBACKS]
    # De-duplicate while preserving order.
    return list(dict.fromkeys(items)) or [GEMINI_MODEL]


GEMINI_MODELS = _resolve_gemini_model_chain()


def resolve_gemini_models(
    explicit: "str | list[str] | tuple[str, ...] | None" = None,
) -> list[str]:
    """Return the ordered Gemini fallback chain for a caller.

    * ``explicit=None``  -> the configured :data:`GEMINI_MODELS` chain.
    * ``explicit=str``   -> ``[explicit]`` only (caller pinned one model; no
      surprise fallback to models it did not choose).
    * ``explicit=list``  -> that list, de-duplicated, order preserved.
    """
    if explicit is None:
        return list(GEMINI_MODELS)
    if isinstance(explicit, (list, tuple)):
        items = [str(m).strip() for m in explicit if m and str(m).strip()]
        return list(dict.fromkeys(items)) or list(GEMINI_MODELS)
    return [str(explicit).strip()]
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "8192"))
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "300"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
GEMINI_RETRY_DELAY_SECONDS = float(os.getenv("GEMINI_RETRY_DELAY_SECONDS", "2.0"))

# OpenRouter Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_TIMEOUT_SECONDS = int(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "120"))

# Extraction configuration
EVIDENCE_MIN_CONFIDENCE = float(os.getenv("EVIDENCE_MIN_CONFIDENCE", "0.5"))
EVIDENCE_MAX_PAGES_PER_DOC = int(os.getenv("EVIDENCE_MAX_PAGES_PER_DOC", "50"))
EVIDENCE_QUOTE_VERIFICATION = os.getenv("EVIDENCE_QUOTE_VERIFICATION", "true").lower() == "true"
EVIDENCE_MAX_QUOTE_LENGTH = int(os.getenv("EVIDENCE_MAX_QUOTE_LENGTH", "500"))
EXTRACTION_BATCH_SIZE = int(os.getenv("EXTRACTION_BATCH_SIZE", "2"))

# =============================================================================
# Multi-Model Orchestration Configuration
# =============================================================================

# Primary model priority (newest first, benchmark to select winner)
GEMINI_MODEL_PRIORITY = [
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

# Emergency fallback models (used only when all primary models fail)
GEMINI_MODEL_FALLBACKS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-1.5-flash",
]

# Models explicitly excluded (deprecated/unavailable)
GEMINI_MODEL_EXCLUDED = {
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-exp",
}

# Orchestration settings
ORCHESTRATOR_COOLDOWN_SECONDS = float(os.getenv("ORCHESTRATOR_COOLDOWN_SECONDS", "60.0"))
ORCHESTRATOR_MAX_MODEL_RETRIES = int(os.getenv("ORCHESTRATOR_MAX_MODEL_RETRIES", "3"))
BATCH_DELAY_SECONDS = float(os.getenv("BATCH_DELAY_SECONDS", "10.0"))


# =============================================================================
# Multi-Provider Model Registry (FREE ONLY)
# =============================================================================

@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a single model in the orchestration pool."""
    provider: str        # "gemini" | "openrouter"
    model_id: str        # API model identifier
    tier: int            # Priority tier (1=highest)
    is_free: bool        # Must be True
    enabled: bool        # Toggle on/off
    context_limit: int = 1_000_000  # Max input tokens (default 1M)

    def __post_init__(self):
        if not self.is_free:
            raise ValueError(f"Model {self.model_id} is not marked as free. Only free models are allowed.")
        if self.provider == "openrouter" and not self.model_id.endswith(":free"):
            raise ValueError(
                f"OpenRouter model {self.model_id} missing ':free' suffix. "
                "Only free models are allowed."
            )


MODEL_REGISTRY: list[ModelConfig] = [
    # Tier 1 — Gemini (1M context)
    ModelConfig(provider="gemini", model_id="gemini-3.7-flash", tier=1, is_free=True, enabled=True, context_limit=1_000_000),
    ModelConfig(provider="gemini", model_id="gemini-3.6-flash", tier=1, is_free=True, enabled=True, context_limit=1_000_000),
    ModelConfig(provider="gemini", model_id="gemini-3.5-flash", tier=1, is_free=True, enabled=True, context_limit=1_000_000),
    # Tier 2 — OpenRouter free (tested working, fast)
    ModelConfig(provider="openrouter", model_id="nvidia/nemotron-3-nano-30b-a3b:free", tier=2, is_free=True, enabled=True, context_limit=256_000),
    ModelConfig(provider="openrouter", model_id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", tier=2, is_free=True, enabled=True, context_limit=256_000),
    # Tier 3 — OpenRouter free (tested working, medium)
    ModelConfig(provider="openrouter", model_id="nvidia/nemotron-3-ultra-550b-a55b:free", tier=3, is_free=True, enabled=True, context_limit=1_000_000),
    ModelConfig(provider="openrouter", model_id="nvidia/nemotron-3-super-120b-a12b:free", tier=3, is_free=True, enabled=True, context_limit=262_144),
    ModelConfig(provider="openrouter", model_id="poolside/laguna-xs-2.1:free", tier=3, is_free=True, enabled=True, context_limit=262_144),
    ModelConfig(provider="openrouter", model_id="dots-studio/dots-3-note-preview:free", tier=3, is_free=True, enabled=True, context_limit=512_000),
    # Tier 4 — OpenRouter free (tested working, slow)
    ModelConfig(provider="openrouter", model_id="nvidia/nemotron-nano-9b-v2:free", tier=4, is_free=True, enabled=True, context_limit=128_000),
    ModelConfig(provider="openrouter", model_id="cohere/north-mini-code:free", tier=4, is_free=True, enabled=True, context_limit=256_000),
    ModelConfig(provider="openrouter", model_id="nvidia/nemotron-3.5-lightning:free", tier=4, is_free=True, enabled=True, context_limit=1_000_000),
]

# Document types eligible for evidence extraction (by document_role)
EVIDENCE_ELIGIBLE_ROLES = {
    "primary_decision",
    "primary_evidence",
    "supporting_evidence",
}

# Document types excluded from extraction (by relevance)
EVIDENCE_EXCLUDED_RELEVANCE = {"exclude"}

# Fields to extract by document type (can be overridden per document)
EVIDENCE_FIELDS_BY_DOC_TYPE = {
    "final_guidance": [
        "recommendation",
        "patient_population",
        "intervention",
        "comparator",
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "resource_use",
        "uncertainty",
        "evidence_duration",
        "commercial_arrangement",
    ],
    "final_appraisal_determination": [
        "recommendation",
        "patient_population",
        "intervention",
        "comparator",
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "resource_use",
        "uncertainty",
        "evidence_duration",
        "commercial_arrangement",
    ],
    "appraisal_consultation_document": [
        "recommendation",
        "patient_population",
        "intervention",
        "comparator",
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "uncertainty",
    ],
    "committee_papers": [
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "resource_use",
        "uncertainty",
        "subgroup_information",
        "real_world_evidence",
    ],
    "evidence_review": [
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "resource_use",
        "uncertainty",
        "subgroup_information",
        "real_world_evidence",
        "evidence_duration",
    ],
    "company_submission": [
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "resource_use",
        "uncertainty",
        "subgroup_information",
        "real_world_evidence",
        "evidence_duration",
        "commercial_arrangement",
    ],
    "draft_guidance": [
        "recommendation",
        "patient_population",
        "intervention",
        "comparator",
        "clinical_effectiveness",
        "magnitude_of_benefit",
        "economic_evidence",
        "icer",
        "costs",
        "uncertainty",
    ],
    "final_scope": [
        "patient_population",
        "intervention",
        "comparator",
    ],
    "draft_scope": [
        "patient_population",
        "intervention",
        "comparator",
    ],
    "resource_impact": [
        "costs",
        "resource_use",
        "economic_evidence",
    ],
    "implementation_support": [
        "resource_use",
        "costs",
        "patient_population",
    ],
    "equality_impact_assessment": [
        "patient_population",
        "subgroup_information",
    ],
    "stakeholder_comments": [
        "clinical_effectiveness",
        "economic_evidence",
        "uncertainty",
        "subgroup_information",
    ],
    "project_information": [],
    "information_for_public": [],
    "administrative": [],
    "research": [],
    "statistical_data": [
        "clinical_effectiveness",
        "magnitude_of_benefit",
    ],
    "methodology_rules": [],
    "other": [],
    "unknown": [],
}


def any_source_dir_exists() -> bool:
    return any(SOURCE_DIR_NAMES[i] and (PROJECT_ROOT / SOURCE_DIR_NAMES[i]).is_dir() for i in range(len(SOURCE_DIR_NAMES)))


def resolve_source_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the source directory to scan.

    Precedence: explicit argument (relative paths resolve against the project
    root), then the first configured source directory that exists, then the
    default path.
    """
    if explicit is not None:
        p = Path(explicit)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p
    for name in SOURCE_DIR_NAMES:
        p = PROJECT_ROOT / name
        if p.is_dir():
            return p
    return DEFAULT_SOURCE_DIR


# =============================================================================
# Milestone 2.5: Classification Verification Configuration
# =============================================================================
# Model names must stay configurable; no specific Gemini model is assumed to
# always exist. Empty secondary/judge values fall back to the primary model.
GEMINI_PRIMARY_MODEL = os.getenv("GEMINI_PRIMARY_MODEL", "")
GEMINI_SECONDARY_MODEL = os.getenv("GEMINI_SECONDARY_MODEL", "")
GEMINI_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "")

# Rate limiting / resilience for verification calls.
GEMINI_REQUEST_DELAY_SECONDS = float(os.getenv("GEMINI_REQUEST_DELAY_SECONDS", "1.0"))
VERIFICATION_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
VERIFICATION_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "120"))

# Verification strategy thresholds.
# Tier 1 (single model): high deterministic confidence, no review flags.
# Tier 2 (primary + secondary): lower confidence or ambiguous metadata.
# Tier 3 (multi-model + judge on disagreement): review/conflict/unknown cases.
VERIFICATION_TIER1_CONFIDENCE = float(os.getenv("VERIFICATION_TIER1_CONFIDENCE", "0.8"))

# Context selection limits (compact prompts/responses).
VERIFICATION_MAX_PAGES = int(os.getenv("VERIFICATION_MAX_PAGES", "6"))
VERIFICATION_MAX_CHARS_PER_PAGE = int(os.getenv("VERIFICATION_MAX_CHARS_PER_PAGE", "1500"))


def validate_verification_config() -> tuple[bool, str | None]:
    """Validate configuration required before Gemini verification calls.

    Returns:
        (is_valid, error_message)
    """
    if not GEMINI_API_KEY:
        return False, "GEMINI_API_KEY not set in environment or .env file"
    if not GEMINI_PRIMARY_MODEL:
        return False, (
            "GEMINI_PRIMARY_MODEL not set. Add it to .env "
            "(e.g. GEMINI_PRIMARY_MODEL=gemini-flash-latest)"
        )
    return True, None


def resolve_secondary_model() -> str:
    """Secondary verifier model, falling back to the primary when unset."""
    return GEMINI_SECONDARY_MODEL or GEMINI_PRIMARY_MODEL


def resolve_judge_model() -> str:
    """Judge model, falling back to secondary then primary when unset."""
    return GEMINI_JUDGE_MODEL or GEMINI_SECONDARY_MODEL or GEMINI_PRIMARY_MODEL


def validate_gemini_config() -> tuple[bool, str | None]:
    """Validate Gemini API configuration.

    Returns:
        (is_valid, error_message)
    """
    if not GEMINI_API_KEY:
        return False, "GEMINI_API_KEY not set in environment or .env file"
    return True, None


def validate_openrouter_config() -> tuple[bool, str | None]:
    """Validate OpenRouter API configuration.

    Returns:
        (is_valid, error_message)
    """
    if not OPENROUTER_API_KEY:
        return False, "OPENROUTER_API_KEY not set in environment or .env file"
    return True, None


def validate_model_registry() -> tuple[bool, str | None]:
    """Validate that all models in the registry are free.

    Returns:
        (is_valid, error_message)
    """
    for m in MODEL_REGISTRY:
        if not m.is_free:
            return False, f"Model {m.model_id} is not marked as free"
        if m.provider == "openrouter" and not m.model_id.endswith(":free"):
            return False, f"OpenRouter model {m.model_id} missing :free suffix"
    return True, None
