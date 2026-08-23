"""Central configuration and project path resolution.

All paths inside the package resolve relative to the project root, never the
caller's current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional; env vars must be set externally

VERSION = "0.1.0"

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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "8192"))
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "120"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
GEMINI_RETRY_DELAY_SECONDS = float(os.getenv("GEMINI_RETRY_DELAY_SECONDS", "2.0"))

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
            "(e.g. GEMINI_PRIMARY_MODEL=gemini-2.5-flash)"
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