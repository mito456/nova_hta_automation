"""Ingestion boundary for source discovery, extraction, classification, and verification.

The original implementation remains in stable top-level modules; this package
groups those public APIs without duplicating behavior.
"""

from hta_predictor.classification import ClassifiedDocument, ClassificationReport, run_classification
from hta_predictor.evidence_pipeline import run_extraction_pipeline
from hta_predictor.pipeline import run_pipeline as run_ingestion_pipeline
from hta_predictor.scanner import scan_directory
from hta_predictor.verification_engine import VerificationEngine

__all__ = [
    "ClassifiedDocument",
    "ClassificationReport",
    "VerificationEngine",
    "run_classification",
    "run_extraction_pipeline",
    "run_ingestion_pipeline",
    "scan_directory",
]
