"""LanceDB schema and deterministic index construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hta_predictor.config import EMBEDDING_MODEL

from .lancedb_store import hashing_embedding

SCHEMA_VERSION = "1.0"


def _sanitize_appraisal_case(row: dict[str, Any]) -> dict[str, Any]:
    """Convert AppraisalCase to Arrow-safe format for LanceDB storage.

    Removes:
    - raw_record: Large nested dict not needed for retrieval
    - source_references: Complex tuple of dicts not needed for retrieval

    Converts:
    - comorbidities / comparator: tuple -> list (Arrow-safe)
    - restriction_labels / restriction_components: tuple -> JSON string, so an
      empty tuple does not force Arrow to infer a null-typed list column. These
      carry the historical NICE outcome for a precedent and MUST survive
      indexing (NOVA hardening FIX 1.3); they are decoded again on read.
    """
    safe = dict(row)

    # Remove fields not needed for retrieval and problematic for Arrow
    safe.pop("raw_record", None)
    safe.pop("source_references", None)

    # Convert tuples to lists for Arrow compatibility
    for field in ("comorbidities", "comparator"):
        if field in safe and isinstance(safe[field], tuple):
            safe[field] = list(safe[field])

    # JSON-encode variable-length string lists that may be empty
    for field in ("restriction_labels", "restriction_components"):
        safe[field] = json.dumps(list(safe.get(field) or []))

    return safe


def _sanitize_evidence_passage(row: dict[str, Any]) -> dict[str, Any]:
    """Convert EvidencePassage to Arrow-safe format for LanceDB storage.
    
    Converts:
    - driver_tags: tuple to list
    - retrieval: dict to JSON string (avoid mixed-type dict storage)
    """
    safe = dict(row)
    
    # Convert tuple to list
    if "driver_tags" in safe and isinstance(safe["driver_tags"], tuple):
        safe["driver_tags"] = list(safe["driver_tags"])
    
    # Serialize dict to JSON string to avoid mixed-type dict issues in Arrow
    if "retrieval" in safe and isinstance(safe["retrieval"], dict):
        safe["retrieval"] = json.dumps(safe["retrieval"])
    
    return safe


def build_lancedb_index(uri: str | Path, cases: list[Any], passages: list[Any], *, dimensions: int = 128) -> dict[str, Any]:
    """Build both tables in a temporary database and activate them atomically."""
    try:
        import lancedb
    except ImportError as exc:
        raise ImportError("build_lancedb_index requires the optional 'lancedb' dependency") from exc
    root = Path(uri)
    temporary = root.with_name(root.name + ".tmp")
    if temporary.exists():
        import shutil
        shutil.rmtree(temporary)
    db = lancedb.connect(str(temporary))
    
    # Materialize case rows with Arrow-safe sanitization
    case_rows = []
    for case in cases:
        row = dict(case.__dict__) if hasattr(case, "__dict__") else dict(case)
        row = _sanitize_appraisal_case(row)
        case_rows.append(row)
    
    # Materialize passage rows with Arrow-safe sanitization and embeddings
    passage_rows = []
    for passage in passages:
        row = dict(passage.__dict__) if hasattr(passage, "__dict__") else dict(passage)
        row = _sanitize_evidence_passage(row)
        row["vector"] = hashing_embedding(row.get("text", ""), dimensions)
        passage_rows.append(row)

    # Opt-in genuine semantic vectors (NOVA hardening FIX 3.1). Only runs when a
    # semantic embedding provider is explicitly selected AND available; the
    # default build stays offline/deterministic with hashing vectors only.
    semantic_model = None
    try:
        from .embeddings import get_embedding_provider

        provider = get_embedding_provider()
        if getattr(provider, "is_semantic", False) and passage_rows:
            vectors = provider.embed([r.get("text", "") for r in passage_rows])
            for r, vec in zip(passage_rows, vectors):
                r["vector_semantic"] = list(vec)
            semantic_model = provider.name
    except Exception:  # pragma: no cover - never fail the build over embeddings
        semantic_model = None

    db.create_table("appraisal_cases", data=case_rows, mode="overwrite")
    db.create_table("evidence_chunks", data=passage_rows, mode="overwrite")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "dimensions": dimensions,
        "semantic_embedding_model": semantic_model,
    }
    (temporary / "retrieval_metadata.json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    if root.exists():
        import shutil
        shutil.rmtree(root)
    temporary.replace(root)
    return metadata
