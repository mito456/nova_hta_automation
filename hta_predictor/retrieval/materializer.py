"""Compatibility wrapper for canonical record materialization.

Canonical processing now lives in :mod:`hta_predictor.processing.materialization`.
"""

from hta_predictor.processing.materialization import (
    CORE_FIELDS,
    PRE_DECISION_STAGES,
    deterministic_chunk_id,
    materialize,
    materialize_rows,
)

__all__ = [
    "CORE_FIELDS",
    "PRE_DECISION_STAGES",
    "deterministic_chunk_id",
    "materialize",
    "materialize_rows",
]
