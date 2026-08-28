from __future__ import annotations

import json
from pathlib import Path

import pytest

from hta_predictor.reasoning.schema import ReasoningOutput
from hta_predictor.retrieval.contracts import EvidencePacket
from pipeline.orchestrator import ensure_lancedb_index, retrieve_evidence, reason_over_packet


pytest.importorskip("lancedb")


def test_real_canonical_lancedb_retrieval_and_reasoning(tmp_path):
    root = Path(__file__).resolve().parents[2]
    index = tmp_path / "lancedb_real"
    metadata = ensure_lancedb_index(index, root=root, force=True)

    assert metadata["cases"] == 5
    assert metadata["passages"] > 0

    asset = json.loads((root / "examples" / "asset_input.json").read_text(encoding="utf-8"))
    packet = retrieve_evidence(asset, index_path=index, root=root)

    validated_packet = EvidencePacket.model_validate(packet.model_dump(mode="json"))
    assert len(validated_packet.precedents) == 5
    assert validated_packet.retrieved_evidence
    assert validated_packet.knowledge_base.case_table == "appraisal_cases"
    assert validated_packet.knowledge_base.evidence_table == "evidence_chunks"

    output = reason_over_packet(validated_packet, use_mock=True)
    validated_output = ReasoningOutput.model_validate(output.model_dump(mode="json"))

    assert validated_output.request_id == validated_packet.request_id
    assert validated_output.precedent_comparison.closest_precedent_case_id
    assert validated_output.preliminary_recommendation
