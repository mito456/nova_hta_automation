"""Shared fixtures for Workstream 4 (reasoning verification) tests.

Everything here is offline: the EvidencePacket comes from the checked-in sample,
the ReasoningOutput comes from the deterministic WS3 mock agent, and the WS4
critic is always run in mock mode. No Gemini calls.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from hta_predictor.reasoning import EvidencePacket, ReasoningAgent
from hta_predictor.reasoning.schema import ReasoningOutput

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_evidence_packet.json"


@pytest.fixture
def packet_dict() -> dict:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture
def base_packet(packet_dict) -> EvidencePacket:
    return EvidencePacket.model_validate(packet_dict)


@pytest.fixture
def base_reasoning(base_packet) -> ReasoningOutput:
    return ReasoningAgent(use_mock=True).run(base_packet)


@pytest.fixture
def reasoning_dict(base_reasoning) -> dict:
    return base_reasoning.model_dump(mode="json")


@pytest.fixture
def rebuild_reasoning():
    """Return a callable that validates a (mutated) reasoning dict back into a ReasoningOutput."""

    def _rebuild(data: dict) -> ReasoningOutput:
        return ReasoningOutput.model_validate(copy.deepcopy(data))

    return _rebuild
