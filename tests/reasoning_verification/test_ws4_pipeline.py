"""run_pipeline WS4 wiring: `verify=True` flag and the `verify` mode.

Uses the real canonical LanceDB retrieval path (skips without lancedb) so the
EvidencePacket is the genuine WS2 contract shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("lancedb")

from hta_predictor.reasoning_verification import VerificationOutput  # noqa: E402
from pipeline.orchestrator import (  # noqa: E402
    ensure_lancedb_index,
    reason_over_packet,
    retrieve_evidence,
    run_pipeline,
)

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "examples" / "asset_input.json"


@pytest.fixture(scope="module")
def saved_pair(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ws4_pipeline")
    index = tmp / "lancedb"
    ensure_lancedb_index(index, root=ROOT, force=True)
    packet = retrieve_evidence(json.loads(ASSET.read_text(encoding="utf-8")), index_path=index, root=ROOT)
    reasoning = reason_over_packet(packet, use_mock=True)
    packet_path = tmp / "packet.json"
    reasoning_path = tmp / "reasoning.json"
    packet_path.write_text(json.dumps(packet.model_dump(mode="json")), encoding="utf-8")
    reasoning_path.write_text(json.dumps(reasoning.model_dump(mode="json")), encoding="utf-8")
    return tmp, index, packet_path, reasoning_path


def test_verify_mode_writes_verification_output(saved_pair):
    tmp, index, packet_path, reasoning_path = saved_pair
    out_dir = tmp / "out_verify_mode"
    result = run_pipeline(
        mode="verify",
        packet_path=packet_path,
        reasoning_path=reasoning_path,
        output_dir=out_dir,
        index_path=index,
        use_mock_reasoning=True,
        root=ROOT,
    )
    assert result.mode == "verify"
    assert result.verification_output is not None
    assert result.verification_output_path.exists()
    written = VerificationOutput.model_validate_json(result.verification_output_path.read_text("utf-8"))
    assert written == result.verification_output
    assert written.request_id == result.evidence_packet.request_id


def test_verify_flag_on_reasoning_only(saved_pair):
    tmp, index, packet_path, _reasoning_path = saved_pair
    out_dir = tmp / "out_flag"
    result = run_pipeline(
        mode="reasoning_only",
        packet_path=packet_path,
        output_dir=out_dir,
        index_path=index,
        use_mock_reasoning=True,
        verify=True,
        root=ROOT,
    )
    assert result.reasoning_output is not None
    assert result.verification_output is not None
    assert result.verification_output_path.exists()
    assert (out_dir / "verification_outputs").is_dir()


def test_no_verify_by_default(saved_pair):
    tmp, index, packet_path, _reasoning_path = saved_pair
    out_dir = tmp / "out_default"
    result = run_pipeline(
        mode="reasoning_only",
        packet_path=packet_path,
        output_dir=out_dir,
        index_path=index,
        use_mock_reasoning=True,
        root=ROOT,
    )
    assert result.verification_output is None
    assert result.verification_output_path is None
    assert not (out_dir / "verification_outputs").exists()
