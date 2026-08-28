import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hta_predictor.retrieval.contracts import EvidencePacket


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "lancedb_test"
ASSET = ROOT / "asset_input.json"


def test_real_lancedb_demo_generates_valid_packet(tmp_path):
    if shutil.which(sys.executable) is None:
        pytest.skip("Python executable is unavailable")
    try:
        import lancedb  # noqa: F401
    except ImportError:
        pytest.skip("LanceDB is not installed in the active test environment")
    if not INDEX.exists():
        pytest.skip("data/lancedb_test is not available")

    output = tmp_path / "packet.json"
    result = subprocess.run(
        [sys.executable, "scripts/retrieve_example.py", "--index", str(INDEX), "--asset", str(ASSET), "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    packet = EvidencePacket.model_validate_json(output.read_text(encoding="utf-8"))
    assert packet.asset.asset_name == "Project ABC-123"
    assert packet.asset.icer.value is None
    assert packet.asset.icer.status == "not_available"
    assert packet.precedents
    assert packet.retrieved_evidence
    assert packet.model_dump_json()
    assert not result.stderr