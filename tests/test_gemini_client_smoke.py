"""Isolated live smoke test for the migrated GeminiClient (google-genai SDK).

Skipped by default. Enable with a real key + an explicit opt-in so it never
spends quota in normal CI runs:

    $env:RUN_GEMINI_SMOKE="1"; python -m pytest tests/test_gemini_client_smoke.py -q -s

Sends one ~10-token JSON request to the configured model (gemini-flash-latest)
and asserts a dict/list comes back through generate_json unchanged in shape.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Importing config runs load_dotenv(), so a key in .env counts.
from hta_predictor import config as _cfg  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_GEMINI_SMOKE") != "1" or not _cfg.GEMINI_API_KEY,
    reason="set RUN_GEMINI_SMOKE=1 (and have GEMINI_API_KEY) to run the live Gemini smoke test",
)


def test_gemini_client_generate_json_roundtrip():
    from hta_predictor.llm_client import GeminiClient

    client = GeminiClient(model_id="gemini-flash-latest")
    assert client.provider == "gemini"
    assert client.model_id == "gemini-flash-latest"

    messages = [
        {"role": "system", "content": "You reply with one compact JSON object and nothing else."},
        {"role": "user", "content": 'Return exactly {"ok": true, "n": 1}'},
    ]
    result = client.generate_json(messages, timeout=45)

    assert isinstance(result, (dict, list)), f"expected parsed JSON, got {type(result)}"
    if isinstance(result, dict):
        assert result.get("ok") in (True, "true", 1), result
