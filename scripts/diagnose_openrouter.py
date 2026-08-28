#!/usr/bin/env python
"""Diagnostic script to test OpenRouter free models directly."""

import json
import os
import sys
import time

import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL


TEST_PROMPT = """Extract evidence from this text:

"Liraglutide is recommended for adults with BMI >= 35. The ICER is £11,293 per QALY."

Output a JSON array:
[
  {
    "field": "field_name",
    "value": "extracted value",
    "page": 1,
    "quote": "verbatim quote",
    "confidence": 0.9
  }
]"""

SYSTEM_PROMPT = "You are an HTA evidence extraction assistant. Output structured JSON only."

MODELS_TO_TEST = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-31b-it:free",
    "dots-studio/dots-3-note-preview:free",
]


def test_model(model_id: str, use_json_mode: bool = True) -> dict:
    """Test a single model with a simple extraction prompt."""
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TEST_PROMPT},
    ]

    payload = {
        "model": model_id,
        "messages": messages,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}

    result = {
        "model": model_id,
        "json_mode": use_json_mode,
        "status": "unknown",
        "response_text": "",
        "parsed": None,
        "error": None,
        "latency": 0,
    }

    start = time.time()
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        result["latency"] = time.time() - start
        result["status_code"] = response.status_code

        if response.status_code != 200:
            result["status"] = "error"
            result["error"] = f"HTTP {response.status_code}: {response.text[:300]}"
            return result

        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        result["response_text"] = content[:500]

        if not content:
            result["status"] = "empty"
            result["error"] = "Empty response"
            return result

        # Try to parse JSON
        parsed = json.loads(content)
        result["parsed"] = parsed
        result["status"] = "success"

    except json.JSONDecodeError as e:
        result["status"] = "json_error"
        result["error"] = f"JSON parse failed: {e}"
    except requests.exceptions.Timeout:
        result["status"] = "timeout"
        result["error"] = "Request timed out"
    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"

    return result


def main():
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set")
        return 1

    print(f"API Key: {OPENROUTER_API_KEY[:8]}...")
    print(f"Base URL: {OPENROUTER_BASE_URL}")
    print()

    for model_id in MODELS_TO_TEST:
        print(f"{'='*60}")
        print(f"Testing: {model_id}")
        print(f"{'='*60}")

        # Test with JSON mode
        print(f"\n  [1] With response_format=json_object:")
        r1 = test_model(model_id, use_json_mode=True)
        print(f"      Status: {r1['status']} ({r1['latency']:.1f}s)")
        if r1.get("status_code"):
            print(f"      HTTP: {r1['status_code']}")
        if r1.get("error"):
            print(f"      Error: {r1['error']}")
        if r1.get("response_text"):
            print(f"      Response: {r1['response_text'][:200]}...")
        if r1.get("parsed"):
            print(f"      Parsed: {json.dumps(r1['parsed'], indent=2)[:300]}")

        # Test without JSON mode
        print(f"\n  [2] Without response_format:")
        r2 = test_model(model_id, use_json_mode=False)
        print(f"      Status: {r2['status']} ({r2['latency']:.1f}s)")
        if r2.get("error"):
            print(f"      Error: {r2['error']}")
        if r2.get("response_text"):
            print(f"      Response: {r2['response_text'][:200]}...")
        if r2.get("parsed"):
            print(f"      Parsed: {json.dumps(r2['parsed'], indent=2)[:300]}")

        print()


if __name__ == "__main__":
    raise SystemExit(main())
