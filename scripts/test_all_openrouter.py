#!/usr/bin/env python
"""Quick test all OpenRouter free models with 30s timeout."""

import json
import os
import sys
import time

import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hta_predictor.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL


TEST_MESSAGES = [
    {"role": "system", "content": "You are an HTA evidence extraction assistant. Output structured JSON only."},
    {"role": "user", "content": """Extract evidence from this text:

"Liraglutide is recommended for adults with BMI >= 35. The ICER is £11,293 per QALY."

Output a JSON array:
[
  {"field": "field_name", "value": "extracted value", "page": 1, "quote": "verbatim quote", "confidence": 0.9}
]"""},
]

ALL_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "dots-studio/dots-3-note-preview:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "z-ai/glm-5.2:free",
    "thinkingmachines/inkling:free",
    "thinkingmachines/inkling-small:free",
    "poolside/laguna-s-2.1:free",
    "poolside/laguna-xs-2.1:free",
    "cohere/north-mini-code:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "nvidia/nemotron-nano-9b-v2:free",
    "liquid/lfm-2.5-2.6b:free",
    "nvidia/nemotron-3.5-content-safety:free",
]

TIMEOUT = 30


def test_model(model_id: str) -> dict:
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": TEST_MESSAGES,
    }

    result = {"model": model_id, "status": "unknown", "latency": 0, "items": 0, "error": None}

    start = time.time()
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=TIMEOUT)
        result["latency"] = time.time() - start

        if response.status_code == 429:
            result["status"] = "rate_limited"
            result["error"] = "Rate limited"
            return result
        if response.status_code == 404:
            result["status"] = "not_found"
            result["error"] = "Model not found"
            return result
        if response.status_code >= 400:
            result["status"] = "error"
            result["error"] = f"HTTP {response.status_code}"
            return result

        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")

        if not content:
            result["status"] = "empty"
            return result

        parsed = json.loads(content)
        if isinstance(parsed, list):
            result["status"] = "ok"
            result["items"] = len(parsed)
        elif isinstance(parsed, dict):
            result["status"] = "ok"
            result["items"] = 1
        else:
            result["status"] = "bad_format"

    except requests.exceptions.Timeout:
        result["status"] = "timeout"
        result["latency"] = TIMEOUT
    except json.JSONDecodeError:
        result["status"] = "json_error"
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)[:100]

    return result


def main():
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set")
        return 1

    print(f"Testing {len(ALL_MODELS)} models with {TIMEOUT}s timeout each...")
    print(f"{'Model':<55} {'Status':<12} {'Latency':>8} {'Items':>5}")
    print("-" * 85)

    results = []
    for model_id in ALL_MODELS:
        r = test_model(model_id)
        results.append(r)
        status_icon = "OK" if r["status"] == "ok" else "FAIL"
        print(f"{status_icon} {model_id:<53} {r['status']:<12} {r['latency']:>6.1f}s {r['items']:>5}")
        if r.get("error"):
            print(f"  Error: {r['error']}")

    # Summary
    working = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] != "ok"]

    print(f"\n{'='*85}")
    print(f"Working: {len(working)}/{len(results)}")
    print(f"Failed:  {len(failed)}/{len(results)}")

    if working:
        print(f"\nWorking models (sorted by latency):")
        working.sort(key=lambda r: r["latency"])
        for r in working:
            print(f"  {r['model']:<55} {r['latency']:.1f}s  {r['items']} items")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
