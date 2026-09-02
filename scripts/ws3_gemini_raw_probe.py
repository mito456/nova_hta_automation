"""Raw (no-SDK) HTTP/1.1 probe of the Gemini REST endpoints.

Uses the stdlib http.client directly - the same path that already succeeds for
models.list / models.get / countTokens - to isolate whether ':generateContent'
specifically is being filtered vs. a problem inside google.generativeai.

    python scripts/ws3_gemini_raw_probe.py             # countTokens only (NO generation quota)
    python scripts/ws3_gemini_raw_probe.py --generate  # also one minimal :generateContent (~1-10 tokens quota)

Every call is hard-bounded (default 20s). Reads the key from hta_predictor.config.
"""

from __future__ import annotations

import argparse
import http.client
import json
import ssl
import time

from hta_predictor.config import GEMINI_API_KEY as KEY, GEMINI_MODEL as MODEL

HOST = "generativelanguage.googleapis.com"


def call(method: str, path: str, body: dict | None, timeout: int) -> None:
    t = time.monotonic()
    label = f"{method} .../{path.split('/')[-1].split('?')[0]}"
    try:
        conn = http.client.HTTPSConnection(HOST, 443, timeout=timeout, context=ssl.create_default_context())
        headers = {"User-Agent": "raw-probe/1.0"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read(500)
        print(f"{label:34s} -> {resp.status} in {time.monotonic() - t:5.2f}s  {raw[:240]!r}")
        conn.close()
    except Exception as exc:  # noqa: BLE001
        print(f"{label:34s} -> FAIL in {time.monotonic() - t:5.2f}s  {type(exc).__name__}: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="also send one minimal :generateContent (uses quota)")
    ap.add_argument("--timeout", type=int, default=20)
    args = ap.parse_args()

    print(f"host={HOST}  model={MODEL}  key={KEY[:5]}...{len(KEY)}\n")

    call("GET", f"/v1beta/models/{MODEL}?key={KEY}", None, args.timeout)
    call("POST", f"/v1beta/models/{MODEL}:countTokens?key={KEY}",
         {"contents": [{"parts": [{"text": "hello world"}]}]}, args.timeout)

    if args.generate:
        print("\n--- decisive test: minimal :generateContent (raw HTTP/1.1, no SDK) ---")
        call("POST", f"/v1beta/models/{MODEL}:generateContent?key={KEY}",
             {"contents": [{"parts": [{"text": 'Reply with exactly {"ok":true}'}]}],
              "generationConfig": {"maxOutputTokens": 10, "temperature": 0}},
             args.timeout)
        print("\nread:  200 fast   -> ':generateContent' reachable; the hang is inside google.generativeai")
        print("       FAIL/timeout -> ':generateContent' is being filtered at the network edge")
    else:
        print("\n(countTokens OK + models.get OK = host/key fine; rerun with --generate for the decisive check)")


if __name__ == "__main__":
    main()
