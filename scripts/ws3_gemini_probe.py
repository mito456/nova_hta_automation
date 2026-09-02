"""Bounded connectivity/auth probe for the WS3 Gemini path.

Diagnostic only - does NOT touch production code and does NOT run the WS3
reasoning prompt. Sends a ~10-token request so we learn, with a hard wall-clock
ceiling, whether the hang is transport (gRPC), auth, or quota.

    python scripts/ws3_gemini_probe.py            # gRPC then REST, 45s cap each
    python scripts/ws3_gemini_probe.py --cap 20   # tighter ceiling

Each probe runs in a worker thread; if it does not return within --cap seconds
the main thread reports "HANG (exceeded cap)" and moves on (the worker is
abandoned, so let the process exit on its own).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _one_call(transport: str | None, call_timeout: int) -> str:
    import google.generativeai as genai
    from hta_predictor.config import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_TEMPERATURE

    if transport:
        genai.configure(api_key=GEMINI_API_KEY, transport=transport)
    else:
        genai.configure(api_key=GEMINI_API_KEY)

    model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config=genai.GenerationConfig(
            temperature=GEMINI_TEMPERATURE,
            response_mime_type="application/json",
        ),
    )
    resp = model.generate_content(
        ['Reply with this exact JSON and nothing else: {"ok": true}'],
        request_options={"timeout": call_timeout},
    )
    return (resp.text or "")[:120]


def probe(label: str, transport: str | None, cap: int) -> None:
    print(f"\n[{label}] transport={transport or 'default(grpc)'} cap={cap}s ...", flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_one_call, transport, cap - 3 if cap > 6 else cap)
        try:
            out = fut.result(timeout=cap)
            print(f"[{label}] OK in {time.monotonic() - start:5.1f}s  -> {out!r}", flush=True)
        except FTimeout:
            print(f"[{label}] HANG - no response within {cap}s (worker abandoned)", flush=True)
            ex._threads.clear()  # don't let the pool join the stuck worker on exit
        except Exception as exc:  # noqa: BLE001
            print(
                f"[{label}] ERROR in {time.monotonic() - start:5.1f}s  "
                f"{type(exc).__name__}: {str(exc)[:300]}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=45, help="hard wall-clock ceiling per probe (s)")
    args = ap.parse_args()

    key = os.environ.get("GEMINI_API_KEY")
    try:
        from hta_predictor.config import GEMINI_API_KEY as CFG_KEY

        key = key or CFG_KEY
    except Exception:  # noqa: BLE001
        pass
    print(f"key present: {bool(key)}  prefix: {key[:5] + '...' if key else 'NONE'}  len: {len(key) if key else 0}")

    probe("grpc", None, args.cap)
    probe("rest", "rest", args.cap)
    print("\nDiagnosis hints:")
    print("  both HANG      -> network egress to generativelanguage.googleapis.com blocked/proxied")
    print("  grpc HANG, rest OK/ERROR -> gRPC-specific stall; use transport='rest' for baseline")
    print("  fast ERROR 401/403/PERMISSION_DENIED -> API key wrong type (AQ.* is not an AI Studio key)")
    print("  fast ERROR 429/RESOURCE_EXHAUSTED   -> free-tier quota already spent today")
    os._exit(0)  # hard-exit so an abandoned stuck worker cannot keep the process alive


if __name__ == "__main__":
    main()
