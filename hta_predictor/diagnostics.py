"""Terminal-only diagnostic logging for one Streamlit pipeline execution.

Everything here writes to **stderr** through the standard :mod:`logging` module
so that a run launched with ``python -m streamlit run app.py`` can be traced from
the PowerShell/terminal window. Nothing in this module touches Streamlit — no
``st.write`` / ``st.info`` / ``st.error`` / logging panel. The Streamlit UI is
left visually unchanged.

The trace is meant to read top-to-bottom as:

    [RUN <id>]
    [CONFIG] ...
    [WS2] retrieval ...
    [WS3] Gemini request START / attempt=N / [GEMINI] ... / RETRY / SUCCESS|FINAL FAILURE
    [WS4] Gemini request START / ...              (same shape as WS3)
    [RUN <id>] COMPLETE final_status=...
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime
from typing import Any

LOGGER_NAME = "hta.diag"
_HANDLER_FLAG = "_hta_diag_handler"


def get_logger() -> logging.Logger:
    """Return the shared diagnostics logger, configured once for stderr.

    Idempotent: safe to call on every Streamlit rerun. The logger does not
    propagate to the root logger, so Streamlit's own logging configuration
    never double-prints these lines and never routes them into the UI.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not any(getattr(h, _HANDLER_FLAG, False) for h in logger.handlers):
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        setattr(handler, _HANDLER_FLAG, True)
        logger.addHandler(handler)

    return logger


def new_run_id() -> str:
    """A short, human-scannable id for one end-to-end pipeline execution."""
    return f"{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"


def log_run_header(log: logging.Logger, run_id: str) -> None:
    log.info("")
    log.info("=" * 72)
    log.info("[RUN %s]", run_id)


def _mask_key(key: str | None) -> tuple[bool, str, int]:
    """(present, redacted, length) for an API key — the key itself, and any
    substring of it, is never logged (NOVA hardening: no secrets in logs)."""
    if not key:
        return False, "", 0
    return True, "<redacted>", len(key)


def log_gemini_config(log: logging.Logger) -> None:
    """Emit the ``[CONFIG]`` block from the resolved Gemini configuration."""
    from . import config

    present, redacted, length = _mask_key(config.GEMINI_API_KEY)
    log.info("[CONFIG] model=%s", config.GEMINI_MODEL)
    log.info("[CONFIG] fallback_chain=%s", ",".join(config.GEMINI_MODELS))
    log.info(
        "[CONFIG] api_key_present=%s value=%s length=%s",
        present,
        redacted if present else "n/a",
        length,
    )
    log.info("[CONFIG] max_retries=%s", config.GEMINI_MAX_RETRIES)
    log.info("[CONFIG] retry_delay=%ss", config.GEMINI_RETRY_DELAY_SECONDS)
    log.info("[CONFIG] timeout=%ss", config.GEMINI_TIMEOUT_SECONDS)
    log.info("[CONFIG] temperature=%s", config.GEMINI_TEMPERATURE)


def describe_api_error(exc: BaseException) -> dict[str, Any]:
    """Best-effort structured view of a Gemini/transport exception.

    Understands ``google.genai.errors.APIError`` (``.code`` / ``.status`` /
    ``.message`` / ``.details``) by duck typing, including the ``google.rpc``
    ``QuotaFailure`` / ``RetryInfo`` detail entries carried by a 429. Falls back
    to the exception type and message for anything else.
    """
    out: dict[str, Any] = {
        "error": type(exc).__name__,
        "message": (str(exc)[:500] or None),
        "http_status": None,
        "quota_metric": None,
        "quota_id": None,
        "quota_value": None,
        "retry_delay": None,
    }

    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None)
    if isinstance(code, int):
        out["http_status"] = code
    if status:
        out["error"] = str(status)
    if message:
        out["message"] = str(message)[:500]

    details = getattr(exc, "details", None)
    err: Any = None
    detail_list: list[Any] = []
    if isinstance(details, dict):
        err = details.get("error", details)
        if isinstance(err, dict):
            detail_list = err.get("details") or []
            if out["http_status"] is None and isinstance(err.get("code"), int):
                out["http_status"] = err["code"]
            if not status and err.get("status"):
                out["error"] = str(err["status"])
            if not message and err.get("message"):
                out["message"] = str(err["message"])[:500]
    elif isinstance(details, list):
        detail_list = details

    for entry in detail_list:
        if not isinstance(entry, dict):
            continue
        etype = str(entry.get("@type", ""))
        if etype.endswith("QuotaFailure"):
            violations = entry.get("violations") or []
            if violations and isinstance(violations[0], dict):
                v = violations[0]
                out["quota_metric"] = v.get("quotaMetric") or v.get("quota_metric")
                out["quota_id"] = v.get("quotaId") or v.get("quota_id")
                out["quota_value"] = v.get("quotaValue") or v.get("quota_value")
        elif etype.endswith("RetryInfo"):
            out["retry_delay"] = entry.get("retryDelay") or entry.get("retry_delay")

    return out


def log_api_error(log: logging.Logger, tag: str, exc: BaseException, *, elapsed: float | None = None) -> None:
    """Log a ``[GEMINI] request FAILED`` block for ``exc``.

    ``tag`` is the bracket label to use (normally ``"GEMINI"``).
    """
    info = describe_api_error(exc)
    log.info("[%s] request FAILED", tag)
    if elapsed is not None:
        log.info("[%s] elapsed=%.2fs", tag, elapsed)
    log.info("[%s] status=%s", tag, info["http_status"] if info["http_status"] is not None else "n/a")
    log.info("[%s] error=%s", tag, info["error"])
    if info["message"]:
        log.info("[%s] message=%s", tag, info["message"])
    if info["quota_metric"] is not None:
        log.info("[%s] quota_metric=%s", tag, info["quota_metric"])
    if info["quota_id"] is not None:
        log.info("[%s] quota_id=%s", tag, info["quota_id"])
    if info["quota_value"] is not None:
        log.info("[%s] quota_value=%s", tag, info["quota_value"])
    if info["retry_delay"] is not None:
        log.info("[%s] retry_delay=%s", tag, info["retry_delay"])
