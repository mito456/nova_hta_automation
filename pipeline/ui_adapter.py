"""Upload-facing orchestration helpers for the Streamlit HTA UI.

The UI calls these helpers instead of reaching into ingestion, retrieval, or
reasoning internals directly. JSON uploads are treated as AssetInput payloads.
PDF/DOCX uploads are passed through the existing ingestion pipeline and then
converted into a conservative minimal AssetInput from the ingested text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Literal

from hta_predictor.config import PROJECT_ROOT
from hta_predictor.diagnostics import (
    get_logger,
    log_gemini_config,
    log_run_header,
    new_run_id,
)
from hta_predictor.pipeline import run_pipeline as run_ingestion_pipeline
from hta_predictor.retrieval.contracts import AssetInput, EvidencePacket
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.reasoning import ReasoningOutput
from hta_predictor.reasoning_verification import VerificationOutput
from pipeline.orchestrator import (
    ensure_lancedb_index,
    reason_over_packet,
    retrieve_evidence,
    verify_reasoning,
)

UploadStage = Literal[
    "Uploading",
    "Ingesting",
    "Processing",
    "Building/searching LanceDB",
    "Retrieving evidence",
    "Running reasoning",
    "Verifying reasoning",
    "Complete",
]


@dataclass(frozen=True)
class PreparedUpload:
    filename: str
    file_type: str
    saved_path: Path
    asset: AssetInput
    ingestion_output_dir: Path | None = None
    ingestion_report: dict[str, Any] | None = None
    extraction_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class UIAnalysisResult:
    prepared: PreparedUpload
    evidence_packet: EvidencePacket
    reasoning_output: ReasoningOutput
    verification_output: VerificationOutput
    index_metadata: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    # Run/provenance metadata (NOVA PART 11). Available to the frontend; not
    # required in the primary UI.
    provenance: dict[str, Any] = field(default_factory=dict)


def save_upload(filename: str, content: bytes, *, upload_root: Path | str | None = None) -> Path:
    """Persist an uploaded file under outputs/uploads and return its path."""
    safe_name = Path(filename).name
    if not safe_name:
        raise ValueError("uploaded file must have a filename")
    upload_root = Path(upload_root or PROJECT_ROOT / "outputs" / "uploads")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_dir = upload_root / stamp
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / safe_name
    target.write_bytes(content)
    return target


def prepare_upload(path: Path | str, *, workspace: Path | str | None = None) -> PreparedUpload:
    """Prepare an uploaded PDF, DOCX, or JSON file for the integrated pipeline."""
    path = Path(path)
    file_type = path.suffix.lower().lstrip(".")
    if file_type not in {"pdf", "docx", "json"}:
        raise ValueError("Only PDF, DOCX, and JSON uploads are supported")

    if file_type == "json":
        asset = _asset_from_json(path)
        return PreparedUpload(filename=path.name, file_type=file_type, saved_path=path, asset=asset)

    workspace = Path(workspace or PROJECT_ROOT / "outputs" / "streamlit_ingestion")
    run_id = f"{path.stem}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    source_dir = workspace / run_id / "source"
    output_dir = workspace / run_id / "data"
    source_dir.mkdir(parents=True, exist_ok=True)
    staged = source_dir / path.name
    if staged.resolve() != path.resolve():
        shutil.copy2(path, staged)

    report = run_ingestion_pipeline(source_dir, output_dir, force=True)
    pages = _read_jsonl(output_dir / "pages.jsonl")
    asset, notes = _asset_from_ingested_pages(path.name, pages)
    return PreparedUpload(
        filename=path.name,
        file_type=file_type,
        saved_path=path,
        asset=asset,
        ingestion_output_dir=output_dir,
        ingestion_report=report.as_json(),
        extraction_notes=notes,
    )


def run_uploaded_analysis(
    path: Path | str,
    *,
    workspace: Path | str | None = None,
    index_path: Path | str | None = None,
    use_mock_reasoning: bool | None = None,
    model: str | None = None,
    on_stage: Callable[[UploadStage], None] | None = None,
) -> UIAnalysisResult:
    """Run upload preparation, retrieval, and WS3 reasoning with stage callbacks.

    Emits a terminal-only diagnostic trace (stderr, via ``logging``) for the
    whole execution — run id, resolved Gemini config, and per-stage WS2/WS3/WS4
    markers. Nothing is written to the Streamlit UI.
    """
    log = get_logger()
    run_id = new_run_id()
    log_run_header(log, run_id)
    log.info(
        "[RUN %s] upload=%s mock_reasoning=%s model=%s",
        run_id,
        Path(path).name,
        use_mock_reasoning,
        model or "(config default)",
    )
    log_gemini_config(log)

    _stage(on_stage, "Uploading")
    _stage(on_stage, "Ingesting")
    log.info("[RUN %s] prepare/ingest START", run_id)
    prepared = prepare_upload(path, workspace=workspace)
    log.info("[RUN %s] prepare/ingest OK (type=%s)", run_id, prepared.file_type)

    _stage(on_stage, "Processing")
    asset = normalize_asset(prepared.asset)

    _stage(on_stage, "Building/searching LanceDB")
    index_metadata = ensure_lancedb_index(index_path)
    log.info("[RUN %s] lancedb index ready (rebuilt=%s)", run_id, index_metadata.get("rebuilt"))

    _stage(on_stage, "Retrieving evidence")
    log.info("[WS2] retrieval START")
    packet = retrieve_evidence(asset, index_path=index_path)
    log.info(
        "[WS2] retrieval SUCCESS cases=%s passages=%s",
        packet.retrieval_quality.cases_returned,
        packet.retrieval_quality.passages_returned,
    )

    _stage(on_stage, "Running reasoning")
    log.info("[WS3] reasoning START (mock=%s)", use_mock_reasoning)
    try:
        reasoning = reason_over_packet(packet, use_mock=use_mock_reasoning, model=model)
    except Exception as exc:  # noqa: BLE001 - trace, then let the caller handle it
        log.info("[WS3] reasoning FAILED: %s: %s", type(exc).__name__, exc)
        raise
    log.info(
        "[WS3] reasoning COMPLETE model=%s recommendation=%s",
        reasoning.model_used,
        _unwrap(reasoning.preliminary_recommendation.category),
    )

    _stage(on_stage, "Verifying reasoning")
    log.info("[WS4] verification START (mock=%s)", use_mock_reasoning)
    try:
        verification = verify_reasoning(
            packet, reasoning, use_mock=use_mock_reasoning, model=model
        )
    except Exception as exc:  # noqa: BLE001 - trace, then let the caller handle it
        log.info("[WS4] verification FAILED: %s: %s", type(exc).__name__, exc)
        raise
    log.info(
        "[WS4] verification COMPLETE status=%s critical_issues=%s",
        _unwrap(verification.overall_status),
        len(verification.critical_issues),
    )

    _stage(on_stage, "Complete")
    log.info(
        "[RUN %s] COMPLETE final_status=%s", run_id, _unwrap(verification.overall_status)
    )
    warnings = tuple(prepared.extraction_notes)
    requested_mode = "offline" if use_mock_reasoning else "live"
    provenance = {
        "run_id": run_id,
        "requested_mode": requested_mode,
        "actual_reasoning_provider": getattr(reasoning, "reasoning_provider", None)
        or ("mock" if reasoning.model_used == "mock" else "gemini"),
        "actual_reasoning_model": reasoning.model_used,
        "actual_verification_provider": getattr(verification, "verifier_provider", None)
        or ("mock" if verification.verifier_model_used == "mock" else "gemini"),
        "actual_verification_model": verification.verifier_model_used,
        "fallback_used": bool(getattr(reasoning, "fallback_used", False))
        or bool(getattr(verification, "fallback_used", False)),
        "fallback_reason": getattr(reasoning, "fallback_reason", None)
        or getattr(verification, "fallback_reason", None),
    }
    log.info("[RUN %s] provenance=%s", run_id, provenance)
    return UIAnalysisResult(
        prepared, packet, reasoning, verification, index_metadata, warnings, provenance
    )


def _unwrap(value: Any) -> Any:
    """Enum -> its ``.value``; anything else unchanged (for log formatting)."""
    return getattr(value, "value", value)


def _stage(callback: Callable[[UploadStage], None] | None, stage: UploadStage) -> None:
    if callback:
        callback(stage)


def _asset_from_json(path: Path) -> AssetInput:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "asset" in payload and "asset_name" not in payload:
        payload = payload["asset"]
    return normalize_asset(payload)


def _asset_from_ingested_pages(filename: str, pages: list[dict[str, Any]]) -> tuple[AssetInput, tuple[str, ...]]:
    text = "\n".join(str(page.get("text") or "") for page in pages)
    asset_data: dict[str, Any] = {
        "asset_name": _title_from_filename(filename),
        "target_population": _value(_find_population(text), "derived_from_ingested_text"),
        "mechanism": _value(_find_mechanism(text), "derived_from_ingested_text"),
        "bmi_threshold": _numeric(_find_bmi(text), "kg/m2", ">=", "derived_from_ingested_text"),
        "mean_weight_loss": _numeric(_find_percent(text), "percent", None, "derived_from_ingested_text"),
    }
    asset = normalize_asset(asset_data)
    notes = (
        "PDF/DOCX upload was parsed by the existing ingestion pipeline.",
        "No dedicated structured asset extractor exists yet for PDF/DOCX uploads; unavailable fields remain explicit.",
    )
    return asset, notes


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _title_from_filename(filename: str) -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return re.sub(r"\s+", " ", stem).title() or "Uploaded asset"


def _value(value: str | None, status: str) -> dict[str, Any]:
    if value:
        return {"value": value, "status": status}
    return {"value": None, "status": "not_available"}


def _numeric(value: float | None, unit: str, operator: str | None, status: str) -> dict[str, Any]:
    if value is None:
        return {"value": None, "unit": unit, "status": "not_available"}
    payload: dict[str, Any] = {"value": value, "unit": unit, "status": status}
    if operator:
        payload["operator"] = operator
    return payload


def _find_population(text: str) -> str | None:
    match = re.search(r"\b(adults? with [^\n.;]{8,180})", text, flags=re.IGNORECASE)
    return _clean_match(match)


def _find_mechanism(text: str) -> str | None:
    match = re.search(r"\b((?:GLP-1|GIP)[^\n.;]{0,80}(?:agonist|analogue|receptor)[^\n.;]{0,80})", text, flags=re.IGNORECASE)
    return _clean_match(match)


def _find_bmi(text: str) -> float | None:
    match = re.search(r"\bBMI\s*(?:of\s*)?(?:at least|>=|>|greater than or equal to|≥)\s*(\d{2}(?:\.\d+)?)", text, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def _find_percent(text: str) -> float | None:
    match = re.search(r"\b(\d{1,2}(?:\.\d+)?)\s*%\s*(?:mean\s*)?(?:weight\s*)?loss", text, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def _clean_match(match: re.Match[str] | None) -> str | None:
    if not match:
        return None
    return re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
