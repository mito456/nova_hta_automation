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
from hta_predictor.pipeline import run_pipeline as run_ingestion_pipeline
from hta_predictor.retrieval.contracts import AssetInput, EvidencePacket
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.reasoning import ReasoningOutput
from pipeline.orchestrator import ensure_lancedb_index, reason_over_packet, retrieve_evidence

UploadStage = Literal[
    "Uploading",
    "Ingesting",
    "Processing",
    "Building/searching LanceDB",
    "Retrieving evidence",
    "Running reasoning",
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
    index_metadata: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)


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
    """Run upload preparation, retrieval, and WS3 reasoning with stage callbacks."""
    _stage(on_stage, "Uploading")
    _stage(on_stage, "Ingesting")
    prepared = prepare_upload(path, workspace=workspace)

    _stage(on_stage, "Processing")
    asset = normalize_asset(prepared.asset)

    _stage(on_stage, "Building/searching LanceDB")
    index_metadata = ensure_lancedb_index(index_path)

    _stage(on_stage, "Retrieving evidence")
    packet = retrieve_evidence(asset, index_path=index_path)

    _stage(on_stage, "Running reasoning")
    reasoning = reason_over_packet(packet, use_mock=use_mock_reasoning, model=model)

    _stage(on_stage, "Complete")
    warnings = tuple(prepared.extraction_notes)
    return UIAnalysisResult(prepared, packet, reasoning, index_metadata, warnings)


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
