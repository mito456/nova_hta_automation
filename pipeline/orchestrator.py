"""Single integration point for ingestion, retrieval, and reasoning."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Literal

from hta_predictor.config import DATA_DIR, LANCEDB_PATH, PROJECT_ROOT, RETRIEVAL_EMBEDDING_DIMENSIONS
from hta_predictor.pipeline import run_pipeline as run_ingestion_pipeline
from hta_predictor.processing.materialization import materialize_rows
from hta_predictor.reasoning import EvidencePacket as ReasoningEvidencePacket
from hta_predictor.reasoning import ReasoningAgent, ReasoningOutput
from hta_predictor.reasoning_verification import ReasoningVerifier, VerificationOutput
from hta_predictor.retrieval.contracts import AssetInput, EvidencePacket
from hta_predictor.retrieval.lancedb_setup import build_lancedb_index
from hta_predictor.retrieval.lancedb_store import LanceRetrievalStore
from hta_predictor.retrieval.orchestrator import retrieve

PipelineMode = Literal[
    "ingest_and_run", "retrieve_and_run", "reasoning_only", "full", "retrieve", "reasoning", "verify"
]


@dataclass(frozen=True)
class PipelineResult:
    mode: str
    evidence_packet: EvidencePacket | None = None
    reasoning_output: ReasoningOutput | None = None
    verification_output: VerificationOutput | None = None
    evidence_packet_path: Path | None = None
    reasoning_output_path: Path | None = None
    verification_output_path: Path | None = None
    index_path: Path | None = None


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _canonical_records(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    records_dir = root / "data" / "records"
    records = [_read_json(path) for path in sorted(records_dir.glob("*_extraction.json"))]
    classifications = _read_jsonl(root / "data" / "classification_verified.jsonl")
    pages = _read_jsonl(root / "data" / "pages.jsonl")
    documents = _read_jsonl(root / "data" / "documents.jsonl")
    return records, classifications, pages, documents


def ensure_lancedb_index(index_path: Path | str | None = None, *, root: Path | None = None, force: bool = False) -> dict[str, Any]:
    """Build the canonical LanceDB index from canonical extraction artifacts when needed."""
    root = (root or PROJECT_ROOT).resolve()
    index = Path(index_path) if index_path is not None else LANCEDB_PATH
    if not index.is_absolute():
        index = root / index
    if not force and (index / "appraisal_cases.lance").exists() and (index / "evidence_chunks.lance").exists():
        return {"index_path": str(index), "rebuilt": False}
    records, classifications, pages, documents = _canonical_records(root)
    cases, passages = materialize_rows(records, classifications, pages, documents)
    metadata = build_lancedb_index(index, cases, passages, dimensions=RETRIEVAL_EMBEDDING_DIMENSIONS)
    return {"index_path": str(index), "rebuilt": True, "cases": len(cases), "passages": len(passages), **metadata}


def retrieve_evidence(asset_input: dict[str, Any] | AssetInput, *, index_path: Path | str | None = None, root: Path | None = None) -> EvidencePacket:
    root = (root or PROJECT_ROOT).resolve()
    index = Path(index_path) if index_path is not None else LANCEDB_PATH
    if not index.is_absolute():
        index = root / index
    ensure_lancedb_index(index, root=root)
    asset = AssetInput.model_validate(asset_input)
    packet = retrieve(asset, LanceRetrievalStore(str(index)))
    return EvidencePacket.model_validate(packet.model_dump(mode="json"))


def reason_over_packet(packet_input: dict[str, Any] | EvidencePacket, *, use_mock: bool | None = None, model: str | None = None) -> ReasoningOutput:
    if isinstance(packet_input, EvidencePacket):
        payload = packet_input.model_dump(mode="json")
    else:
        payload = packet_input
    packet = ReasoningEvidencePacket.model_validate(payload)
    if use_mock is None:
        use_mock = not os.environ.get("GEMINI_API_KEY")
    output = ReasoningAgent(model=model, use_mock=use_mock).run(packet)
    return ReasoningOutput.model_validate(output.model_dump(mode="json"))


def verify_reasoning(
    packet_input: dict[str, Any] | EvidencePacket | ReasoningEvidencePacket,
    reasoning_input: dict[str, Any] | ReasoningOutput,
    *,
    use_mock: bool | None = None,
    model: str | None = None,
) -> VerificationOutput:
    """WS4: verify a WS3 ReasoningOutput against its EvidencePacket.

    Independent critic only — never regenerates an assessment and never mutates
    either input. ``use_mock`` defaults to the deterministic mock critic unless a
    ``GEMINI_API_KEY`` is present, mirroring ``reason_over_packet``.
    """
    if isinstance(packet_input, (EvidencePacket, ReasoningEvidencePacket)):
        packet_payload = packet_input.model_dump(mode="json")
    else:
        packet_payload = packet_input
    packet = ReasoningEvidencePacket.model_validate(packet_payload)

    if isinstance(reasoning_input, ReasoningOutput):
        reasoning = reasoning_input
    else:
        reasoning = ReasoningOutput.model_validate(reasoning_input)

    if use_mock is None:
        use_mock = not os.environ.get("GEMINI_API_KEY")
    output = ReasoningVerifier(model=model, use_mock=use_mock).verify(packet, reasoning)
    return VerificationOutput.model_validate(output.model_dump(mode="json"))


def run_pipeline(
    asset_input: dict[str, Any] | AssetInput | None = None,
    *,
    asset_path: Path | str | None = None,
    packet_path: Path | str | None = None,
    reasoning_path: Path | str | None = None,
    mode: PipelineMode = "retrieve_and_run",
    index_path: Path | str | None = None,
    output_dir: Path | str = PROJECT_ROOT / "outputs",
    source_dir: Path | str | None = None,
    force_ingest: bool = False,
    rebuild_index: bool = False,
    use_mock_reasoning: bool | None = None,
    verify: bool = False,
    model: str | None = None,
    root: Path | None = None,
) -> PipelineResult:
    """Run the integrated pipeline.

    Modes:
    - ingest_and_run/full: refresh ingestion artifacts, rebuild the index, retrieve, reason.
    - retrieve_and_run: build/reuse the index, retrieve, reason.
    - retrieve: build/reuse the index and return/write an EvidencePacket.
    - reasoning_only/reasoning: load a saved EvidencePacket and reason over it.
    - verify: load a saved EvidencePacket + ReasoningOutput and run WS4 verification only.

    ``verify=True`` additionally runs WS4 verification after any reasoning step and
    writes a VerificationOutput. It is off by default; existing modes are unchanged
    when it is not set.
    """
    root = (root or PROJECT_ROOT).resolve()
    output_root = Path(output_dir)
    if not output_root.is_absolute():
        output_root = root / output_root
    index = Path(index_path) if index_path is not None else LANCEDB_PATH
    if not index.is_absolute():
        index = root / index

    if mode == "full":
        mode = "ingest_and_run"
    if mode == "reasoning":
        mode = "reasoning_only"

    if mode == "ingest_and_run":
        run_ingestion_pipeline(source_dir, DATA_DIR, force=force_ingest)
        rebuild_index = True

    packet: EvidencePacket | None = None
    packet_out: Path | None = None
    reasoning: ReasoningOutput | None = None
    reasoning_out: Path | None = None
    verification: VerificationOutput | None = None
    verification_out: Path | None = None

    def _write_verification(request_id: str, result: VerificationOutput) -> Path:
        return _write_json(
            output_root / "verification_outputs" / f"{request_id}-{_timestamp()}.json",
            result.model_dump(mode="json"),
        )

    if mode == "verify":
        if packet_path is None or reasoning_path is None:
            raise ValueError("packet_path and reasoning_path are required for verify mode")
        packet = EvidencePacket.model_validate(_read_json(Path(packet_path)))
        reasoning = ReasoningOutput.model_validate(_read_json(Path(reasoning_path)))
        verification = verify_reasoning(
            packet, reasoning, use_mock=use_mock_reasoning, model=model
        )
        verification_out = _write_verification(packet.request_id, verification)
        return PipelineResult(
            mode=mode,
            evidence_packet=packet,
            reasoning_output=reasoning,
            verification_output=verification,
            verification_output_path=verification_out,
            index_path=index,
        )

    if mode in {"retrieve_and_run", "ingest_and_run", "retrieve"}:
        if asset_input is None:
            if asset_path is None:
                raise ValueError("asset_input or asset_path is required for retrieval modes")
            asset_input = _read_json(Path(asset_path))
        if rebuild_index:
            ensure_lancedb_index(index, root=root, force=True)
        packet = retrieve_evidence(asset_input, index_path=index, root=root)
        packet_out = _write_json(output_root / "evidence_packets" / f"{packet.request_id}.json", packet.model_dump(mode="json"))
        if mode == "retrieve":
            return PipelineResult(mode=mode, evidence_packet=packet, evidence_packet_path=packet_out, index_path=index)
    elif mode == "reasoning_only":
        if packet_path is None:
            raise ValueError("packet_path is required for reasoning_only mode")
        packet_payload = _read_json(Path(packet_path))
        packet = EvidencePacket.model_validate(packet_payload)
    else:
        raise ValueError(f"unsupported pipeline mode: {mode}")

    reasoning = reason_over_packet(packet, use_mock=use_mock_reasoning, model=model)
    reasoning_out = _write_json(
        output_root / "reasoning_outputs" / f"{packet.request_id}-{_timestamp()}.json",
        reasoning.model_dump(mode="json"),
    )

    if verify:
        verification = verify_reasoning(
            packet, reasoning, use_mock=use_mock_reasoning, model=model
        )
        verification_out = _write_verification(packet.request_id, verification)

    return PipelineResult(
        mode=mode,
        evidence_packet=packet,
        reasoning_output=reasoning,
        verification_output=verification,
        evidence_packet_path=packet_out,
        reasoning_output_path=reasoning_out,
        verification_output_path=verification_out,
        index_path=index,
    )
