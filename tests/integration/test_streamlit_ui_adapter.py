from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from pipeline.ui_adapter import prepare_upload


def test_json_upload_prepares_asset_input(tmp_path):
    source = Path(__file__).resolve().parents[2] / "examples" / "asset_input.json"
    upload = tmp_path / "asset_input.json"
    upload.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    prepared = prepare_upload(upload, workspace=tmp_path / "workspace")

    assert prepared.file_type == "json"
    assert prepared.asset.asset_name == "Project ABC-123"
    assert prepared.asset.target_population.value == "Adults with obesity"
    assert prepared.ingestion_output_dir is None


def test_docx_upload_uses_real_ingestion_path(tmp_path):
    upload = tmp_path / "candidate_asset.docx"
    _write_docx(
        upload,
        "Project Zeta is a GLP-1 receptor agonist for adults with obesity and BMI at least 30 kg/m2. "
        "The trial reported 18% weight loss.",
    )

    prepared = prepare_upload(upload, workspace=tmp_path / "workspace")

    assert prepared.file_type == "docx"
    assert prepared.ingestion_output_dir is not None
    report = prepared.ingestion_report or {}
    assert report["documents_parsed"] == 1
    assert report["pages_extracted"] == 1
    assert prepared.asset.asset_name == "Candidate Asset"
    assert prepared.asset.bmi_threshold.value == 30
    assert prepared.asset.mechanism.value is not None


def test_pdf_upload_uses_real_ingestion_path(tmp_path):
    fitz = pytest.importorskip("fitz")
    upload = tmp_path / "candidate_asset.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Project Eta is intended for adults with obesity and BMI at least 35 kg/m2. "
        "It is a GLP-1 receptor agonist.",
    )
    doc.save(upload)
    doc.close()

    prepared = prepare_upload(upload, workspace=tmp_path / "workspace")

    assert prepared.file_type == "pdf"
    assert prepared.ingestion_output_dir is not None
    assert prepared.ingestion_report["documents_parsed"] == 1
    assert prepared.asset.bmi_threshold.value == 35


def _write_docx(path: Path, text: str) -> None:
    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>{text}</w:t></w:r></w:p>
  </w:body>
</w:document>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
