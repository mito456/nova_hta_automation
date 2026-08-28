from datetime import datetime

import pytest
from pydantic import ValidationError

from hta_predictor.retrieval.contracts import AssetInput, EvidencePacket, KnowledgeBase
from hta_predictor.retrieval.normalisation import CORE_FIELDS, normalize_asset


def test_normalized_asset_contains_all_core_fields_and_explicit_missing_values():
    asset = normalize_asset({"asset_name": "Project ABC"})

    assert set(CORE_FIELDS).issubset(asset.model_fields)
    assert asset.icer.value is None
    assert asset.icer.status == "not_available"
    assert asset.stopping_rule.value is None


def test_packet_is_valid_json_and_immutable():
    packet = EvidencePacket(
        request_id="req-1",
        knowledge_base=KnowledgeBase(version="2026-08-27-v1"),
        asset=normalize_asset({"asset_name": "Project ABC"}),
    )

    assert isinstance(packet.created_at, datetime)
    assert packet.model_dump_json()
    with pytest.raises(ValidationError):
        packet.request_id = "changed"


def test_invalid_asset_type_is_rejected():
    with pytest.raises(ValidationError):
        AssetInput(asset_name="x", bmi_threshold={"value": "not numeric"})