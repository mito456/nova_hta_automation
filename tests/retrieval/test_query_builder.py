from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.query_builder import build_queries


def test_queries_are_focused_and_only_include_populated_topics():
    asset = normalize_asset({"asset_name": "X", "comparator": {"value": "usual care"}, "safety_profile": {"value": "known"}})
    queries = build_queries(asset)
    assert [query.query_type for query in queries] == ["precedent", "comparator", "safety"]
    assert "ICER" not in " ".join(query.query for query in queries)