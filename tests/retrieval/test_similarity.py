from hta_predictor.retrieval.models import AppraisalCase
from hta_predictor.retrieval.normalisation import normalize_asset
from hta_predictor.retrieval.similarity import calculate_similarity, numeric_similarity, set_similarity


def test_similarity_exposes_weighted_features_and_unknowns_are_not_matches():
    asset = normalize_asset({"asset_name": "X", "target_population": {"value": "Adults with obesity"}, "mean_weight_loss": {"value": 20}})
    case = AppraisalCase(case_id="A", asset_name="Old", population_text="Adults with obesity", mean_weight_loss_percent=20)
    result = calculate_similarity(asset, case)

    assert result["feature_similarity"]["population"] == 1
    assert result["feature_similarity"]["clinical"] == 1
    assert "economic" not in result["feature_similarity"]
    assert 0 < result["structured_similarity"] <= 1


def test_similarity_primitives_are_deterministic():
    assert numeric_similarity(10, 12, scale=20) == 0.9
    assert set_similarity(["BMI", "age"], ["age", "BMI"]) == 1