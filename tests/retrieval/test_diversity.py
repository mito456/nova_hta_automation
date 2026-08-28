from hta_predictor.retrieval.diversity import diversify


def test_diversity_deduplicates_and_limits_case_and_section():
    rows = [{"chunk_id": str(index), "case_id": "A", "section": "results", "text": str(index)} for index in range(5)]
    rows += [{"chunk_id": "other", "case_id": "B", "section": "results", "text": "other"}]
    selected = diversify(rows, max_total=8, max_per_case=3, max_per_section=2)
    assert len(selected) == 3
    assert [row["case_id"] for row in selected] == ["A", "A", "B"]