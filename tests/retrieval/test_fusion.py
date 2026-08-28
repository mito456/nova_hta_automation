from hta_predictor.retrieval.fusion import fuse_results, rrf_score


def test_rrf_uses_rank_and_fuses_duplicate_ids():
    first = [{"chunk_id": "a"}, {"chunk_id": "b"}]
    second = [{"chunk_id": "b"}, {"chunk_id": "a"}]
    scores = rrf_score([first, second], k=1, key="chunk_id")
    assert scores["a"] == scores["b"]
    assert len(fuse_results([first, second])) == 2