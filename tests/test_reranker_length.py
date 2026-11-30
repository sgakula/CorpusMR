"""The text cross-encoder must truncate to its own limit (task 4 crashed on a >512-token input on CUDA)."""
from vcmr.models import RetrievalCandidate
from vcmr.retrieval.reranker import TextReranker, _tokenizer_limit


def test_bge_reranker_base_limit():
    assert _tokenizer_limit("BAAI/bge-reranker-base") == 512


def test_overlong_pair_is_scored_not_crashed():
    r = TextReranker("BAAI/bge-reranker-base")
    long_c = RetrievalCandidate("v", 0, 30, 0.5, "text", caption="a diver runs and flips " * 150, transcript="cheering " * 300)
    short_c = RetrievalCandidate("v", 30, 40, 0.5, "text", caption="a diver flips off the board")
    scores = r.score("a man does a run, skip and jump and multiple flips before he dives " * 10, [long_c, short_c])
    assert len(scores) == 2 and all(s == s for s in scores)  # finite, no exception
    assert r._model.max_length == 512
