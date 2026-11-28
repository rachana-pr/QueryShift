import math

import pytest

from queryshift.errors import IndexNotBuiltError
from queryshift.indexing.bm25_index import BM25Index, tokenize
from queryshift.retrieval.base import ScoredChunk, to_ranked
from queryshift.retrieval.bm25 import BM25Retriever
from queryshift.retrieval.hybrid import HybridRRFRetriever, reciprocal_rank_fusion
from queryshift.retrieval.rerank import RerankRetriever

DOCS = {
    "d1": "The with statement wraps a block with a context manager.",
    "d2": "A for loop iterates over the items of an iterable.",
    "d3": "The try statement specifies exception handlers.",
    "d4": "Lambda expressions create anonymous functions.",
}


class Fixed:
    def __init__(self, name, ids):
        self.name, self.ids = name, ids

    def search(self, query, k):
        return to_ranked([(i, 1.0) for i in self.ids[:k]])


def test_tokenize():
    assert tokenize("The __enter__() method!") == ["__enter__", "enter", "method"]
    assert tokenize("The with", remove_stopwords=False) == ["the", "with"]
    assert tokenize("the and of") == []


def test_bm25_ranks_matching_doc_first():
    idx = BM25Index().build(list(DOCS), list(DOCS.values()))
    res = BM25Retriever(idx).search("exception handlers", 3)
    assert res[0].chunk_id == "d3" and res[0].rank == 1
    assert all(r.score > 0 for r in res)


def test_bm25_no_overlap_and_empty_query():
    idx = BM25Index().build(list(DOCS), list(DOCS.values()))
    assert idx.search("zzzz qqqq", 3) == []
    assert idx.search("the of", 3) == []


def test_bm25_errors():
    with pytest.raises(IndexNotBuiltError):
        BM25Index().search("x", 1)
    with pytest.raises(ValueError):
        BM25Index().build(["a"], [])


def test_rrf_hand_computed():
    a = to_ranked([("x", 0), ("y", 0), ("z", 0)])
    b = to_ranked([("y", 0), ("w", 0)])
    fused = dict(reciprocal_rank_fusion([a, b], k=60))
    assert math.isclose(fused["y"], 1 / 62 + 1 / 61)
    assert math.isclose(fused["x"], 1 / 61)
    assert math.isclose(fused["w"], 1 / 62)
    assert math.isclose(fused["z"], 1 / 63)
    order = [cid for cid, _ in reciprocal_rank_fusion([a, b], k=60)]
    assert order == ["y", "x", "w", "z"]


def test_rrf_tie_break_deterministic():
    a = to_ranked([("b", 0)])
    b = to_ranked([("a", 0)])
    assert [c for c, _ in reciprocal_rank_fusion([a, b])] == ["a", "b"]


def test_rrf_rejects_negative_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=-1)


def test_hybrid_retriever_ranks():
    h = HybridRRFRetriever([Fixed("a", ["x", "y", "z"]), Fixed("b", ["y", "w"])], rrf_k=60, candidate_depth=10)
    res = h.search("q", 3)
    assert [r.chunk_id for r in res] == ["y", "x", "w"]
    assert [r.rank for r in res] == [1, 2, 3]


def test_rerank_reorders_head_and_keeps_tail():
    base = Fixed("base", ["a", "b", "c", "d", "e"])
    # scorer prefers longer text; text_of maps id -> repeated id
    lengths = {"a": 1, "b": 5, "c": 3, "d": 100, "e": 50}
    rr = RerankRetriever(base, text_of=lambda cid: cid * lengths[cid], model_name="unused",
                         rerank_depth=3, scorer=lambda pairs: [len(t) for _, t in pairs])
    res = rr.search("q", 5)
    # only first 3 (a,b,c) reranked -> b,c,a ; d,e keep base order after
    assert [r.chunk_id for r in res] == ["b", "c", "a", "d", "e"]
    assert [r.rank for r in res] == [1, 2, 3, 4, 5]


def test_rerank_requests_enough_candidates():
    calls = {}

    class Spy(Fixed):
        def search(self, query, k):
            calls["k"] = k
            return super().search(query, k)

    rr = RerankRetriever(Spy("s", list("abcdefghijkl")), text_of=str, model_name="x",
                         rerank_depth=12, scorer=lambda p: [0.0] * len(p))
    assert len(rr.search("q", 5)) == 5
    assert calls["k"] == 12


def test_rerank_rejects_bad_depth():
    with pytest.raises(ValueError):
        RerankRetriever(Fixed("b", []), str, "x", rerank_depth=0)


@pytest.mark.models
def test_dense_index_semantic_match(tmp_path):
    from queryshift.indexing.dense_index import DenseIndex

    idx = DenseIndex("sentence-transformers/all-MiniLM-L6-v2", cache_dir=tmp_path).build(list(DOCS), list(DOCS.values()))
    res = idx.search("anonymous function syntax", 2)
    assert res[0][0] == "d4"
    assert -1.0001 <= res[0][1] <= 1.0001
    # cached embeddings are reused and give identical results
    idx2 = DenseIndex("sentence-transformers/all-MiniLM-L6-v2", cache_dir=tmp_path).build(list(DOCS), list(DOCS.values()))
    assert idx2.search("anonymous function syntax", 2) == res
    assert len(list(tmp_path.glob("*.npy"))) == 1


@pytest.mark.models
def test_cross_encoder_scores_relevant_higher():
    from queryshift.retrieval.rerank import load_cross_encoder

    ce = load_cross_encoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    s = ce.predict([("how to handle exceptions", DOCS["d3"]), ("how to handle exceptions", DOCS["d2"])])
    assert s[0] > s[1]
