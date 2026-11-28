"""End-to-end smoke tests of runner + stats on a tiny corpus (no neural models)."""
import pandas as pd
import pytest

from queryshift.config import ExperimentConfig
from queryshift.evaluation.queries import Query
from queryshift.evaluation.runner import run_all, summarize
from queryshift.experiments.run import ci_table, pairwise_significance, robustness_drop
from queryshift.indexing.bm25_index import BM25Index
from queryshift.retrieval.bm25 import BM25Retriever
from queryshift.retrieval.hybrid import HybridRRFRetriever

DOCS = {
    "w": "The with statement wraps a block with a context manager calling enter and exit.",
    "t": "The try statement specifies exception handlers and a finally cleanup clause.",
    "l": "Lambda expressions create anonymous functions.",
    "f": "The for statement iterates over an iterable; the else clause runs when exhausted.",
}
QUERIES = []
for need, rel, exact, para in [("N1", "w", "with statement context manager", "automatic resource cleanup block"),
                               ("N2", "l", "lambda anonymous functions", "unnamed inline function")]:
    for cat, text in [("exact", exact), ("paraphrased", para), ("terminology", para), ("distractor", exact)]:
        QUERIES.append(Query(f"{need}-{cat}", need, cat, text, (rel,)))
QUERIES.append(Query("M1", "M1", "multi_concept", "try finally and with statement", ("t", "w")))


@pytest.fixture(scope="module")
def per_query():
    bm25 = BM25Retriever(BM25Index().build(list(DOCS), list(DOCS.values())))
    hybrid = HybridRRFRetriever([bm25, bm25], rrf_k=60, candidate_depth=4)
    return run_all({"bm25": bm25, "hybrid": hybrid}, QUERIES, k=4, warmup=1)


def test_per_query_shape(per_query):
    assert len(per_query) == 2 * len(QUERIES)
    assert set(per_query["strategy"]) == {"bm25", "hybrid"}
    assert per_query.loc[per_query["qid"] == "N1-exact", "ndcg@10"].iloc[0] == 1.0
    assert (per_query["latency_ms"] >= 0).all()


def test_metrics_deterministic(per_query):
    bm25 = BM25Retriever(BM25Index().build(list(DOCS), list(DOCS.values())))
    again = run_all({"bm25": bm25}, QUERIES, k=4, warmup=0)
    cols = ["qid", "ndcg@10", "recall@5", "mrr@10", "top10"]
    pd.testing.assert_frame_equal(per_query[per_query["strategy"] == "bm25"][cols].reset_index(drop=True),
                                  again[cols].reset_index(drop=True))


def test_summaries_and_stats(per_query):
    cfg = ExperimentConfig(bootstrap_samples=200, permutation_samples=200)
    s = summarize(per_query)
    assert {"all", "exact", "multi_concept"} <= set(s["category"])
    ci = ci_table(per_query, cfg)
    assert (ci["ndcg@10_lo"] <= ci["ndcg@10"] + 1e-12).all() and (ci["ndcg@10"] <= ci["ndcg@10_hi"] + 1e-12).all()
    sig = pairwise_significance(per_query, cfg)
    # bm25 fused with itself gives the same ranking -> no difference
    assert (sig["mean_diff"].abs() < 1e-12).all()
    drop = robustness_drop(per_query, cfg)
    assert set(drop["shift"]) == {"paraphrased", "terminology", "distractor"}
    assert drop.loc[(drop["strategy"] == "bm25") & (drop["shift"] == "distractor"), "delta"].iloc[0] == 0.0
