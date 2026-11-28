"""Metric tests against values computed by hand (working shown in comments)."""
import math

import pytest

from queryshift.errors import QuerySetError
from queryshift.evaluation.metrics import (
    all_metrics, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k,
)

L2 = math.log2


# Example A: ranked = [x, r1, y, r2, z], Rel = {r1, r2, r3}
A = ["x", "r1", "y", "r2", "z"]
REL_A = {"r1", "r2", "r3"}


def test_precision_hand():
    # 2 relevant in top-5 -> 2/5
    assert precision_at_k(A, REL_A, 5) == pytest.approx(0.4)
    # top-2 = [x, r1] -> 1/2
    assert precision_at_k(A, REL_A, 2) == pytest.approx(0.5)
    # list shorter than k: still divides by k (5 results, k=10) -> 2/10
    assert precision_at_k(A, REL_A, 10) == pytest.approx(0.2)


def test_recall_hand():
    assert recall_at_k(A, REL_A, 5) == pytest.approx(2 / 3)
    assert recall_at_k(A, REL_A, 1) == 0.0
    assert recall_at_k(["r1"], {"r1"}, 5) == 1.0


def test_mrr_hand():
    assert mrr_at_k(A, REL_A, 10) == pytest.approx(1 / 2)   # first hit at rank 2
    assert mrr_at_k(A, REL_A, 1) == 0.0                     # rank 2 is outside k=1
    assert mrr_at_k(["r1", "x"], {"r1"}, 10) == 1.0
    assert mrr_at_k(["a", "b", "c", "r"], {"r"}, 10) == pytest.approx(0.25)


def test_ndcg_hand():
    # DCG  = 1/log2(3) + 1/log2(5)            (hits at ranks 2 and 4)
    # IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) (3 relevant, all first)
    dcg = 1 / L2(3) + 1 / L2(5)
    idcg = 1 + 1 / L2(3) + 1 / L2(4)
    assert ndcg_at_k(A, REL_A, 10) == pytest.approx(dcg / idcg)
    # single relevant at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1
    assert ndcg_at_k(["a", "b", "r"], {"r"}, 10) == pytest.approx(0.5)


def test_ndcg_more_relevant_than_k_reaches_one():
    # |Rel| = 4 > k = 2; ideal top-2 is two relevant items -> perfect
    assert ndcg_at_k(["r1", "r2"], {"r1", "r2", "r3", "r4"}, 2) == pytest.approx(1.0)


def test_perfect_and_zero():
    assert all(v == pytest.approx(1.0) for k, v in all_metrics(["r"], {"r"}).items()
               if not k.startswith("precision"))
    assert all(v == 0.0 for v in all_metrics(["a", "b"], {"r"}).values())
    # Precision@5 with one relevant chunk is capped at 1/5
    assert all_metrics(["r"], {"r"})["precision@5"] == pytest.approx(0.2)


def test_duplicates_counted_once():
    # [r, r, x]: dedup -> [r, x]; second r must not count as another hit
    assert precision_at_k(["r", "r", "x"], {"r", "s"}, 2) == pytest.approx(0.5)
    assert recall_at_k(["r", "r"], {"r", "s"}, 5) == pytest.approx(0.5)


def test_errors():
    with pytest.raises(QuerySetError):
        recall_at_k(["a"], set(), 5)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a"}, 0)
