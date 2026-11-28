"""Rank-based retrieval metrics with binary relevance.

All functions are pure: ``ranked`` is the system's ranked list of chunk ids
(best first), ``relevant`` is the ground-truth set. Definitions:

* Precision@k = |top-k ∩ Rel| / k   (denominator is k even if fewer than k
  results were returned — a short list is not rewarded)
* Recall@k    = |top-k ∩ Rel| / |Rel|
* MRR@k       = 1 / rank of the first relevant item within top-k, else 0
* nDCG@k      = DCG@k / IDCG@k with DCG@k = Σ_{i=1..k} rel_i / log2(i + 1)
  and IDCG@k the DCG of an ideal list (min(|Rel|, k) relevant items first).

Duplicate ids in ``ranked`` are counted once (first occurrence) so a system
cannot score twice for the same chunk.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from queryshift.errors import QuerySetError


def _check(ranked: Sequence[str], relevant: Iterable[str], k: int) -> tuple[list[str], set[str]]:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    rel = set(relevant)
    if not rel:
        raise QuerySetError("relevant set is empty; metrics are undefined for a query without labels")
    seen: set[str] = set()
    dedup: list[str] = []
    for cid in ranked:
        if cid not in seen:
            seen.add(cid)
            dedup.append(cid)
    return dedup[:k], rel


def hits_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> int:
    top, rel = _check(ranked, relevant, k)
    return sum(1 for cid in top if cid in rel)


def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    return hits_at_k(ranked, relevant, k) / k


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    top, rel = _check(ranked, relevant, k)
    return sum(1 for cid in top if cid in rel) / len(rel)


def mrr_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    top, rel = _check(ranked, relevant, k)
    for i, cid in enumerate(top, 1):
        if cid in rel:
            return 1.0 / i
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], 1))


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    top, rel = _check(ranked, relevant, k)
    dcg = dcg_at_k([1.0 if cid in rel else 0.0 for cid in top], k)
    idcg = dcg_at_k([1.0] * min(len(rel), k), k)
    return dcg / idcg


def all_metrics(ranked: Sequence[str], relevant: Iterable[str]) -> dict[str, float]:
    """The metric set reported in the paper."""
    rel = set(relevant)
    return {
        "recall@5": recall_at_k(ranked, rel, 5),
        "precision@5": precision_at_k(ranked, rel, 5),
        "mrr@10": mrr_at_k(ranked, rel, 10),
        "ndcg@10": ndcg_at_k(ranked, rel, 10),
        "recall@10": recall_at_k(ranked, rel, 10),
    }


METRIC_NAMES = ("recall@5", "precision@5", "mrr@10", "ndcg@10", "recall@10")
