"""Run retrieval strategies over a query set and collect per-query results."""
from __future__ import annotations

import time
from typing import Iterable, Mapping

import pandas as pd

from queryshift.evaluation.metrics import METRIC_NAMES, all_metrics
from queryshift.evaluation.queries import Query
from queryshift.retrieval.base import Retriever


def warm_up(retriever: Retriever, queries: list[Query], n: int, k: int) -> None:
    """Run a few queries first so model loading / lazy init is not timed."""
    for q in queries[:n]:
        retriever.search(q.text, k)


def run_retriever(retriever: Retriever, queries: Iterable[Query], k: int = 10,
                  distractor_ids: frozenset[str] = frozenset()) -> list[dict]:
    rows = []
    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.search(q.text, k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ranked = [h.chunk_id for h in hits]
        row = {"strategy": retriever.name, "qid": q.qid, "need_id": q.need_id, "category": q.category,
               "n_relevant": len(q.relevant_ids), **all_metrics(ranked, q.relevant_ids),
               "latency_ms": latency_ms,
               "distractors_in_top5": sum(1 for c in ranked[:5] if c in distractor_ids),
               "top10": " ".join(ranked)}
        rows.append(row)
    return rows


def run_all(retrievers: Mapping[str, Retriever], queries: list[Query], k: int = 10,
            warmup: int = 3, distractor_ids: frozenset[str] = frozenset()) -> pd.DataFrame:
    rows: list[dict] = []
    for name, r in retrievers.items():
        warm_up(r, queries, warmup, k)
        for row in run_retriever(r, queries, k, distractor_ids):
            row["strategy"] = name
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_query: pd.DataFrame, group: tuple[str, ...] = ("strategy", "category")) -> pd.DataFrame:
    """Macro-average metrics per group, plus an 'all' category row per strategy."""
    cols = list(METRIC_NAMES)
    by_cat = per_query.groupby(list(group))[cols].mean().reset_index()
    overall = per_query.groupby("strategy")[cols].mean().reset_index()
    overall["category"] = "all"
    lat = per_query.groupby("strategy")["latency_ms"].agg(
        latency_median_ms="median", latency_p95_ms=lambda s: s.quantile(0.95)).reset_index()
    out = pd.concat([by_cat, overall], ignore_index=True)
    return out.merge(lat, on="strategy", how="left")
