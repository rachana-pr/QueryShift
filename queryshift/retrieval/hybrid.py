"""Hybrid retrieval with Reciprocal Rank Fusion (Cormack et al., 2009).

RRF(d) = sum_r 1 / (k + rank_r(d)), rank 1-based; a document absent from a
list contributes nothing for that list.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from queryshift.retrieval.base import Retriever, ScoredChunk, to_ranked


def reciprocal_rank_fusion(rankings: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[tuple[str, float]]:
    if k < 0:
        raise ValueError("RRF k must be non-negative")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for item in ranking:
            scores[item.chunk_id] += 1.0 / (k + item.rank)
    # deterministic tie-break on chunk id
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRRFRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, candidate_depth: int = 50):
        if not retrievers:
            raise ValueError("HybridRRFRetriever needs at least one base retriever")
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.candidate_depth = candidate_depth

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        depth = max(k, self.candidate_depth)
        fused = reciprocal_rank_fusion([r.search(query, depth) for r in self.retrievers], self.rrf_k)
        return to_ranked(fused[:k])
