from __future__ import annotations

from queryshift.indexing.dense_index import DenseIndex
from queryshift.retrieval.base import ScoredChunk, to_ranked


class DenseRetriever:
    name = "dense"

    def __init__(self, index: DenseIndex):
        self.index = index

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return to_ranked(self.index.search(query, k))
