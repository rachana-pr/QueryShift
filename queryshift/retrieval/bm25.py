from __future__ import annotations

from queryshift.indexing.bm25_index import BM25Index
from queryshift.retrieval.base import ScoredChunk, to_ranked


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: BM25Index):
        self.index = index

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return to_ranked(self.index.search(query, k))
