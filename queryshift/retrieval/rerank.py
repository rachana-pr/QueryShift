"""Cross-encoder reranking of a base retriever's top candidates."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

from queryshift.retrieval.base import Retriever, ScoredChunk, to_ranked


@lru_cache(maxsize=2)
def load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(model_name, device="cpu")
    except Exception as e:
        raise RuntimeError(f"Could not load cross-encoder '{model_name}': {e}") from e


class RerankRetriever:
    """Rescore the first ``rerank_depth`` candidates of ``base``; candidates
    beyond that depth keep their base order and follow the reranked block."""

    name = "hybrid_rerank"

    def __init__(self, base: Retriever, text_of: Callable[[str], str], model_name: str,
                 rerank_depth: int = 20, scorer: Callable[[list[tuple[str, str]]], list[float]] | None = None):
        if rerank_depth <= 0:
            raise ValueError("rerank_depth must be positive")
        self.base = base
        self.text_of = text_of
        self.model_name = model_name
        self.rerank_depth = rerank_depth
        self._scorer = scorer  # injectable for tests

    def _score(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._scorer is not None:
            return list(self._scorer(pairs))
        return [float(s) for s in load_cross_encoder(self.model_name).predict(pairs, show_progress_bar=False)]

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        candidates = self.base.search(query, max(k, self.rerank_depth))
        if not candidates:
            return []
        head, tail = candidates[: self.rerank_depth], candidates[self.rerank_depth:]
        scores = self._score([(query, self.text_of(c.chunk_id)) for c in head])
        # stable: ties keep base order
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        reranked = [(head[i].chunk_id, scores[i]) for i in order]
        rest = [(c.chunk_id, float("-inf")) for c in tail]
        return to_ranked((reranked + rest)[:k])
