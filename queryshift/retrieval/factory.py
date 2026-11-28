"""Construct all retrieval strategies over one corpus from an ExperimentConfig."""
from __future__ import annotations

from queryshift.config import STRATEGIES, ExperimentConfig
from queryshift.corpus.store import Chunk
from queryshift.errors import UnknownStrategyError
from queryshift.indexing.bm25_index import BM25Index
from queryshift.indexing.dense_index import DenseIndex
from queryshift.retrieval.base import Retriever
from queryshift.retrieval.bm25 import BM25Retriever
from queryshift.retrieval.dense import DenseRetriever
from queryshift.retrieval.hybrid import HybridRRFRetriever
from queryshift.retrieval.rerank import RerankRetriever


def build_retrievers(chunks: list[Chunk], cfg: ExperimentConfig,
                     strategies=STRATEGIES) -> dict[str, Retriever]:
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise UnknownStrategyError(f"Unknown strategies {sorted(unknown)}; choose from {STRATEGIES}")
    ids = [c.chunk_id for c in chunks]
    texts = [c.index_text for c in chunks]
    text_by_id = dict(zip(ids, texts))

    bm25 = BM25Retriever(BM25Index(cfg.bm25_k1, cfg.bm25_b, cfg.bm25_remove_stopwords).build(ids, texts))
    dense = DenseRetriever(DenseIndex(cfg.dense_model, cfg.dense_max_seq_length, query_prefix=cfg.dense_query_prefix).build(ids, texts))
    hybrid = HybridRRFRetriever([bm25, dense], cfg.rrf_k, cfg.hybrid_candidate_depth)
    base = {"hybrid": hybrid, "dense": dense, "bm25": bm25}[cfg.rerank_base]
    rerank = RerankRetriever(base, text_by_id.__getitem__, cfg.cross_encoder_model, cfg.rerank_depth)
    allr = {"bm25": bm25, "dense": dense, "hybrid": hybrid, "hybrid_rerank": rerank}
    return {s: allr[s] for s in strategies}
