"""Central configuration, paths and seeding."""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
QUERIES_PATH = DATA_DIR / "queries" / "queries.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / ".cache"

MAIN_CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"
DISTRACTOR_CHUNKS_PATH = CORPUS_DIR / "distractors.jsonl"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

STRATEGIES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # MiniLM defaults to 256 tokens, which truncates most chunks (median ~325
    # tokens); both encoders have 512 position embeddings, so 512 is used.
    dense_max_seq_length: int | None = 512
    # Instruction prepended to queries only (BGE expects one; MiniLM does not).
    dense_query_prefix: str = ""
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_remove_stopwords: bool = True
    rrf_k: int = 60
    hybrid_candidate_depth: int = 50   # depth taken from each base retriever before fusion
    rerank_depth: int = 20             # how many fused candidates the cross-encoder rescores
    rerank_base: str = "hybrid"        # "hybrid" or "dense": candidate source for reranking
    top_k: int = 10                    # length of the ranked list that is evaluated
    latency_warmup_queries: int = 3
    torch_threads: int = 4
    bootstrap_samples: int = 2000
    permutation_samples: int = 10000
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def with_overrides(self, **kw) -> "ExperimentConfig":
        d = self.to_dict()
        unknown = set(kw) - set(d)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        d.update(kw)
        return ExperimentConfig(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, encoding="utf-8") as f:
            return cls().with_overrides(**json.load(f))


def set_seeds(seed: int, torch_threads: int | None = None) -> None:
    """Seed every RNG used in the project. Inference is CPU-only."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch_threads:
            torch.set_num_threads(torch_threads)
    except ImportError:  # torch is optional for metric-only use
        pass
