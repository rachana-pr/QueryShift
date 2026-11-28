"""Dense bi-encoder index: SentenceTransformer embeddings + FAISS inner product."""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path

# On macOS, FAISS and PyTorch ship separate OpenMP runtimes; importing torch
# first (and OMP_NUM_THREADS=1, set in queryshift/__init__.py) avoids a segfault.
import torch  # noqa: F401  (import order matters, see above)
import faiss
import numpy as np

from queryshift.config import CACHE_DIR
from queryshift.errors import IndexNotBuiltError

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def load_encoder(model_name: str, max_seq_length: int | None = None):
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(model_name, device="cpu")
    except Exception as e:  # network / name errors surface clearly
        raise RuntimeError(f"Could not load dense encoder '{model_name}': {e}") from e
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return model


class DenseIndex:
    """Cosine similarity via inner product on L2-normalised embeddings (IndexFlatIP, exact)."""

    def __init__(self, model_name: str, max_seq_length: int | None = None,
                 cache_dir: Path | None = CACHE_DIR / "embeddings", batch_size: int = 32,
                 query_prefix: str = ""):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._index: faiss.Index | None = None
        self._ids: list[str] = []

    @property
    def encoder(self):
        return load_encoder(self.model_name, self.max_seq_length)

    def _cache_key(self, texts: list[str]) -> str:
        h = hashlib.sha256()
        h.update(f"{self.model_name}|{self.encoder.max_seq_length}".encode())
        for t in texts:
            h.update(b"\x00" + t.encode())
        return h.hexdigest()[:24]

    def encode(self, texts: list[str]) -> np.ndarray:
        emb = self.encoder.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(emb, dtype=np.float32)

    def build(self, ids: list[str], texts: list[str]) -> "DenseIndex":
        if len(ids) != len(texts) or not ids:
            raise ValueError("ids and texts must be non-empty and the same length")
        emb = None
        path = None
        if self.cache_dir is not None:
            path = Path(self.cache_dir) / f"{self._cache_key(texts)}.npy"
            if path.exists():
                emb = np.load(path)
        if emb is None:
            emb = self.encode(texts)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, emb)
        self._index = faiss.IndexFlatIP(emb.shape[1])
        self._index.add(emb)
        self._ids = list(ids)
        return self

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._index is None:
            raise IndexNotBuiltError("Dense index has not been built")
        if not query.strip():
            return []
        q = self.encode([self.query_prefix + query])
        k = min(k, len(self._ids))
        scores, idx = self._index.search(q, k)
        return [(self._ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]
