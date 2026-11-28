"""BM25 (Okapi) keyword index."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from queryshift.errors import IndexNotBuiltError

# Small, fixed English stop-word list (kept in-repo for reproducibility).
STOPWORDS = frozenset("""
a an and are as at be been but by can do does for from has have how i if in into is it
its may me my no not of on or our should so such than that the their them then there
these they this to was we were what when where which while who why will with would you your
""".split())

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lower-case alphanumeric tokens. Dunder names (``__enter__``) also emit
    their bare form (``enter``) so both spellings match."""
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        bare = tok.strip("_")
        if not bare:
            continue
        if remove_stopwords and bare in STOPWORDS:
            continue
        out.append(tok)
        if bare != tok:
            out.append(bare)
    return out


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = True):
        self.k1, self.b, self.remove_stopwords = k1, b, remove_stopwords
        self._bm25: BM25Okapi | None = None
        self._ids: list[str] = []

    def build(self, ids: list[str], texts: list[str]) -> "BM25Index":
        if len(ids) != len(texts) or not ids:
            raise ValueError("ids and texts must be non-empty and the same length")
        tokenized = [tokenize(t, self.remove_stopwords) for t in texts]
        self._bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)
        self._ids = list(ids)
        return self

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise IndexNotBuiltError("BM25 index has not been built")
        q = tokenize(query, self.remove_stopwords)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        # deterministic: score desc, then corpus order
        order = np.lexsort((np.arange(len(scores)), -scores))
        return [(self._ids[i], float(scores[i])) for i in order[:k] if scores[i] > 0]
