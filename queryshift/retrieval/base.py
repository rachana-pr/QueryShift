"""Common retrieval interface."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ScoredChunk:
    chunk_id: str
    score: float
    rank: int  # 1-based


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[ScoredChunk]: ...


def to_ranked(pairs: list[tuple[str, float]]) -> list[ScoredChunk]:
    return [ScoredChunk(cid, score, r) for r, (cid, score) in enumerate(pairs, 1)]
