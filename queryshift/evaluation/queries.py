"""Query set + ground-truth loading and validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from queryshift.corpus.store import Chunk
from queryshift.errors import QuerySetError

CATEGORIES = ("exact", "paraphrased", "terminology", "distractor", "multi_concept")
PAIRED_CATEGORIES = CATEGORIES[:4]


@dataclass(frozen=True)
class Query:
    qid: str
    need_id: str
    category: str
    text: str
    relevant_ids: tuple[str, ...]


def load_queries(path: Path) -> list[Query]:
    path = Path(path)
    if not path.exists():
        raise QuerySetError(f"Query file not found: {path}")
    out: list[Query] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                out.append(Query(d["qid"], d["need_id"], d["category"], d["text"],
                                 tuple(d["relevant_ids"])))
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                raise QuerySetError(f"{path}:{lineno}: malformed query record ({e})") from e
    return out


def validate_queries(queries: list[Query], chunks: list[Chunk]) -> None:
    """Structural checks on the ground truth (see ARCHITECTURE.md §2.3)."""
    if not queries:
        raise QuerySetError("Query set is empty")
    by_id = {c.chunk_id: c for c in chunks}
    qids = [q.qid for q in queries]
    if len(set(qids)) != len(qids):
        raise QuerySetError("Duplicate qid in query set")
    labels_by_need: dict[str, set[tuple[str, ...]]] = {}
    for q in queries:
        if q.category not in CATEGORIES:
            raise QuerySetError(f"{q.qid}: unknown category {q.category!r}")
        if not q.text.strip():
            raise QuerySetError(f"{q.qid}: empty query text")
        if not q.relevant_ids:
            raise QuerySetError(f"{q.qid}: no relevant chunk ids")
        for cid in q.relevant_ids:
            if cid not in by_id:
                raise QuerySetError(f"{q.qid}: unknown chunk id {cid}")
            if by_id[cid].is_distractor:
                raise QuerySetError(f"{q.qid}: distractor chunk {cid} labelled relevant")
        if q.category == "multi_concept":
            topics = {by_id[c].doc_id for c in q.relevant_ids}
            if len(q.relevant_ids) < 2 or len(topics) < 2:
                raise QuerySetError(f"{q.qid}: multi-concept query needs >=2 chunks from >=2 topics")
        else:
            labels_by_need.setdefault(q.need_id, set()).add(tuple(sorted(q.relevant_ids)))
    for need, label_sets in labels_by_need.items():
        if len(label_sets) != 1:
            raise QuerySetError(f"need {need}: paired variants have different relevance labels")
