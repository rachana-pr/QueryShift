"""Chunk data model and corpus loading/validation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from queryshift.errors import CorpusError


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str          # source document key, e.g. pydoc topic "with" or "library/ast.rst"
    title: str           # nearest section heading
    text: str
    source: str          # human-readable source reference
    is_distractor: bool = False

    @property
    def index_text(self) -> str:
        """Text that is actually indexed: section title + body."""
        return f"{self.title}\n{self.text}" if self.title else self.text

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def write_chunks(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not Path(path).exists():
        raise CorpusError(
            f"Corpus file not found: {path}. Build it with `python scripts/build_corpus.py`."
        )
    chunks: list[Chunk] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                chunks.append(Chunk(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as e:
                raise CorpusError(f"{path}:{lineno}: malformed chunk record ({e})") from e
    validate_chunks(chunks)
    return chunks


def validate_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        raise CorpusError("Corpus is empty.")
    seen: set[str] = set()
    for c in chunks:
        if c.chunk_id in seen:
            raise CorpusError(f"Duplicate chunk_id: {c.chunk_id}")
        if not c.text.strip():
            raise CorpusError(f"Empty chunk text: {c.chunk_id}")
        seen.add(c.chunk_id)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()
