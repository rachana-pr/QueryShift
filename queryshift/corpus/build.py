"""Build the main corpus and the distractor corpus.

Main corpus : Python Language Reference topics from ``pydoc_data.topics``.
Distractors : ``library/ast.rst`` and ``library/dis.rst`` from the CPython docs.

Outputs (committed to the repo so experiments don't depend on the local Python):
  data/corpus/chunks.jsonl, data/corpus/distractors.jsonl, data/corpus/manifest.json
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from pathlib import Path

from queryshift.config import DISTRACTOR_CHUNKS_PATH, MAIN_CHUNKS_PATH, MANIFEST_PATH
from queryshift.corpus.chunking import pack_blocks, to_blocks
from queryshift.corpus.rst_clean import rst_to_text
from queryshift.corpus.store import Chunk, file_sha256, write_chunks
from queryshift.errors import CorpusError

# Scope = Python *Language Reference* only. These pydoc topics are generated from
# the Library Reference (stdtypes / string / pdb) and are excluded.
_LIBRARY_REF = "from the Library Reference, outside the Language Reference scope"
EXCLUDED_TOPICS = {
    "debugger": "pdb manual " + _LIBRARY_REF,
    **{k: "stdtypes " + _LIBRARY_REF for k in (
        "string-methods", "typesseq", "typesseq-mutable", "typesmapping", "typesfunctions",
        "typesmethods", "typesmodules", "bltin-code-objects", "bltin-ellipsis-object",
        "bltin-null-object", "bltin-type-objects", "truth", "specialattrs")},
    "formatstrings": "string module " + _LIBRARY_REF,
}
# Aggregate topics repeat paragraphs from specific topics; process them last so
# only their unique remainder survives deduplication.
AGGREGATE_TOPICS = ("execmodel", "compound", "specialnames")
DISTRACTOR_FILES = ("library/ast.rst.txt", "library/dis.rst.txt")
DEDUP_MIN_WORDS = 8
MAX_WORDS = 230
MIN_WORDS = 80


def _norm(p: str) -> str:
    return re.sub(r"\s+", " ", p).strip()


def _group_sections(blocks):
    """Split a block list at section markers (blocks with empty text)."""
    groups, cur = [], []
    for b in blocks:
        if not b.text and cur:
            groups.append(cur)
            cur = []
        cur.append(b)
    if cur:
        groups.append(cur)
    return groups


def topic_order(keys) -> list[str]:
    specific = sorted(k for k in keys if k not in AGGREGATE_TOPICS and k not in EXCLUDED_TOPICS)
    return specific + [k for k in AGGREGATE_TOPICS if k in keys]


def build_main_chunks(topics: dict[str, str], max_words: int = MAX_WORDS,
                      min_words: int = MIN_WORDS) -> tuple[list[Chunk], dict]:
    seen: set[str] = set()
    chunks: list[Chunk] = []
    stats = {"dropped_duplicate_paragraphs": 0, "dropped_duplicate_sections": 0, "topics_emptied_by_dedup": []}
    topics = {k: v for k, v in topics.items() if k not in EXCLUDED_TOPICS}
    for key in topic_order(topics.keys()):
        blocks = to_blocks(topics[key], default_section=key)
        kept = []
        for section_blocks in _group_sections(blocks):
            long_norms = [_norm(b.text) for b in section_blocks
                          if b.text and len(b.text.split()) > DEDUP_MIN_WORDS]
            if long_norms and all(n in seen for n in long_norms):
                # whole section already emitted elsewhere: drop it, short residue included
                stats["dropped_duplicate_sections"] += 1
                continue
            for b in section_blocks:
                if b.text and len(b.text.split()) > DEDUP_MIN_WORDS:
                    n = _norm(b.text)
                    if n in seen:
                        stats["dropped_duplicate_paragraphs"] += 1
                        continue
                    seen.add(n)
                kept.append(b)
        packed = pack_blocks(kept, max_words=max_words, min_words=min_words)
        if not packed:
            stats["topics_emptied_by_dedup"].append(key)
        for i, (section, text) in enumerate(packed):
            chunks.append(Chunk(
                chunk_id=f"{key}-{i:02d}", doc_id=key, title=section, text=text,
                source=f"Python 3.11 Language Reference, pydoc topic '{key}', section \"{section}\"",
            ))
    return chunks, stats


def build_distractor_chunks(docs_sources_dir: Path, max_words: int = MAX_WORDS,
                            min_words: int = MIN_WORDS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for rel in DISTRACTOR_FILES:
        path = docs_sources_dir / rel
        if not path.exists():
            raise CorpusError(f"Distractor source not found: {path}")
        name = Path(rel).name.split(".")[0]
        text = rst_to_text(path.read_text(encoding="utf-8"))
        for i, (section, body) in enumerate(pack_blocks(to_blocks(text, name), max_words, min_words)):
            chunks.append(Chunk(
                chunk_id=f"distractor-{name}-{i:02d}", doc_id=f"library/{name}.rst", title=section,
                text=body, is_distractor=True,
                source=f"Python 3.11 Library Reference, {name}.rst, section \"{section}\"",
            ))
    return chunks


def default_docs_sources_dir() -> Path:
    # python.org macOS framework build layout; override with --docs-dir elsewhere.
    return Path(sys.base_prefix) / "Resources/English.lproj/Documentation/_sources"


def build_all(docs_sources_dir: Path | None = None) -> dict:
    if sys.version_info[:2] != (3, 11):
        raise CorpusError(
            f"Corpus is defined against CPython 3.11 pydoc topics; running {platform.python_version()}."
        )
    from pydoc_data.topics import topics

    main, stats = build_main_chunks(topics)
    docs_dir = docs_sources_dir or default_docs_sources_dir()
    distractors = build_distractor_chunks(docs_dir)
    write_chunks(main, MAIN_CHUNKS_PATH)
    write_chunks(distractors, DISTRACTOR_CHUNKS_PATH)
    topics_blob = json.dumps(topics, sort_keys=True).encode()
    manifest = {
        "python_version": platform.python_version(),
        "main_source": "pydoc_data.topics (CPython 3.11)",
        "main_source_sha256": hashlib.sha256(topics_blob).hexdigest(),
        "distractor_sources": {rel: file_sha256(docs_dir / rel) for rel in DISTRACTOR_FILES},
        "excluded_topics": EXCLUDED_TOPICS,
        "aggregate_topics_processed_last": list(AGGREGATE_TOPICS),
        "chunking": {"max_words": MAX_WORDS, "min_words": MIN_WORDS,
                     "dedup_min_words": DEDUP_MIN_WORDS, "overlap": 0},
        "n_main_chunks": len(main),
        "n_distractor_chunks": len(distractors),
        "dedup": stats,
        "chunks_sha256": file_sha256(MAIN_CHUNKS_PATH),
        "distractors_sha256": file_sha256(DISTRACTOR_CHUNKS_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
