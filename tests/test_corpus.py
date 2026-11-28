"""Integrity checks on the committed corpus files."""
import json
import re

import pytest

from queryshift.config import DISTRACTOR_CHUNKS_PATH, MAIN_CHUNKS_PATH, MANIFEST_PATH
from queryshift.corpus.store import Chunk, file_sha256, load_chunks, validate_chunks
from queryshift.errors import CorpusError


@pytest.fixture(scope="module")
def main():
    return load_chunks(MAIN_CHUNKS_PATH)


@pytest.fixture(scope="module")
def distractors():
    return load_chunks(DISTRACTOR_CHUNKS_PATH)


def test_main_corpus_size_in_spec(main):
    assert 150 <= len(main) <= 250


def test_flags(main, distractors):
    assert not any(c.is_distractor for c in main)
    assert all(c.is_distractor for c in distractors)
    assert not {c.chunk_id for c in main} & {c.chunk_id for c in distractors}


def test_no_duplicate_long_paragraphs_across_chunks(main):
    seen = {}
    for c in main:
        for p in re.split(r"\n\s*\n", c.text):
            n = re.sub(r"\s+", " ", p).strip()
            if len(n.split()) > 8:
                assert n not in seen, f"paragraph duplicated in {seen.get(n)} and {c.chunk_id}"
                seen[n] = c.chunk_id


def test_manifest_hashes_match():
    m = json.loads(MANIFEST_PATH.read_text())
    assert m["chunks_sha256"] == file_sha256(MAIN_CHUNKS_PATH)
    assert m["distractors_sha256"] == file_sha256(DISTRACTOR_CHUNKS_PATH)


def test_validation_errors(tmp_path):
    with pytest.raises(CorpusError):
        load_chunks(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n")
    with pytest.raises(CorpusError):
        load_chunks(bad)
    c = Chunk("a", "d", "t", "text", "s")
    with pytest.raises(CorpusError):
        validate_chunks([c, c])
    with pytest.raises(CorpusError):
        validate_chunks([])
