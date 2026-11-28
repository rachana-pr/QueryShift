import json
from collections import Counter

import pytest

from queryshift.config import DATA_DIR, MAIN_CHUNKS_PATH, QUERIES_PATH
from queryshift.corpus.store import Chunk, file_sha256, load_chunks
from queryshift.errors import QuerySetError
from queryshift.evaluation.queries import Query, load_queries, validate_queries


@pytest.fixture(scope="module")
def queries():
    return load_queries(QUERIES_PATH)


def test_committed_query_set_is_valid(queries):
    validate_queries(queries, load_chunks(MAIN_CHUNKS_PATH))
    counts = Counter(q.category for q in queries)
    assert counts == {"exact": 20, "paraphrased": 20, "terminology": 20, "distractor": 20, "multi_concept": 16}
    assert 60 <= len(queries) <= 100


def test_labels_are_frozen():
    m = json.loads((DATA_DIR / "queries" / "labels_manifest.json").read_text())
    assert m["frozen"] and m["queries_sha256"] == file_sha256(QUERIES_PATH)


def test_every_relevant_label_has_a_judgment(queries):
    judged = {(j["need_id"], j["chunk_id"]) for j in map(json.loads, open(DATA_DIR / "queries" / "judgments.jsonl"))
              if j["relevant"]}
    for q in queries:
        for cid in q.relevant_ids:
            assert (q.need_id, cid) in judged


def _c(cid, doc="d", distractor=False):
    return Chunk(cid, doc, "t", "text", "s", distractor)


def test_validator_rejects_bad_sets():
    chunks = [_c("a", "d1"), _c("b", "d2"), _c("x", "lib", True)]
    ok = Query("q1", "N1", "exact", "t", ("a",))
    validate_queries([ok], chunks)
    bad = [
        [Query("q1", "N1", "exact", "t", ("zzz",))],                       # unknown id
        [Query("q1", "N1", "exact", "t", ())],                             # no labels
        [Query("q1", "N1", "exact", "t", ("x",))],                         # distractor labelled relevant
        [Query("m", "M", "multi_concept", "t", ("a",))],                   # <2 chunks
        [ok, Query("q2", "N1", "paraphrased", "t", ("b",))],              # paired labels differ
        [ok, ok],                                                          # duplicate qid
        [Query("q1", "N1", "weird", "t", ("a",))],                         # unknown category
    ]
    for qs in bad:
        with pytest.raises(QuerySetError):
            validate_queries(qs, chunks)
