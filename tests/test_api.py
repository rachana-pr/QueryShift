"""API tests with a BM25-only fake state (no neural models needed)."""
import pytest
from fastapi.testclient import TestClient

from queryshift.api import app as api
from queryshift.corpus.store import Chunk
from queryshift.indexing.bm25_index import BM25Index
from queryshift.retrieval.bm25 import BM25Retriever

CHUNKS = [Chunk("with-00", "with", "The with statement", "The with statement wraps a block with a context manager.",
                "pydoc topic 'with'"),
          Chunk("try-00", "try", "The try statement", "The try statement specifies exception handlers.",
                "pydoc topic 'try'"),
          Chunk("distractor-ast-00", "library/ast.rst", "ast.With", "class ast.With node for with blocks.",
                "ast.rst", True)]


@pytest.fixture()
def client():
    bm25 = BM25Retriever(BM25Index().build([c.chunk_id for c in CHUNKS], [c.index_text for c in CHUNKS]))
    api.state.retrievers = {"bm25": bm25}
    api.state.chunks = {c.chunk_id: c for c in CHUNKS}
    api.state.index_name = "test"
    with TestClient(api.app) as c:
        yield c
    api.state.retrievers = {}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["strategies"] == ["bm25"]


def test_search_returns_sources(client):
    r = client.post("/search", json={"query": "exception handlers", "strategy": "bm25", "k": 2})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert hits[0]["chunk_id"] == "try-00" and hits[0]["source"] == "pydoc topic 'try'"
    assert hits[0]["rank"] == 1 and r.json()["latency_ms"] >= 0


def test_compare(client):
    r = client.post("/compare", json={"query": "with statement", "k": 3})
    assert r.status_code == 200 and set(r.json()["results"]) == {"bm25"}


@pytest.mark.parametrize("body,code", [
    ({"query": "", "strategy": "bm25"}, 422),            # empty
    ({"query": "   ", "strategy": "bm25"}, 422),         # blank
    ({"query": "x", "strategy": "nope"}, 422),           # unknown strategy name
    ({"query": "x", "strategy": "bm25", "k": 0}, 422),   # k out of range
    ({"query": "x", "strategy": "dense"}, 400),          # valid name but not loaded
])
def test_search_validation(client, body, code):
    assert client.post("/search", json=body).status_code == code


def test_metrics_unknown_experiment(client):
    assert client.get("/metrics/bogus").status_code == 422
