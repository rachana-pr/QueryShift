"""FastAPI service over the QueryShift retrievers.

    uvicorn queryshift.api.app:app --port 8000

Endpoints
  GET  /health                 liveness + which index is loaded
  GET  /strategies             available retrieval strategies
  POST /search                 one strategy, ranked chunks with source references
  POST /compare                all strategies side by side for one query
  GET  /metrics/{experiment}   saved summary table from results/<experiment>/ (never recomputed)

Set QUERYSHIFT_WITH_DISTRACTORS=1 to serve the clean+distractor index.
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from queryshift.config import (
    DISTRACTOR_CHUNKS_PATH, MAIN_CHUNKS_PATH, RESULTS_DIR, STRATEGIES, ExperimentConfig, set_seeds,
)
from queryshift.corpus.store import Chunk, load_chunks
from queryshift.errors import QueryShiftError
from queryshift.retrieval.factory import build_retrievers

Strategy = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: Strategy = "hybrid"
    k: int = Field(10, ge=1, le=50)


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=50)


class Hit(BaseModel):
    rank: int
    chunk_id: str
    score: float | None
    title: str
    source: str
    is_distractor: bool
    text: str


class SearchResponse(BaseModel):
    query: str
    strategy: str
    latency_ms: float
    hits: list[Hit]


class State:
    retrievers: dict = {}
    chunks: dict[str, Chunk] = {}
    index_name: str = ""


state = State()


def load_state(with_distractors: bool | None = None, strategies=STRATEGIES) -> None:
    if with_distractors is None:
        with_distractors = os.environ.get("QUERYSHIFT_WITH_DISTRACTORS") == "1"
    cfg = ExperimentConfig()
    set_seeds(cfg.seed, cfg.torch_threads)
    chunks = load_chunks(MAIN_CHUNKS_PATH)
    if with_distractors:
        chunks = chunks + load_chunks(DISTRACTOR_CHUNKS_PATH)
    state.chunks = {c.chunk_id: c for c in chunks}
    state.retrievers = build_retrievers(chunks, cfg, strategies)
    state.index_name = "clean+distractors" if with_distractors else "clean"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not state.retrievers:  # tests may inject their own state
        load_state()
    yield


app = FastAPI(title="QueryShift", version="0.1.0", lifespan=lifespan,
              description="Compare BM25, dense, hybrid (RRF) and reranked retrieval on the Python 3.11 docs.")


def _search(query: str, strategy: str, k: int) -> SearchResponse:
    if not query.strip():
        raise HTTPException(status_code=422, detail="query must not be blank")
    if strategy not in state.retrievers:
        raise HTTPException(status_code=400, detail=f"strategy {strategy!r} is not loaded")
    t0 = time.perf_counter()
    try:
        hits = state.retrievers[strategy].search(query, k)
    except QueryShiftError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    latency = (time.perf_counter() - t0) * 1000
    out = []
    for h in hits:
        c = state.chunks[h.chunk_id]
        score = h.score if h.score == h.score and abs(h.score) != float("inf") else None
        out.append(Hit(rank=h.rank, chunk_id=c.chunk_id, score=score, title=c.title, source=c.source,
                       is_distractor=c.is_distractor, text=c.text))
    return SearchResponse(query=query, strategy=strategy, latency_ms=latency, hits=out)


@app.get("/health")
def health():
    return {"status": "ok", "index": state.index_name, "n_chunks": len(state.chunks),
            "strategies": list(state.retrievers)}


@app.get("/strategies")
def strategies():
    return {"strategies": list(state.retrievers)}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    return _search(req.query, req.strategy, req.k)


@app.post("/compare")
def compare(req: CompareRequest):
    return {"query": req.query,
            "results": {s: _search(req.query, s, req.k) for s in state.retrievers}}


@app.get("/metrics/{experiment}")
def metrics(experiment: Literal["main", "distractor", "ablation"]):
    path = RESULTS_DIR / experiment / ("deltas.csv" if experiment == "distractor" else "summary.csv")
    if not path.exists():
        raise HTTPException(status_code=404,
                            detail=f"{path.name} not found; run `python -m queryshift.experiments.run {experiment}`")
    df = pd.read_csv(path)
    return {"experiment": experiment, "file": str(path.relative_to(RESULTS_DIR.parent)),
            "rows": df.where(pd.notna(df), None).to_dict(orient="records")}
