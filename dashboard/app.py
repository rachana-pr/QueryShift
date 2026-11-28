"""QueryShift Streamlit dashboard.

    streamlit run dashboard/app.py

Tab 1 (Search): type a query or pick a labelled test query, choose strategies,
see retrieved chunks with source references, a rank-comparison table and
(for test queries) per-query metrics against the frozen ground truth.
Tab 2 (Results): tables and charts read from results/ (never recomputed here).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from queryshift.config import (  # noqa: E402
    DISTRACTOR_CHUNKS_PATH, MAIN_CHUNKS_PATH, QUERIES_PATH, RESULTS_DIR, STRATEGIES, ExperimentConfig, set_seeds,
)
from queryshift.corpus.store import load_chunks  # noqa: E402
from queryshift.evaluation.metrics import all_metrics  # noqa: E402
from queryshift.evaluation.queries import load_queries  # noqa: E402
from queryshift.retrieval.factory import build_retrievers  # noqa: E402

st.set_page_config(page_title="QueryShift", layout="wide")


@st.cache_resource(show_spinner="Building indexes and loading models (first run only)…")
def get_system(with_distractors: bool):
    cfg = ExperimentConfig()
    set_seeds(cfg.seed, cfg.torch_threads)
    chunks = load_chunks(MAIN_CHUNKS_PATH)
    if with_distractors:
        chunks = chunks + load_chunks(DISTRACTOR_CHUNKS_PATH)
    return build_retrievers(chunks, cfg), {c.chunk_id: c for c in chunks}


@st.cache_data
def get_queries():
    return load_queries(QUERIES_PATH)


@st.cache_data
def read_csv(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


st.title("QueryShift")
st.caption("Robustness of BM25, dense, hybrid (RRF) and cross-encoder-reranked retrieval under query shift — "
           "corpus: Python 3.11 Language Reference (212 chunks) + 59 hard-negative distractor chunks.")

tab_search, tab_results = st.tabs(["🔎 Search & compare", "📊 Experiment results"])

with tab_search:
    queries = get_queries()
    left, right = st.columns([2, 1])
    with right:
        mode = st.radio("Query source", ["Labelled test query", "Free text"], horizontal=True)
        with_distractors = st.toggle("Include distractor documents in the index", value=False)
        chosen = st.multiselect("Strategies", list(STRATEGIES), default=list(STRATEGIES))
        k = st.slider("Top-k", 1, 20, 5)
    with left:
        test_query = None
        if mode == "Labelled test query":
            cats = sorted({q.category for q in queries})
            cat = st.selectbox("Category", cats, index=cats.index("paraphrased"))
            options = [q for q in queries if q.category == cat]
            test_query = st.selectbox("Test query", options, format_func=lambda q: f"{q.qid}: {q.text}")
            query = test_query.text
            st.caption("Ground-truth relevant chunks: " + ", ".join(f"`{c}`" for c in test_query.relevant_ids))
        else:
            query = st.text_input("Query", "How do I make a function remember state between calls?")

    if query.strip() and chosen:
        retrievers, chunks = get_system(with_distractors)
        relevant = set(test_query.relevant_ids) if test_query else set()
        results, latency = {}, {}
        for s in chosen:
            t0 = time.perf_counter()
            results[s] = retrievers[s].search(query, max(k, 10))
            latency[s] = (time.perf_counter() - t0) * 1000

        if test_query:
            rows = []
            for s in chosen:
                m = all_metrics([h.chunk_id for h in results[s]], relevant)
                rows.append({"strategy": s, **m, "latency_ms": latency[s]})
            st.subheader("Per-query metrics (against frozen labels)")
            st.dataframe(pd.DataFrame(rows).set_index("strategy").style.format("{:.3f}"), width="stretch")

        st.subheader("Ranking comparison")
        ids = list(dict.fromkeys(h.chunk_id for s in chosen for h in results[s][:k]))
        table = pd.DataFrame({s: {h.chunk_id: h.rank for h in results[s][:k]} for s in chosen}).reindex(ids)
        table.insert(0, "title", [chunks[c].title for c in ids])
        table.insert(1, "relevant", ["✅" if c in relevant else "" for c in ids])
        table.insert(2, "distractor", ["⚠️" if chunks[c].is_distractor else "" for c in ids])
        st.dataframe(table, width="stretch")
        st.caption("Cells are the rank each strategy gave the chunk (blank = not in that strategy's top-k).")

        st.subheader("Retrieved chunks")
        cols = st.columns(len(chosen))
        for col, s in zip(cols, chosen):
            with col:
                st.markdown(f"**{s}** · {latency[s]:.0f} ms")
                for h in results[s][:k]:
                    c = chunks[h.chunk_id]
                    mark = "✅ " if c.chunk_id in relevant else ("⚠️ " if c.is_distractor else "")
                    with st.expander(f"{h.rank}. {mark}{c.chunk_id}"):
                        st.caption(c.source)
                        st.text(c.text)

with tab_results:
    main = read_csv(str(RESULTS_DIR / "main" / "summary.csv"))
    if main is None:
        st.info("No results yet. Run `python -m queryshift.experiments.run all`.")
    else:
        metric = st.selectbox("Metric", ["ndcg@10", "recall@5", "mrr@10", "precision@5"])
        st.subheader(f"Main experiment — {metric} by category")
        pivot = main.pivot(index="category", columns="strategy", values=metric)
        pivot = pivot.reindex(["exact", "paraphrased", "terminology", "distractor", "multi_concept", "all"])
        st.bar_chart(pivot)
        show = main[["strategy", "category", "n_queries", metric, f"{metric}_lo", f"{metric}_hi",
                     "latency_median_ms", "latency_p95_ms"]]
        st.dataframe(show, width="stretch", hide_index=True)

        rob = read_csv(str(RESULTS_DIR / "main" / "robustness.csv"))
        if rob is not None:
            st.subheader("Robustness drop (shifted − exact, same 20 information needs)")
            st.bar_chart(rob.pivot(index="shift", columns="strategy", values="delta"))
            st.dataframe(rob, width="stretch", hide_index=True)

        sig = read_csv(str(RESULTS_DIR / "main" / "significance.csv"))
        if sig is not None:
            st.subheader("Paired randomization tests on nDCG@10 (Holm-corrected per category)")
            st.dataframe(sig, width="stretch", hide_index=True)

        lat = main[main["category"] == "all"].set_index("strategy")[["latency_median_ms", "latency_p95_ms"]]
        st.subheader("Latency (ms per query, CPU)")
        st.bar_chart(lat)

        d = read_csv(str(RESULTS_DIR / "distractor" / "deltas.csv"))
        if d is not None:
            st.subheader("Distractor documents — Δ nDCG@10 (with distractors − clean)")
            st.bar_chart(d.pivot(index="category", columns="strategy", values="ndcg@10_delta"))
            st.dataframe(d, width="stretch", hide_index=True)

        a = read_csv(str(RESULTS_DIR / "ablation" / "summary.csv"))
        if a is not None:
            st.subheader("Ablations")
            st.dataframe(a, width="stretch", hide_index=True)

        st.subheader("Figures")
        for png in sorted(RESULTS_DIR.glob("*/*.png")):
            st.image(str(png), caption=str(png.relative_to(RESULTS_DIR)))
