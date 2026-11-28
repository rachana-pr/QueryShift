"""Experiment CLI.

    python -m queryshift.experiments.run main
    python -m queryshift.experiments.run distractor
    python -m queryshift.experiments.run ablation
    python -m queryshift.experiments.run all

Outputs go to results/<experiment>/ : per_query.csv, summary.csv,
significance.csv, metadata.json and figures (*.png).
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import pandas as pd

from queryshift.config import (
    DISTRACTOR_CHUNKS_PATH, MAIN_CHUNKS_PATH, MANIFEST_PATH, QUERIES_PATH, RESULTS_DIR, STRATEGIES,
    ExperimentConfig, set_seeds,
)
from queryshift.corpus.store import file_sha256, load_chunks
from queryshift.errors import QueryShiftError
from queryshift.evaluation.metrics import METRIC_NAMES
from queryshift.evaluation.queries import CATEGORIES, PAIRED_CATEGORIES, load_queries, validate_queries
from queryshift.evaluation.runner import run_all, summarize
from queryshift.evaluation.stats import bootstrap_ci, holm_bonferroni, paired_randomization_test
from queryshift.retrieval.factory import build_retrievers

CI_METRICS = ("ndcg@10", "recall@5", "mrr@10", "precision@5")
PACKAGES = ("numpy", "pandas", "torch", "transformers", "sentence-transformers", "faiss-cpu", "rank-bm25")


# --------------------------------------------------------------------------- helpers

def run_metadata(cfg: ExperimentConfig, extra: dict | None = None) -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            versions[p] = None
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": cfg.to_dict(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": versions,
        "corpus_manifest_sha256": file_sha256(MANIFEST_PATH),
        "chunks_sha256": file_sha256(MAIN_CHUNKS_PATH),
        "distractors_sha256": file_sha256(DISTRACTOR_CHUNKS_PATH),
        "queries_sha256": file_sha256(QUERIES_PATH),
        **(extra or {}),
    }


def ci_table(per_query: pd.DataFrame, cfg: ExperimentConfig, keys=("strategy", "category")) -> pd.DataFrame:
    rows = []
    frames = [per_query, per_query.assign(category="all")]
    for df in frames:
        for key, g in df.groupby(list(keys)):
            row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            row["n_queries"] = len(g)
            for m in CI_METRICS:
                mean, lo, hi = bootstrap_ci(g[m].to_numpy(), cfg.bootstrap_samples, seed=cfg.seed)
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
            row["latency_median_ms"] = g["latency_ms"].median()
            row["latency_p95_ms"] = g["latency_ms"].quantile(0.95)
            rows.append(row)
    return pd.DataFrame(rows)


def pairwise_significance(per_query: pd.DataFrame, cfg: ExperimentConfig, metric: str = "ndcg@10") -> pd.DataFrame:
    """Paired randomization tests between all strategy pairs, per category and overall.
    Holm correction is applied within each category (one family per category)."""
    rows = []
    strategies = list(dict.fromkeys(per_query["strategy"]))
    for cat in list(CATEGORIES) + ["all"]:
        sub = per_query if cat == "all" else per_query[per_query["category"] == cat]
        if sub.empty:
            continue
        wide = sub.pivot(index="qid", columns="strategy", values=metric)
        fam = []
        for a, b in itertools.combinations(strategies, 2):
            r = paired_randomization_test(wide[a].to_numpy(), wide[b].to_numpy(), cfg.permutation_samples, cfg.seed)
            fam.append({"category": cat, "a": a, "b": b, "metric": metric, "n": len(wide),
                        "mean_a": wide[a].mean(), "mean_b": wide[b].mean(), **r})
        for row, adj in zip(fam, holm_bonferroni([f["p_value"] for f in fam])):
            row["p_holm"] = adj
            rows.append(row)
    return pd.DataFrame(rows)


def robustness_drop(per_query: pd.DataFrame, cfg: ExperimentConfig, metric: str = "ndcg@10") -> pd.DataFrame:
    """Per-need paired difference shifted − exact, with bootstrap CI over needs."""
    paired = per_query[per_query["category"].isin(PAIRED_CATEGORIES)]
    rows = []
    for strat, g in paired.groupby("strategy"):
        wide = g.pivot(index="need_id", columns="category", values=metric)
        for cat in PAIRED_CATEGORIES[1:]:
            d = (wide[cat] - wide["exact"]).to_numpy()
            mean, lo, hi = bootstrap_ci(d, cfg.bootstrap_samples, seed=cfg.seed)
            p = paired_randomization_test(wide[cat].to_numpy(), wide["exact"].to_numpy(),
                                          cfg.permutation_samples, cfg.seed)["p_value"]
            rows.append({"strategy": strat, "shift": cat, "metric": metric, "exact_mean": wide["exact"].mean(),
                         "shifted_mean": wide[cat].mean(), "delta": mean, "delta_lo": lo, "delta_hi": hi,
                         "p_value": p, "n_needs": len(d)})
    return pd.DataFrame(rows)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_category_bars(ci: pd.DataFrame, path: Path, metric: str = "ndcg@10", title: str = "") -> None:
    plt = _plt()
    cats = list(CATEGORIES) + ["all"]
    strategies = [s for s in STRATEGIES if s in set(ci["strategy"])]
    x = np.arange(len(cats))
    w = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, s in enumerate(strategies):
        sub = ci[ci["strategy"] == s].set_index("category").reindex(cats)
        err = np.vstack([sub[metric] - sub[f"{metric}_lo"], sub[f"{metric}_hi"] - sub[metric]])
        ax.bar(x + (i - (len(strategies) - 1) / 2) * w, sub[metric], w, yerr=err, capsize=2, label=s)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"{metric} (95% bootstrap CI)")
    ax.set_title(title or f"{metric} by query category")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness(drop: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    shifts = list(PAIRED_CATEGORIES[1:])
    strategies = [s for s in STRATEGIES if s in set(drop["strategy"])]
    x = np.arange(len(shifts))
    w = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, s in enumerate(strategies):
        sub = drop[drop["strategy"] == s].set_index("shift").reindex(shifts)
        err = np.vstack([sub["delta"] - sub["delta_lo"], sub["delta_hi"] - sub["delta"]])
        ax.bar(x + (i - (len(strategies) - 1) / 2) * w, sub["delta"], w, yerr=err, capsize=2, label=s)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, shifts)
    ax.set_ylabel("Δ nDCG@10 vs exact (95% CI)")
    ax.set_title("Robustness: change from exact wording, same information needs")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_latency_quality(ci: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    sub = ci[ci["category"] == "all"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for _, r in sub.iterrows():
        ax.errorbar(r["latency_median_ms"], r["ndcg@10"],
                    yerr=[[r["ndcg@10"] - r["ndcg@10_lo"]], [r["ndcg@10_hi"] - r["ndcg@10"]]], fmt="o", capsize=3)
        ax.annotate(r["strategy"], (r["latency_median_ms"], r["ndcg@10"]), textcoords="offset points", xytext=(6, 4))
    ax.set_xscale("log")
    ax.set_xlabel("median latency per query (ms, log scale)")
    ax.set_ylabel("nDCG@10 (all queries)")
    ax.set_title("Quality vs latency")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write(out: Path, **frames) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")


def _load_inputs():
    chunks = load_chunks(MAIN_CHUNKS_PATH)
    distractors = load_chunks(DISTRACTOR_CHUNKS_PATH)
    queries = load_queries(QUERIES_PATH)
    validate_queries(queries, chunks)
    return chunks, distractors, queries


def evaluate(chunks, queries, cfg, strategies=STRATEGIES, distractor_ids=frozenset()) -> pd.DataFrame:
    set_seeds(cfg.seed, cfg.torch_threads)
    retrievers = build_retrievers(chunks, cfg, strategies)
    return run_all(retrievers, queries, cfg.top_k, cfg.latency_warmup_queries, distractor_ids)


# --------------------------------------------------------------------------- experiments

def exp_main(cfg: ExperimentConfig, out_root: Path = RESULTS_DIR) -> pd.DataFrame:
    chunks, _, queries = _load_inputs()
    per_query = evaluate(chunks, queries, cfg)
    ci = ci_table(per_query, cfg)
    sig = pairwise_significance(per_query, cfg)
    drop = robustness_drop(per_query, cfg)
    out = out_root / "main"
    _write(out, per_query=per_query, summary=ci, significance=sig, robustness=drop)
    plot_category_bars(ci, out / "ndcg_by_category.png", title="Main experiment: nDCG@10 by query category")
    plot_category_bars(ci, out / "recall5_by_category.png", metric="recall@5",
                       title="Main experiment: Recall@5 by query category")
    plot_robustness(drop, out / "robustness_drop.png")
    plot_latency_quality(ci, out / "latency_vs_quality.png")
    (out / "metadata.json").write_text(json.dumps(run_metadata(cfg, {"experiment": "main",
                                                                     "n_chunks": len(chunks)}), indent=2))
    return per_query


def exp_distractor(cfg: ExperimentConfig, out_root: Path = RESULTS_DIR) -> pd.DataFrame:
    chunks, distractors, queries = _load_inputs()
    dids = frozenset(c.chunk_id for c in distractors)
    clean = evaluate(chunks, queries, cfg, distractor_ids=dids).assign(index="clean")
    noisy = evaluate(chunks + distractors, queries, cfg, distractor_ids=dids).assign(index="clean+distractors")
    both = pd.concat([clean, noisy], ignore_index=True)

    rows = []
    for strat in dict.fromkeys(clean["strategy"]):
        for cat in list(CATEGORIES) + ["all"]:
            c = clean[clean["strategy"] == strat]
            n = noisy[noisy["strategy"] == strat]
            if cat != "all":
                c, n = c[c["category"] == cat], n[n["category"] == cat]
            c, n = c.set_index("qid").sort_index(), n.set_index("qid").sort_index()
            row = {"strategy": strat, "category": cat, "n_queries": len(c)}
            for m in METRIC_NAMES:
                row[f"{m}_clean"], row[f"{m}_noisy"] = c[m].mean(), n[m].mean()
                row[f"{m}_delta"] = n[m].mean() - c[m].mean()
            r = paired_randomization_test(n["ndcg@10"].to_numpy(), c["ndcg@10"].to_numpy(),
                                          cfg.permutation_samples, cfg.seed)
            row["ndcg@10_delta_p"] = r["p_value"]
            d = (n["ndcg@10"] - c["ndcg@10"]).to_numpy()
            _, row["ndcg@10_delta_lo"], row["ndcg@10_delta_hi"] = bootstrap_ci(d, cfg.bootstrap_samples, seed=cfg.seed)
            row["queries_with_distractor_in_top5"] = int((n["distractors_in_top5"] > 0).sum())
            row["mean_distractors_in_top5"] = n["distractors_in_top5"].mean()
            rows.append(row)
    deltas = pd.DataFrame(rows)
    deltas["ndcg@10_delta_p_holm"] = np.nan
    for cat, idx in deltas.groupby("category").groups.items():
        deltas.loc[idx, "ndcg@10_delta_p_holm"] = holm_bonferroni(deltas.loc[idx, "ndcg@10_delta_p"].tolist())

    # every distractor chunk that entered a top-5 list, for the manual audit
    by_id = {c.chunk_id: c for c in distractors}
    qtext = {q.qid: q.text for q in queries}
    audit = []
    for _, r in noisy.iterrows():
        for rank, cid in enumerate(r["top10"].split()[:5], 1):
            if cid in by_id:
                audit.append({"strategy": r["strategy"], "qid": r["qid"], "need_id": r["need_id"], "rank": rank,
                              "chunk_id": cid, "chunk_title": by_id[cid].title, "query": qtext[r["qid"]]})
    audit_df = pd.DataFrame(audit, columns=["strategy", "qid", "need_id", "rank", "chunk_id", "chunk_title", "query"])
    out = out_root / "distractor"
    _write(out, per_query=both, deltas=deltas, audit_candidates=audit_df,
           summary=ci_table(both, cfg, keys=("index", "strategy", "category")))
    _plot_distractor(deltas, out / "distractor_delta.png")
    (out / "metadata.json").write_text(json.dumps(run_metadata(cfg, {
        "experiment": "distractor", "n_chunks_clean": len(chunks), "n_distractor_chunks": len(distractors)}), indent=2))
    return both


def _plot_distractor(deltas: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    cats = list(CATEGORIES) + ["all"]
    strategies = [s for s in STRATEGIES if s in set(deltas["strategy"])]
    x = np.arange(len(cats))
    w = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, s in enumerate(strategies):
        sub = deltas[deltas["strategy"] == s].set_index("category").reindex(cats)
        err = np.vstack([sub["ndcg@10_delta"] - sub["ndcg@10_delta_lo"],
                         sub["ndcg@10_delta_hi"] - sub["ndcg@10_delta"]])
        ax.bar(x + (i - (len(strategies) - 1) / 2) * w, sub["ndcg@10_delta"], w, yerr=err, capsize=2, label=s)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, cats)
    ax.set_ylabel("Δ nDCG@10 (with distractors − clean)")
    ax.set_title("Effect of adding 59 hard-negative distractor chunks to the index")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


BGE_PREFIX = "Represent this sentence for searching relevant passages: "

ABLATIONS = [
    # (ablation, setting label, overrides, strategies evaluated)
    *[("rrf_k", str(k), {"rrf_k": k}, ("hybrid", "hybrid_rerank")) for k in (10, 60, 100)],
    *[("rerank_depth", str(d), {"rerank_depth": d}, ("hybrid_rerank",)) for d in (10, 20, 50)],
    *[("rerank_base", b, {"rerank_base": b}, ("hybrid_rerank",)) for b in ("hybrid", "dense")],
    *[("bm25_stopwords", "removed" if s else "kept", {"bm25_remove_stopwords": s}, ("bm25", "hybrid"))
      for s in (True, False)],
    ("dense_encoder", "all-MiniLM-L6-v2", {}, ("dense", "hybrid")),
    ("dense_encoder", "bge-small-en-v1.5",
     {"dense_model": "BAAI/bge-small-en-v1.5", "dense_query_prefix": BGE_PREFIX}, ("dense", "hybrid")),
    *[("dense_max_seq_length", str(n), {"dense_max_seq_length": n}, ("dense",)) for n in (256, 512)],
]
DEFAULT_SETTING = {"rrf_k": "60", "rerank_depth": "20", "rerank_base": "hybrid", "bm25_stopwords": "removed",
                   "dense_encoder": "all-MiniLM-L6-v2", "dense_max_seq_length": "512"}


def exp_ablation(cfg: ExperimentConfig, out_root: Path = RESULTS_DIR) -> pd.DataFrame:
    chunks, _, queries = _load_inputs()
    frames = []
    for ablation, setting, overrides, strategies in ABLATIONS:
        print(f"  ablation {ablation}={setting} ({', '.join(strategies)})", flush=True)
        pq = evaluate(chunks, queries, cfg.with_overrides(**overrides), strategies)
        frames.append(pq.assign(ablation=ablation, setting=setting))
    per_query = pd.concat(frames, ignore_index=True)
    rows = []
    for (abl, setting, strat), g in per_query.groupby(["ablation", "setting", "strategy"], sort=False):
        base = per_query[(per_query["ablation"] == abl) & (per_query["setting"] == DEFAULT_SETTING[abl])
                         & (per_query["strategy"] == strat)].set_index("qid").sort_index()
        g = g.set_index("qid").sort_index()
        row = {"ablation": abl, "setting": setting, "is_default": setting == DEFAULT_SETTING[abl], "strategy": strat}
        for cat in list(CATEGORIES) + ["all"]:
            sub = g if cat == "all" else g[g["category"] == cat]
            row[f"ndcg@10_{cat}"] = sub["ndcg@10"].mean()
        mean, lo, hi = bootstrap_ci(g["ndcg@10"].to_numpy(), cfg.bootstrap_samples, seed=cfg.seed)
        row.update({"ndcg@10_all_lo": lo, "ndcg@10_all_hi": hi, "recall@5_all": g["recall@5"].mean(),
                    "mrr@10_all": g["mrr@10"].mean(), "latency_median_ms": g["latency_ms"].median()})
        if setting != DEFAULT_SETTING[abl]:
            r = paired_randomization_test(g["ndcg@10"].to_numpy(), base["ndcg@10"].to_numpy(),
                                          cfg.permutation_samples, cfg.seed)
            row["delta_vs_default"], row["p_vs_default"] = r["mean_diff"], r["p_value"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    out = out_root / "ablation"
    _write(out, per_query=per_query, summary=summary)
    (out / "metadata.json").write_text(json.dumps(run_metadata(cfg, {
        "experiment": "ablation", "ablations": [(a, s, o, list(st)) for a, s, o, st in ABLATIONS]}), indent=2))
    return per_query


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["main", "distractor", "ablation", "all"])
    ap.add_argument("--config", type=Path, help="JSON file with ExperimentConfig overrides")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    try:
        cfg = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
        todo = ["main", "distractor", "ablation"] if args.experiment == "all" else [args.experiment]
        for name in todo:
            t0 = time.perf_counter()
            print(f"[{name}] running ...", flush=True)
            {"main": exp_main, "distractor": exp_distractor, "ablation": exp_ablation}[name](cfg, args.out)
            print(f"[{name}] done in {time.perf_counter() - t0:.0f}s -> {args.out / name}", flush=True)
    except (QueryShiftError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
