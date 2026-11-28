"""Build the judging pool: union of every strategy's top-k for every query.

Pooling is done on the clean (main) corpus. Candidates are grouped per
information need (paired variants share labels), so each (need, chunk) pair is
judged once. Output: data/queries/pool.json  {need_id: [chunk_id, ...]}

Usage: python scripts/pool_candidates.py [--depth 5]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from queryshift.config import DATA_DIR, MAIN_CHUNKS_PATH, ExperimentConfig, set_seeds  # noqa: E402
from queryshift.corpus.store import load_chunks  # noqa: E402
from queryshift.retrieval.factory import build_retrievers  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--queries", type=Path, default=DATA_DIR / "queries" / "queries_seed.jsonl")
    args = ap.parse_args()
    cfg = ExperimentConfig()
    set_seeds(cfg.seed, cfg.torch_threads)
    chunks = load_chunks(MAIN_CHUNKS_PATH)
    retrievers = build_retrievers(chunks, cfg)
    pool: dict[str, set[str]] = defaultdict(set)
    seeds: dict[str, set[str]] = defaultdict(set)
    for line in open(args.queries, encoding="utf-8"):
        q = json.loads(line)
        seeds[q["need_id"]].update(q["seed_ids"])
        for r in retrievers.values():
            pool[q["need_id"]].update(h.chunk_id for h in r.search(q["text"], args.depth))
    out = {n: {"seed": sorted(seeds[n]), "to_judge": sorted(pool[n] - seeds[n])} for n in sorted(pool)}
    path = DATA_DIR / "queries" / "pool.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {path}: {sum(len(v['to_judge']) for v in out.values())} candidates to judge")
