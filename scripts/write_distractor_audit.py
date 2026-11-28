"""Record the manual audit of distractor chunks that entered any top-5 list.

Every (need, distractor chunk) pair in results/distractor/audit_candidates.csv
was reviewed by reading the chunk. Distractors that (partially) answer a need
are REPORTED here; labels are NOT changed (ARCHITECTURE.md §2.2).
Output: results/distractor/audit.csv and audit_impact.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from queryshift.evaluation.metrics import ndcg_at_k  # noqa: E402
from queryshift.evaluation.queries import load_queries  # noqa: E402
from queryshift.config import QUERIES_PATH  # noqa: E402

D = ROOT / "results" / "distractor"
PARTIAL = {
    ("N05", "distractor-ast-16"): "For node docs: orelse nodes run if the loop finishes normally rather than via break",
    ("N16", "distractor-ast-19"): "match_case docs: guard is evaluated if the pattern matches; body runs if guard is true",
    ("M15", "distractor-ast-19"): "match_case docs: guard evaluated after a successful match (truthiness not covered)",
    ("N03", "distractor-ast-24"): "Lambda node docs: a minimal function definition usable inside an expression, single-node body",
    ("M03", "distractor-ast-24"): "Lambda node docs (lambda part only; nothing on when defaults are evaluated)",
    ("N11", "distractor-dis-17"): "RAISE_VARARGS docs: 'raise TOS1 from TOS' sets __cause__",
}

cand = pd.read_csv(D / "audit_candidates.csv")
pairs = cand.groupby(["need_id", "chunk_id", "chunk_title"]).agg(
    n_appearances=("qid", "size"), strategies=("strategy", lambda s: " ".join(sorted(set(s))))).reset_index()
pairs["verdict"] = ["partially_answers" if (n, c) in PARTIAL else "does_not_answer"
                    for n, c in zip(pairs.need_id, pairs.chunk_id)]
pairs["note"] = [PARTIAL.get((n, c), "describes AST node classes / bytecode, not the language semantics asked for")
                 for n, c in zip(pairs.need_id, pairs.chunk_id)]
pairs.to_csv(D / "audit.csv", index=False)

# Sensitivity: how would the noisy-index nDCG@10 change if partial answers counted as relevant?
q = {x.qid: x for x in load_queries(QUERIES_PATH)}
pq = pd.read_csv(D / "per_query.csv")
noisy = pq[pq["index"] == "clean+distractors"].copy()
extra = {}
for (n, c) in PARTIAL:
    extra.setdefault(n, set()).add(c)
noisy["ndcg@10_lenient"] = [ndcg_at_k(r.top10.split(), set(q[r.qid].relevant_ids) | extra.get(r.need_id, set()), 10)
                            for r in noisy.itertuples()]
impact = noisy.groupby("strategy")[["ndcg@10", "ndcg@10_lenient"]].mean().reset_index()
clean = pq[pq["index"] == "clean"].groupby("strategy")["ndcg@10"].mean().rename("ndcg@10_clean")
impact = impact.merge(clean, on="strategy")
impact.to_csv(D / "audit_impact.csv", index=False, float_format="%.6g")
print(pairs["verdict"].value_counts().to_string())
print(impact.round(4).to_string(index=False))
