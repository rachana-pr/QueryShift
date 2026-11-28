# QueryShift

**Evaluating the robustness of retrieval strategies in Retrieval-Augmented
Generation (RAG) systems under query distribution shift.**

QueryShift is a small, reproducible benchmark. It does not contain a chatbot.
It measures how four retrieval strategies hold up when users phrase questions
differently from the documentation:

| Strategy | What it does |
|---|---|
| `bm25` | Okapi BM25 keyword retrieval (`rank_bm25`, k1 = 1.5, b = 0.75) |
| `dense` | Bi-encoder embeddings (`all-MiniLM-L6-v2`) + exact FAISS inner-product search |
| `hybrid` | Reciprocal Rank Fusion of BM25 and dense (k = 60, top 50 from each) |
| `hybrid_rerank` | Hybrid candidates, top 20 rescored by a cross-encoder (`ms-marco-MiniLM-L6-v2`) |

The test set has five query categories. **exact**, **paraphrased**,
**terminology** and **distractor** are four rewordings of the *same* 20
information needs. **multi_concept** queries each need two or more chunks
from different topics. A separate experiment adds 59 hard-negative distractor
*documents* to the index.

## Results (observed)

All numbers below are copied from files that the code generated
([results/tables.md](results/tables.md), produced by `scripts/make_tables.py`
from `results/*/*.csv`). 95% bootstrap CIs are shown in brackets. The run
used the CPU of an Apple M1.

### Main experiment: nDCG@10 by query category

| strategy | exact | paraphrased | terminology | distractor | multi_concept | all |
|---|---|---|---|---|---|---|
| bm25 | 0.938 [0.9, 0.97] | 0.474 [0.33, 0.63] | 0.35 [0.21, 0.5] | 0.401 [0.28, 0.54] | 0.816 [0.72, 0.9] | 0.587 [0.51, 0.65] |
| dense | 0.874 [0.82, 0.93] | 0.503 [0.38, 0.63] | 0.551 [0.42, 0.69] | 0.532 [0.4, 0.66] | 0.778 [0.66, 0.88] | 0.642 [0.58, 0.7] |
| hybrid | 0.955 [0.93, 0.98] | 0.557 [0.41, 0.71] | 0.587 [0.46, 0.71] | 0.578 [0.44, 0.71] | 0.875 [0.8, 0.94] | 0.704 [0.64, 0.76] |
| hybrid_rerank | 0.883 [0.83, 0.93] | 0.541 [0.38, 0.71] | 0.537 [0.39, 0.69] | 0.364 [0.24, 0.51] | 0.825 [0.72, 0.91] | 0.622 [0.55, 0.69] |

Median latency per query: bm25 0.5 ms, dense 8.3 ms, hybrid 8.1 ms,
hybrid_rerank 673 ms (p95: 1.1 / 9.4 / 9.0 / 726 ms).

Figures: [ndcg_by_category.png](results/main/ndcg_by_category.png),
[robustness_drop.png](results/main/robustness_drop.png),
[latency_vs_quality.png](results/main/latency_vs_quality.png),
[distractor_delta.png](results/distractor/distractor_delta.png).

### Observations

1. **Every strategy degrades sharply under query shift.** On the same 20
   information needs, nDCG@10 drops by between 0.32 and 0.59 going from
   exact wording to paraphrased, terminology or distractor wording. All 12
   drops have p < 0.002 in a paired randomization test
   ([robustness.csv](results/main/robustness.csv)). BM25 drops the most on
   terminology mismatch (0.938 → 0.350). Dense retrieval drops the least
   there (0.874 → 0.551).
2. **Hybrid RRF is the best strategy overall:** nDCG@10 is 0.704, against
   0.587 for BM25 (Holm-adjusted p = 0.0006) and 0.642 for dense (p_holm =
   0.033). Within individual categories, most pairwise differences are *not*
   significant after correction, because there are only 16–20 queries per
   category ([significance.csv](results/main/significance.csv)).
3. **Cross-encoder reranking made results worse** in this setup: nDCG@10
   fell from 0.704 to 0.622 (p_holm = 0.003), while each query took about
   80× longer. Most of the loss is on distractor-context queries (0.578 →
   0.364). Reranking improved 24 queries and hurt 43.
4. **Hard-negative distractor documents** (59 AST/bytecode chunks) reduced
   nDCG@10 for every strategy, by between 0.014 and 0.026 overall (p_holm ≤
   0.035). The largest per-category drop was hybrid_rerank on distractor
   queries (−0.061). Distractors entered a top-5 list for 37 (bm25), 17
   (dense), 25 (hybrid) and 40 (hybrid_rerank) of the 96 queries
   ([deltas.csv](results/distractor/deltas.csv)).
5. **Distractor audit:** all 108 (need, distractor) pairs that reached any
   top-5 list were read. 102 do not answer the need. 6 *partially* answer it.
   For example, the docs for the `ast` For node state that `orelse` runs when
   the loop wasn't broken out of. Following the protocol, these are reported
   in [audit.csv](results/distractor/audit.csv) and the labels are left
   unchanged. Counting them as relevant does not bring any strategy back to
   its clean-index score ([audit_impact.csv](results/distractor/audit_impact.csv)).
   Adding relevant items also raises the ideal DCG, which is why some of the
   "lenient" scores are lower.

### Ablations ([summary.csv](results/ablation/summary.csv), all queries, nDCG@10, paired p against the default; not corrected for multiple comparisons)

| ablation | setting | strategy | nDCG@10 | Δ vs default | p |
|---|---|---|---|---|---|
| RRF k | 10 / **60** / 100 | hybrid | 0.717 / **0.704** / 0.704 | +0.014 / — / 0.000 | 0.029 / — / 0.94 |
| rerank depth | 10 / **20** / 50 | hybrid_rerank | 0.662 / **0.622** / 0.601 | +0.041 / — / −0.021 | <0.001 / — / 0.049 |
| rerank candidates | **hybrid** / dense | hybrid_rerank | **0.622** / 0.656 | — / +0.035 | — / 0.002 |
| BM25 stop words | **removed** / kept | bm25 | **0.587** / 0.579 | — / −0.007 | — / 0.61 |
| dense encoder | **MiniLM-L6** / bge-small | dense | **0.642** / 0.664 | — / +0.021 | — / 0.43 |
| dense encoder | **MiniLM-L6** / bge-small | hybrid | **0.704** / 0.683 | — / −0.021 | — / 0.12 |
| dense max length | 256 / **512** | dense | 0.673 / **0.642** | +0.031 / — | 0.043 / — |

**Bold** marks the default setting. The defaults were fixed before any
results were seen and have **not** been re-tuned on these results, because
the 96 queries are the test set.

* The less the cross-encoder reorders, the better: depth 10 beats 20, which
  beats 50. Reranking dense candidates also beats reranking hybrid
  candidates.
* A shorter dense input (256 tokens) scored *higher* than 512, even though
  256 truncates most chunks.
* RRF k, stop-word removal and the choice of encoder make little or no
  significant difference.

### Hypotheses (not tested here)

These are possible explanations for the observations, not findings:

* **Reranking:** the cross-encoder was trained on MS MARCO web queries. Its
  input is limited to 512 tokens for the query and passage together, so long
  distractor-context queries push part of the passage out. It may also be
  rewarding passages that match the *misleading context* rather than the
  actual question. A domain-adapted or larger reranker might behave
  differently.
* **Max length:** MiniLM was trained on short inputs. Mean-pooling over 512
  tokens may dilute the embedding with code and grammar lines that come
  after the passage's key sentence. That sentence usually sits near the
  beginning of a chunk, under its heading.
* **BM25 on exact queries:** the exact queries were written while reading
  the source chunk, so they share its vocabulary. This favours lexical
  matching by construction (see Limitations).


---

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                         # unit tests (some load small models on first run)
python -m queryshift.experiments.run all       # main + distractor + ablation → results/
python scripts/make_tables.py                  # results/tables.md (tables used in this README)

uvicorn queryshift.api.app:app --port 8000     # REST API, docs at http://localhost:8000/docs
streamlit run dashboard/app.py                 # interactive dashboard
```

The first run downloads three models from the Hugging Face Hub (about 250 MB
in total). After that everything runs offline on the CPU.

### Rebuilding the data (optional)

The corpus and the labels are committed, so you don't need to rebuild them.
They can be regenerated, which needs CPython **3.11**, because the corpus is
defined by its bundled `pydoc_data.topics`:

```bash
python scripts/build_corpus.py      # data/corpus/*.jsonl + manifest.json (sha256 of every input)
python scripts/pool_candidates.py   # judging pool (union of every strategy's top 5)
python scripts/finalize_labels.py   # judgments.jsonl + frozen queries.jsonl + labels_manifest.json
```

`scripts/build_corpus.py` reads the distractor sources (`library/ast.rst`,
`library/dis.rst`) from the python.org macOS install. On other systems, pass
`--docs-dir` pointing to a CPython 3.11 `Doc/` source tree.

---

## Project layout

```
queryshift/
  config.py              ExperimentConfig (all hyper-parameters), paths, seeding
  errors.py              typed exceptions (CorpusError, QuerySetError, IndexNotBuiltError, …)
  corpus/                chunking, reST cleaning, corpus build, Chunk store + validation
  indexing/              BM25 index (tokenizer, stop words), dense index (SentenceTransformer + FAISS, cached)
  retrieval/             Retriever protocol, bm25, dense, hybrid (RRF), rerank (cross-encoder), factory
  evaluation/            metrics (pure), stats (bootstrap, permutation, Holm), queries, runner
  experiments/run.py     CLI for main / distractor / ablation experiments
  api/app.py             FastAPI service
dashboard/app.py         Streamlit UI
scripts/                 corpus build, pooling, label finalisation, table rendering
tests/                   pytest suite (metrics checked against hand-computed values)
data/corpus/             chunks.jsonl (212), distractors.jsonl (59), manifest.json
data/queries/            queries.jsonl (96, frozen), judgments.jsonl, pool.json, labels_manifest.json
results/                 generated CSV / JSON / PNG and tables.md
implementaion_plan/      learning roadmap, implementation plan, paper plan, progress tracker
```

Dependencies flow one way: `corpus → indexing → retrieval → evaluation →
experiments → api / dashboard`. The metrics never import a model.

---

## Data

### Corpus
* **Main corpus:** the Python 3.11 *Language Reference* topics shipped with
  CPython in `pydoc_data.topics` (PSF License). Library Reference topics
  (`stdtypes`, `string`, `pdb`) are excluded; the list and the reasons are in
  `data/corpus/manifest.json`.
* **Chunking:** a new chunk starts at every section heading. Paragraphs are
  then packed greedily up to `max_words = 230` (`min_words = 80`), with **no
  overlap**. This gives 212 chunks.
* **Deduplication:** aggregate topics (`compound`, `execmodel`,
  `specialnames`) repeat paragraphs from specific topics, so they are
  processed last and repeated paragraphs are dropped. Every passage of text
  lives in exactly one chunk, so the ground truth is unambiguous.
* **ASCII-table borders** are stripped before chunking. They carry no content
  but used up to 2,000 subword tokens per chunk.
* **Distractor documents:** `library/ast.rst` and `library/dis.rst` (59
  chunks). They use the same vocabulary (With, Try, Yield, Lambda, RAISE, …)
  but describe AST nodes and bytecode, not language semantics.

### Queries and ground truth
* 20 information needs × 4 variants (exact / paraphrased / terminology /
  distractor-context), plus 16 multi-concept queries, for **96 queries** in
  total. Variants of the same need share identical labels, so differences
  between categories come from the wording alone.
* **Relevance (binary):** a chunk is relevant if it contains text that
  directly answers the query. For a multi-concept query, it must directly
  answer at least one of the required parts.
* **Protocol:**
  1. Write each need while reading its source chunk.
  2. Pool the union of every strategy's top 5 across all variants (576
     candidate pairs).
  3. Judge every candidate and log the judgment with a reason in
     `data/queries/judgments.jsonl`.
  4. Freeze the labels, recording their SHA-256 hash in `labels_manifest.json`.

  This was done **before any metric was computed**. The judgments break down
  as 54 seed, 149 read, 427 screened and 4 assessor-added. "Screened" means
  the chunk's text does not mention the concept the need asks about at all.
  "Assessor-added" means a relevant chunk that no strategy retrieved.
* Labels have 1–6 relevant chunks per query.

> **Who labelled the data.** The queries and relevance judgments were
> produced by an AI assistant (Claude) reading the chunk text, following the
> protocol above. They have **not yet been reviewed by a human**. A human
> second pass is required before the labels can be called "manually
> verified" (see Limitations).

---

## Method details

* **Metrics** (`queryshift/evaluation/metrics.py`): Recall@5, Precision@5,
  MRR@10, nDCG@10 (binary gain, `log2(i+1)` discount, ideal DCG capped at k),
  and Recall@10. Precision@k always divides by k. Duplicate IDs are counted
  once. Each metric is checked against hand-computed examples in
  `tests/test_metrics.py`.
* **Statistics** (`queryshift/evaluation/stats.py`): 95% percentile
  bootstrap CIs (2,000 resamples, seed 42), a two-sided paired sign-flip
  randomization test (10,000 samples, p = (b+1)/(n+1)), and Holm–Bonferroni
  correction within each category family.
* **Latency:** `time.perf_counter` around each `search()` call, after 3
  warm-up queries. Reported as median and p95, on the CPU only (Apple M1,
  8 cores, 8 GB RAM, `torch` with 4 threads, `OMP_NUM_THREADS=1`).
* **Reproducibility:** fixed seeds (`random`, `numpy`, `torch`); pinned
  `requirements.txt`; every run writes `metadata.json` with its config,
  package versions, hardware, and the SHA-256 hashes of the corpus and
  labels. Metric values are deterministic across runs (tested); latency is
  not.

## Assumptions and limitations

* **Labels were produced by an AI assistant, not by a human.** The queries
  and the 634 judgments were written by Claude reading the chunk text. They
  are a careful, logged first pass, but they are *not* human-verified. Before
  any publication claim, a human should review `queries.jsonl` and
  `judgments.jsonl`, ideally with a second annotator and Cohen's κ.
  "Screened" judgments rest on a keyword screen plus the chunk title, not a
  full reading.
* **The pool is shallow:** only the top 5 of four systems were judged.
  Relevant chunks ranked lower may be unlabelled, which biases Recall@10 and
  nDCG@10 downward for every system. Four relevant chunks that no system
  retrieved were added by the assessor.
* **Small sample:** 20 needs × 4 variants plus 16 multi-concept queries, so
  the CIs are wide and most per-category differences are not significant.
* **One domain and one language** (the Python Language Reference, in
  English), in a single, static snapshot.
* **Query construction bias:** a single author wrote the queries while
  reading the chunks. The exact category is lexically aligned with the
  documents by design. The terminology and distractor categories reflect one
  author's idea of realistic shift, not real user logs.
* **Truncation:** 22 of the 271 chunks exceed 512 tokens and are truncated by
  the encoders. The cross-encoder also truncates long query + passage pairs.
* **Off-the-shelf models with no fine-tuning;** one setting per
  hyper-parameter apart from the listed ablations. The ablation p-values are
  not corrected for multiple comparisons.
* **Latency** comes from a single laptop CPU. The numbers fluctuate between
  runs; the ablation run was partly concurrent with other work, so its
  latencies are higher than in the main run. Only the main-run latencies
  are reported as results.
* **Retrieval only:** no answer generation was evaluated. The project
  assumes that better retrieval leads to better RAG answers, but does not
  test that.

## Changelog
* 2026-11-28: ASCII-table borders stripped and the dense max length set to
  512, both **before** the queries were written (corpus rebuilt to 212
  chunks). Labels frozen (sha256 in `data/queries/labels_manifest.json`).
  Then main, distractor and ablation runs.

## License and attribution
The corpus text is from the Python 3.11 documentation, © Python Software
Foundation, distributed under the PSF License. The models are downloaded
from the Hugging Face Hub under their own licenses.

