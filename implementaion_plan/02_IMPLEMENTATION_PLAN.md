# QueryShift — Learning-First Implementation Plan

> You write every line of code. This plan says **what** to build, **why**,
> **what to learn first**, and **how to tell whether it works**. It does not
> contain the solutions.
>
> Source documents: [../promt.md](../promt.md) (requirements) and
> [../ARCHITECTURE.md](../ARCHITECTURE.md) (design).

---

> **New to programming or AI? Start with
> [01_LEARNING_ROADMAP.md](01_LEARNING_ROADMAP.md)** and finish blocks F1–F4 and
> F11 before Phase 0. Each phase below lists the roadmap topics it needs.

## How we work together

1. **Before each phase**, ask me to teach that phase's "Learn" topics. I
   explain the topic, work through the math by hand with you, and give you
   small exercises.
2. **You implement** the "Build" items yourself.
3. **You write the tests** listed under "Verify" and run `pytest`.
4. **Ask me to review**, e.g. "review my bm25_index.py". I point out bugs and
   ask you questions, but I don't rewrite your code.
5. **Answer the self-check questions** in your own words in
   `docs/lab_notebook.md`. That notebook becomes the raw material for the paper.
6. **Exit criteria:** a phase is finished when its tests pass *and* you can
   answer its self-check questions without notes.

**Ground rules (from promt.md):** never invent results or labels, keep observed
results apart from hypotheses, fix the seeds, and keep each step small and
verified before starting the next.

---

## Big picture: what you are building and why

A **RAG** (Retrieval-Augmented Generation) system has two stages:

1. **Retrieve:** find the passages relevant to a question.
2. **Generate:** an LLM answers using those passages.

If retrieval misses the right passage, even a perfect LLM gives a wrong or
hallucinated answer. This project studies **only the retrieval stage**, which
is why there's no chatbot. The question is how fragile each retrieval method
becomes when users phrase questions differently from the documents. That
change in phrasing is called **query distribution shift**.

You compare four retrievers:

| Strategy | How it matches | Expected strength | Expected weakness |
|---|---|---|---|
| BM25 | Exact word overlap, weighted by rarity | Exact terms and identifiers | Synonyms and paraphrases |
| Dense | Meaning, via embedding vectors | Paraphrases | Rare tokens and exact names |
| Hybrid (RRF) | Fuses the two rankings | Robust overall | Inherits both weaknesses partly |
| Hybrid + cross-encoder | Rereads each (query, passage) pair jointly | Highest precision | Slow |

The "expected" columns are **hypotheses**. Your experiments either confirm
them or refute them, and either outcome is publishable.

---

## Phase 0: Setup and foundations (1–2 days)

**Learn**
- Python virtual environments, `pip`, and pinning dependencies.
- `git` basics: commit after each passing step. Your commit history shows how
  the project developed, which is good resume evidence.
- Python package layout: `__init__.py`, `python -m`, absolute imports.
- `pytest` basics: test functions, fixtures, `pytest.ini`, markers.
- `dataclasses` and type hints.

**Build**
- `git init`, `.gitignore`, a `python3.11 -m venv .venv` environment, and a
  `requirements.txt` that you fill in as you go.
- An empty package skeleton matching ARCHITECTURE.md §3.
- `queryshift/config.py`: an `ExperimentConfig` dataclass (paths, seed, model
  names, k values) plus a `set_seed(seed)` function that seeds `random`,
  `numpy` and `torch`.
- `queryshift/errors.py`: typed exceptions such as `CorpusError`,
  `IndexNotBuiltError` and `LabelError`.

**Verify**
- A test showing that `set_seed(42)` followed by `np.random.rand()` gives the
  same value twice.

**Self-check**
- Why does a research project need fixed seeds when BM25 is deterministic?
  Which parts of the pipeline are *not* deterministic?
- Why do you need typed exceptions instead of `raise Exception("...")`?

---

## Phase 1: Corpus and chunking (3–4 days)

**Learn**
- What a "corpus", "document", "passage" and "chunk" are.
- Chunking strategies: fixed-size, sentence-based, heading-aware, and with or
  without overlap. You need to know the trade-off: larger chunks hold more
  context but dilute the match.
- Why **this project uses no overlap**: overlap would make the same sentence
  appear in two chunks, which makes the ground-truth labels ambiguous.
- Deduplication, and why aggregate topics (`compound`, `execmodel`,
  `specialnames`) must be processed last.
- Hashing (`sha256`) for reproducibility: the manifest proves which input
  produced which corpus.
- JSONL format.

**Explore first (no code yet)**
In a Python REPL, run
`from pydoc_data.topics import topics; len(topics); list(topics)[:20]`.
Read about 5 topics. Notice which ones are Language Reference topics and which
belong to the Library Reference (for example the `typesseq` and
`string-methods` topics). Write down your own rule for what to include and
what to exclude, and why. This is a **research decision**, and the paper must
justify it.

**Build**
- `corpus/store.py`: a `Chunk` dataclass (`chunk_id`, `topic`, `section`,
  `text`, `n_words`, `is_distractor`) plus load and validate functions. Reject
  duplicate IDs and empty text.
- `corpus/chunking.py`: heading detection, then greedy paragraph packing up to
  `max_words`, then splitting of oversized paragraphs.
- `corpus/rst_clean.py`: minimal reST-to-plain-text cleaning for the
  distractor documents (`library/ast.rst`, `library/dis.rst`).
- `corpus/build.py` and `scripts/build_corpus.py`: write
  `data/corpus/chunks.jsonl`, `distractors.jsonl` and `manifest.json` (source
  hashes, exclusions, chunking parameters, counts).
- Tune `max_words` **once** so the corpus has 150–250 chunks, record the
  value, then freeze it.

**Verify (tests)**
- Chunking never exceeds `max_words` except for a single unsplittable line.
- No paragraph appears in two chunks.
- Chunk IDs are unique and stable: building twice gives the same sha256.
- The chunk count is in [150, 250].

**Self-check**
- Why must `max_words` be frozen *before* you write queries?
- What breaks in evaluation if the same paragraph appears in two chunks?
- Why are `ast.rst` and `dis.rst` *good* distractors and not random noise? (Hint: hard negatives.)

---

## Phase 2: BM25 lexical retrieval (2–3 days)

**Learn (work through this math by hand before coding)**
- Tokenization: lowercasing, splitting, and stop words, plus what happens to
  identifiers like `__init__` or `yield`.
- TF-IDF intuition, then the BM25 formula:

  `score(q, d) = Σ_{t∈q} IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))`

  - `k1` controls term-frequency saturation, and `b` controls length
    normalisation.
  - IDF: rare terms count more.
- An exercise: with 3 tiny documents, compute one BM25 score on paper, then
  check it against `rank_bm25`.

**Build**
- `indexing/bm25_index.py`: a tokenizer with a stop-word on/off switch (it's
  needed for an ablation later) and a wrapper around `rank_bm25.BM25Okapi`.
- `retrieval/base.py`: a `Retriever` protocol with
  `search(query, k) -> list[RetrievalResult]`, where `RetrievalResult` holds
  `chunk_id`, `score` and `rank`.
- `retrieval/bm25.py`.

**Verify**
- A query that uses the exact words of one chunk ranks that chunk first.
- Results are sorted by score, ranks are 1..k, and there are no duplicate IDs.
- Ties are broken deterministically (for example by `chunk_id`). This matters
  for reproducibility.
- Searching before the index is built raises `IndexNotBuiltError`.

**Self-check**
- Why does BM25 fail on "how do I make a function remember state between calls" when the document says "closure"?
- What does `b = 0` mean in practice?

---

## Phase 3: Dense retrieval with embeddings and FAISS (3–4 days)

**Learn**
- Embeddings: text becomes a vector, and similar meanings end up nearby.
- **Bi-encoders** (Sentence-BERT): the query and the document are encoded
  *separately*, which is fast because the document vectors are precomputed.
- Cosine similarity versus inner product: after **L2-normalising**, the
  inner product equals cosine similarity. That's why the design uses
  `IndexFlatIP`.
- FAISS index types: `Flat` (exact) versus `IVF` or `HNSW` (approximate).
  Exact search is right at about 300 chunks, and the paper should say why.
- Model details: `all-MiniLM-L6-v2` (384 dimensions) and `bge-small-en-v1.5`.
  BGE expects a *query instruction prefix*. Read the model card.
- The max sequence length and truncation. Check whether your 230-word chunks
  fit inside the model's token limit, because truncated text is never seen by
  the model.

**Build**
- `indexing/dense_index.py`: encode chunks in batches, normalise, add them to
  `faiss.IndexFlatIP`, and cache the embeddings to disk with a key made of the
  model name and the corpus hash.
- `retrieval/dense.py`.

**Verify** (mark these tests `@pytest.mark.models`)
- The embeddings have unit norm, and their dimension matches the model.
- A cache hit returns identical vectors.
- A paraphrase of a chunk's sentence retrieves that chunk in the top 5.
- FAISS scores equal the NumPy `q @ D.T` scores (a sanity check).

**Self-check**
- What would go wrong if you forgot to normalise the vectors?
- Why might dense retrieval *lose* to BM25 on a query like "what does `nonlocal` do"?

---

## Phase 4: Hybrid retrieval with Reciprocal Rank Fusion (1–2 days)

**Learn**
- Why you can't just add BM25 and cosine scores: they're on different scales.
- **RRF** (Cormack et al., 2009): `RRF(d) = Σ_{r∈rankers} 1 / (k + rank_r(d))`,
  usually with `k = 60`.
- Exercise: fuse two 5-item rankings by hand for k = 10 and k = 60, and see
  how `k` flattens the influence of the top ranks.

**Build**
- `retrieval/hybrid.py`: takes N retrievers, gets the top-`depth` list from
  each, and fuses them. Decide and document what happens to a document that
  appears in only one list.
- `retrieval/factory.py`: builds any strategy from the config.

**Verify**
- A test that compares against your hand-computed fusion.
- A document ranked first in both lists ranks first after fusion.
- The result is deterministic under ties.

**Self-check**
- RRF ignores the actual scores. When is that a strength, and when a weakness?

---

## Phase 5: Cross-encoder reranking (2 days)

**Learn**
- **Cross-encoders** read the query and the passage *together* (full
  attention between them), so they're more accurate but have to run once per
  pair. That's why they *rerank* a short candidate list instead of searching
  the whole corpus.
- Two-stage retrieval, where candidate depth trades recall against cost.
- Model: e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`, which was trained on
  MS MARCO. Ask yourself whether it suits Python docs (domain shift).

**Build**
- `retrieval/rerank.py`: wraps any first-stage retriever (hybrid or dense,
  which the ablation needs), takes the top `depth` candidates, scores the
  pairs, and re-sorts them.

**Verify**
- The output is a reordering of the input candidates, with nothing new added.
- With `depth = k`, the result set is identical and only the order changes.

**Self-check**
- Reranking can never improve Recall@5 beyond what's possible with the
  candidates. Why? And what is the maximum Recall@5 after reranking top-20?

---

## Phase 6: Evaluation metrics (2–3 days). The most important code for the paper's correctness.

**Learn (compute everything by hand first)**
For a ranked list `R` and a set of relevant IDs `Rel`:
- **Precision@k** = |top-k ∩ Rel| / k
- **Recall@k** = |top-k ∩ Rel| / |Rel|
- **MRR@k** = 1 / (rank of the first relevant item), or 0 if no relevant item
  is in the top k
- **nDCG@k** with binary gain: `DCG = Σ_{i=1..k} rel_i / log2(i+1)`, and
  `IDCG` = the DCG of the ideal ordering (all relevant items first, capped at
  k). Then `nDCG = DCG / IDCG`.
- Edge cases: empty `Rel` (raise an error, don't return 0), duplicate IDs in
  `R`, and `len(R) < k`.
- Macro-averaging: average over queries, then compare per category.

**Build**
- `evaluation/metrics.py`: **pure functions**, with no model imports.

**Verify**
- At least 3 hand-worked examples per metric, with your paper calculations
  pasted as comments in the test.
- Perfect ranking gives 1.0, and no relevant results give 0.0.
- nDCG@k with |Rel| > k still reaches 1.0 when the top k are all relevant.

**Self-check**
- Why is Precision@5 bounded above by |Rel|/5 when a query has only 1
  relevant chunk? How does that affect your interpretation of the exact
  queries versus the multi-concept ones?

---

## Phase 7: Statistics (2 days)

**Learn**
- Why averages alone are not enough: with 20 queries per category, the noise
  is large.
- **Bootstrap confidence intervals:** resample the queries with replacement
  (e.g. 10,000 times, seeded) and take the 2.5th and 97.5th percentiles.
- **Paired randomization (permutation) test:** for each query, randomly swap
  the two systems' scores, then compare the observed mean difference against
  that null distribution. It's paired because both systems answer the *same*
  queries.
- Multiple comparisons: why many tests inflate false positives (mention
  Holm–Bonferroni in the paper).

**Build**
- `evaluation/stats.py`.

**Verify**
- Identical inputs give p ≈ 1 and a CI of zero width.
- A strongly separated synthetic case gives p < 0.01.
- A fixed seed gives identical output on every run.

---

## Phase 8: Queries and ground-truth labels (5–7 days). The core research contribution, done carefully by you.

**Learn**
- Test collections in IR (the Cranfield paradigm), relevance judgments,
  **pooling** (as in TREC), and labelling bias.
- Why labels must be **frozen before any metric is computed** (to avoid
  tuning your labels toward your results).

**Do**
1. Pick 20 information needs by *reading chunks*. Spread them across topics.
2. For each need, write 4 variants:
   - **exact:** wording taken from the chunk
   - **paraphrased:** the same meaning in new words
   - **terminology:** vocabulary from other languages or casual speech
     ("destructor", "ternary operator", "static method in Java")
   - **distractor:** the real question embedded in misleading or irrelevant
     context
3. Write 16 **multi-concept** queries, each needing 2 or more chunks from
   different topics.
4. Save them to `data/queries/queries.jsonl` with fields `qid`, `need_id`,
   `category`, `text` and `relevant_ids`.
5. **Pooling:** `scripts/pool_candidates.py` collects the union of every
   strategy's top 5 for every query. You then judge each candidate by reading
   it, and log each judgment (`qid`, `chunk_id`, `relevant`, `reason`) to
   `data/queries/judgments.jsonl`.
6. Freeze the labels: record their sha256 in the run metadata. From then on,
   any label change must be logged with a reason.

> I can review your queries for ambiguity, but **you make the relevance
> judgments**. That's what makes the labels "manually verified" and honest to
> report.

**Verify**
- A validator test: every `relevant_id` exists in the corpus; the 4
  categories of each need share the same labels; each multi-concept query has
  ≥2 relevant chunks from ≥2 topics; and no query has an empty label set.

**Self-check**
- How might writing queries *while reading the chunk* bias the exact category in favour of BM25? Note this for the paper's Limitations section.

---

## Phase 9: Experiment runner and experiments (4–5 days)

**Learn**
- Latency measurement: warm-up runs, `time.perf_counter`, median versus p95,
  and fixed thread counts (`torch.set_num_threads`).
- Run metadata: git commit, hardware, package versions, model names, and the
  corpus and label hashes.

**Build**
- `evaluation/runner.py`: for each strategy and query, it calls retrieve, then
  metrics, then records a per-query row (including latency) to CSV.
- `experiments/run.py`: a CLI with subcommands `main`, `distractor`,
  `ablation` and `all`, writing to `results/<experiment>/` (`per_query.csv`,
  `summary.csv`, `stats.json`, `metadata.json`, `*.png`).

**Experiments** (ARCHITECTURE.md §4)
1. **Main:** 4 strategies × 5 categories.
2. **Distractor documents:** a clean index versus clean + distractors, with
   per-strategy deltas. Then **hand-audit** every distractor chunk that
   reaches a top-5 list.
3. **Ablations:** RRF k ∈ {10, 60, 100}; rerank depth ∈ {10, 20, 50}; rerank
   over dense versus hybrid candidates; stop words on/off; MiniLM versus BGE.
4. **Stats:** a CI for every cell, and paired tests on nDCG@10.
5. **Latency:** median and p95 per strategy.

**Verify**
- A smoke test on 3 queries and a tiny corpus that runs end to end in a few
  seconds.
- Running the same experiment twice gives identical metric CSVs (latency will
  differ, which is expected).

**Then:** write down your observations *before* interpreting them, in two
separate lists: "Observed" and "Hypothesised explanation".

---

## Phase 10: FastAPI service (1–2 days)

**Learn**: REST, Pydantic models, dependency injection and startup loading
(build the indexes once), and HTTP error codes.

**Build** `api/app.py` with these endpoints:
- `GET /health`
- `POST /search` with body `{query, strategy, k}`
- `POST /compare`, which runs all strategies side by side
- `GET /metrics`, which serves the saved summary results (it never recomputes
  them on the fly)

**Verify**: tests with FastAPI's `TestClient`: an invalid strategy returns
422 or 400, and `k ≤ 0` is rejected.

---

## Phase 11: Streamlit dashboard (2 days)

**Build** `dashboard/app.py` with:
- query input and strategy selection
- the retrieved chunks with their source references (topic and section)
- side-by-side ranking comparison, highlighting chunks that are relevant when
  the query comes from the test set
- metric tables and charts loaded from `results/`

**Learn**: `st.cache_resource` for the models, and the choice between calling
the API and importing the library directly. Pick one and justify it.

---

## Phase 12: README and paper (1 week). See [03_RESEARCH_PAPER_PLAN.md](03_RESEARCH_PAPER_PLAN.md).

The README should cover: purpose, setup, how to reproduce each experiment
with one command each, the results tables (copied from `results/`, never
typed by hand), the hypotheses kept separate from the observations,
limitations, and the licence and attribution (PSF docs).

---

## Suggested timeline (about 7–8 weeks part-time)

| Week | Phases |
|---|---|
| 1 | 0, 1 |
| 2 | 2, 3 |
| 3 | 4, 5, 6 |
| 4 | 7, start 8 |
| 5 | finish 8 (labels frozen) |
| 6 | 9 (all experiments) |
| 7 | 10, 11 |
| 8 | 12 (README and paper) |

## Resume bullets (fill in with *your real numbers* at the end)

- Designed and built QueryShift, a reproducible benchmark measuring the
  robustness of BM25, dense (FAISS), RRF-hybrid and cross-encoder-reranked
  retrieval under 5 types of query shift, on a corpus of `<N>` chunks and
  `<M>` manually labelled queries.
- Implemented IR metrics (Recall@k, MRR, nDCG) and statistical testing
  (bootstrap CIs, paired permutation tests); found that `<observed finding>`.
- Shipped a FastAPI service and a Streamlit dashboard for interactive
  comparison of the strategies; wrote a research paper on the results.
