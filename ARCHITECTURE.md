# QueryShift — Architecture and Development Plan

## 1. Research question

How do BM25, dense, hybrid (RRF) and hybrid + cross-encoder reranking retrieval
behave when the query distribution shifts away from the document wording —
paraphrase, terminology mismatch, multi-concept needs, and irrelevant
distractor context — and when hard-negative distractor *documents* are added
to the index?

## 2. Data design

### 2.1 Corpus (main)
* **Source:** Python 3.11 Language Reference topics as shipped in the CPython
  standard library module `pydoc_data.topics` (generated from the official
  docs, PSF License). Available offline, pinned to the interpreter version, so
  anyone with CPython 3.11.x can regenerate the identical corpus.
* **Exclusions:** `debugger` (pdb manual; a tool manual, not language
  semantics) — documented in the corpus manifest.
* **Deduplication:** several topics are aggregates (`compound`,
  `specialnames`, `execmodel`) that repeat paragraphs of more specific topics.
  Topics are processed specific-first, aggregates last, and any paragraph
  already emitted is dropped. This guarantees each passage of text lives in
  exactly one chunk, which is required for unambiguous ground truth.
* **Chunking:** heading-aware paragraph packing. A new chunk starts at every
  section heading; paragraphs are packed greedily up to `max_words`; an
  oversized paragraph is split on line boundaries. No overlap (overlap would
  make the same sentence relevant in two chunks).
  `max_words` is tuned once so the corpus lands in 150–250 chunks, then frozen
  (`max_words = 230`, `min_words = 80` → 212 chunks).
* **ASCII-table borders** (`+----+`, `|====|`) are stripped before chunking:
  they carry no content but cost hundreds of subword tokens (the operator
  precedence table alone was 2,202 tokens).
* **Encoder length:** median chunk ≈ 325 subword tokens, so the dense
  encoders run with `max_seq_length = 512` (MiniLM's default of 256 would
  truncate 185 / 271 chunks). 22 / 271 chunks still exceed 512 tokens and
  are truncated — reported as a limitation, and 256 vs 512 is an ablation.
* **Chunk ID:** `<topic>-<nn>`; source reference = topic key + section title.

### 2.2 Distractor documents (hard negatives)
* **Source:** `library/ast.rst` and `library/dis.rst` from the same bundled
  CPython 3.11 docs. They use the same vocabulary (With, Try, Yield, Lambda,
  RAISE, …) but describe AST node classes / bytecode, not language semantics,
  so they should not answer the test queries.
* **Audit:** after the distractor experiment, every distractor chunk that
  enters any top-5 list is reviewed by hand; any that actually answers a query
  is reported (not silently relabelled).

### 2.3 Queries and ground truth
Paired design to isolate the effect of query shift:

| Category | Count | Construction |
|---|---|---|
| exact | 20 | Wording taken from the document |
| paraphrased | 20 | Same need as an exact query, reworded |
| terminology | 20 | Same need, vocabulary from other languages / colloquial usage |
| distractor | 20 | Same need, embedded in irrelevant / misleading context |
| multi_concept | 16 | Needs ≥2 chunks from different topics |

* The first four categories share 20 base information needs, so their
  relevance labels are identical per need. Differences across these categories
  are therefore caused by the query wording, not by the target.
* **Relevance definition (binary):** a chunk is relevant iff it contains text
  that directly answers the query (for multi-concept: directly answers at
  least one required part).
* **Labelling protocol:** (1) author the need from a chunk being read;
  (2) pooled review — union of top-5 from every strategy over all variants,
  each candidate judged and the judgement logged in
  `data/queries/judgments.jsonl` (with a `basis`: seed / read / screened /
  assessor_added); (3) labels frozen *before* any metrics are computed
  (`data/queries/labels_manifest.json` holds the sha256). Labels are produced by the assistant reading chunk text; a human
  second-pass review is recommended (see README limitations).

## 3. Software architecture

```
queryshift/
  config.py           ExperimentConfig dataclass, seeding, paths
  errors.py           typed exceptions
  corpus/
    chunking.py       heading detection, paragraph packing
    rst_clean.py      minimal reST → text for distractor docs
    build.py          builds data/corpus/*.jsonl + manifest (sha256)
    store.py          Chunk dataclass, load/validate corpus
  indexing/
    bm25_index.py     tokenizer + rank_bm25 Okapi index
    dense_index.py    SentenceTransformer encoder + FAISS IndexFlatIP, embedding cache
  retrieval/
    base.py           Retriever protocol, RetrievalResult
    bm25.py / dense.py
    hybrid.py         Reciprocal Rank Fusion
    rerank.py         Cross-encoder reranker over hybrid candidates
    factory.py        build retrievers from config
  evaluation/
    metrics.py        Recall@k, Precision@k, MRR@k, nDCG@k (pure functions)
    stats.py          bootstrap CIs, paired randomization test
    queries.py        query/ground-truth loading and validation
    runner.py         run strategy × query set, record per-query metrics + latency
  experiments/
    run.py            main / distractor / ablation experiments → results/
  api/app.py          FastAPI service (search, compare, metrics)
dashboard/app.py      Streamlit UI
scripts/              corpus build, pooling, label finalisation
tests/                pytest unit tests
data/                 corpus, distractors, queries (versioned inputs)
results/              generated CSV/JSON/PNG (outputs)
```

Dependency direction: `corpus → indexing → retrieval → evaluation →
experiments → api/dashboard`. Evaluation never imports models; metrics are
pure and tested against hand-computed values.

## 4. Experiments

1. **Main:** 4 strategies × 5 categories on the clean corpus.
2. **Distractor documents:** same, on clean vs clean+distractor index; report
   per-strategy deltas.
3. **Ablations:**
   * RRF constant k ∈ {10, 60, 100}
   * Rerank candidate depth ∈ {10, 20, 50}
   * Reranking over dense-only candidates vs hybrid candidates
   * BM25 stop-word removal on/off
   * Dense encoder: all-MiniLM-L6-v2 vs bge-small-en-v1.5 (with BGE's query instruction)
   * Dense max sequence length: 256 vs 512 tokens
4. **Statistics:** per-query metrics; 95 % bootstrap CIs (seeded); paired
   randomization tests on nDCG@10 between strategies.
5. **Latency:** per-query wall clock (`perf_counter`), after warm-up, median
   and p95; CPU-only, hardware recorded in run metadata.

## 5. Reproducibility
* Fixed seeds (`random`, `numpy`, `torch`), fixed thread count.
* Pinned `requirements.txt`; model names recorded; corpus/query sha256 in
  run metadata.
* All experiments driven by one CLI: `python -m queryshift.experiments.run`.

## 6. Development order (each step ends with tests passing)
1. Corpus building + chunk store → tests
2. BM25 / dense indices and retrievers, RRF, rerank → tests
3. Metrics, stats, runner → tests (hand-computed cases)
4. Query authoring + pooled labelling (labels frozen)
5. Experiments → results
6. FastAPI, Streamlit, README with observed results vs hypotheses
