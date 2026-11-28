# QueryShift — Master Tracker (work top to bottom)

**This is the single source of truth for progress.** Do the steps in number
order. When a step is finished, change `[ ]` to `[x]`. While working on it,
use `[~]`.

Each step has a tag:
- 📘 **LEARN**: study the concept (details in [01_LEARNING_ROADMAP.md](01_LEARNING_ROADMAP.md))
- 🛠️ **BUILD**: write code and tests (details in [02_IMPLEMENTATION_PLAN.md](02_IMPLEMENTATION_PLAN.md))
- 🔬 **RESEARCH**: make research decisions, read papers, label data, run experiments
- 📝 **DOC**: write in the lab notebook, README or paper (details in [03_RESEARCH_PAPER_PLAN.md](03_RESEARCH_PAPER_PLAN.md))
- ✅ **CHECK**: a self-test before moving on

Files in this folder, in reading order:
`00_MASTER_TRACKER.md` (this file), then `01_LEARNING_ROADMAP.md`, then
`02_IMPLEMENTATION_PLAN.md`, then `03_RESEARCH_PAPER_PLAN.md`.

> **Using Antigravity (or any AI coding tool):** to really learn, ask it to
> *explain* things and write the core logic yourself: the metrics, the RRF
> formula, chunking, and the runner. If it generates a file for you, you must
> be able to explain every line before you tick the box. When you're done,
> ask me (Claude) to review. Optional review checkpoints are marked 🔍.

---

## Progress summary

| Stage | Steps | Done |
|---|---|---|
| 1. Foundations | 1–12 | 0 / 12 |
| 2. Project setup | 13–19 | 0 / 7 |
| 3. Corpus | 20–29 | 0 / 10 |
| 4. Retrieval | 30–48 | 0 / 19 |
| 5. Evaluation | 49–58 | 0 / 10 |
| 6. Queries and labels | 59–70 | 0 / 12 |
| 7. Experiments | 71–85 | 0 / 15 |
| 8. API and dashboard | 86–97 | 0 / 12 |
| 9. README, paper and resume | 98–112 | 0 / 15 |
| **Total** | **112** | **0 / 112** |

---

## Stage 1: Foundations (learn before touching the project)

- [ ] **1.** 📘 F1: Python essentials (functions, dataclasses, files, JSON, exceptions)
- [ ] **2.** 📘 F2: Terminal, venv, pip, git, VS Code/Antigravity
- [ ] **3.** 📘 F3: pytest basics
- [ ] **4.** 📘 F4: NumPy and Pandas basics, plus a simple Matplotlib chart
- [ ] **5.** 📘 F5: What AI, ML, deep learning and NLP are (training vs inference)
- [ ] **6.** 📘 F11: LLMs and RAG, the big picture (draw the pipeline)
- [ ] **7.** 📘 F15 (intro): How research works (hypothesis vs observation, reproducibility)
- [ ] **8.** 🔬 Read the abstract and intro of Lewis et al. 2020 (RAG)
- [ ] **9.** 📝 Create `docs/lab_notebook.md` and write today's date plus "What is RAG?" in your own words
- [ ] **10.** 📝 Read [../promt.md](../promt.md) and [../ARCHITECTURE.md](../ARCHITECTURE.md), and list every word you don't understand in the notebook
- [ ] **11.** 📘 Get every word on that list explained (ask me)
- [ ] **12.** ✅ Explain out loud: "What is QueryShift studying, and why does it matter for RAG?"

## Stage 2: Project setup (Phase 0)

- [ ] **13.** 🛠️ `git init`, `.gitignore`, and a Python 3.11 venv
- [ ] **14.** 🛠️ Create the package skeleton (folders and `__init__.py` files from ARCHITECTURE §3)
- [ ] **15.** 🛠️ Start `requirements.txt` (add packages as you need them, then pin the versions)
- [ ] **16.** 🛠️ `queryshift/config.py`: `ExperimentConfig` and `set_seed()`
- [ ] **17.** 🛠️ `queryshift/errors.py`: typed exceptions
- [ ] **18.** 🛠️ `pytest.ini` and a first test for `set_seed`; tests pass, then `git commit`
- [ ] **19.** ✅ Answer the Phase 0 self-check questions in the lab notebook

## Stage 3: Corpus and chunking (Phase 1)

- [ ] **20.** 📘 Chunking concepts: chunk size, overlap, deduplication, and hashing
- [ ] **21.** 🔬 Explore `pydoc_data.topics` in the REPL and read about 5 topics
- [ ] **22.** 🔬 Decide your include/exclude rule for topics, and record it with a reason in the notebook
- [ ] **23.** 🛠️ `corpus/store.py`: the `Chunk` dataclass, plus load and validate
- [ ] **24.** 🛠️ `corpus/chunking.py`: heading detection and paragraph packing
- [ ] **25.** 🛠️ `corpus/rst_clean.py`: cleaning for the distractor documents (ast.rst, dis.rst)
- [ ] **26.** 🛠️ `corpus/build.py` and `scripts/build_corpus.py`: write the JSONL files and `manifest.json`
- [ ] **27.** 🔬 Tune `max_words` until there are 150–250 chunks, then **freeze** it and record the value
- [ ] **28.** 🛠️ Corpus tests (no duplicates, size limits, stable hash, count range); tests pass, then commit
- [ ] **29.** 📝 Write the paper's Methodology §3.1 (corpus construction) draft, plus the Phase 1 self-check answers 🔍

## Stage 4: Retrieval (Phases 2–5)

**BM25**
- [ ] **30.** 📘 F6: Information retrieval basics, TF-IDF and BM25 (compute one score by hand)
- [ ] **31.** 🔬 Read Robertson & Zaragoza 2009 (the BM25 sections)
- [ ] **32.** 🛠️ `retrieval/base.py`: the `Retriever` protocol and `RetrievalResult`
- [ ] **33.** 🛠️ `indexing/bm25_index.py` (with a stop-word switch) and `retrieval/bm25.py`
- [ ] **34.** 🛠️ BM25 tests (exact match first, sorted, deterministic ties, error if no index); tests pass, then commit

**Dense**
- [ ] **35.** 📘 F7: Vectors, dot product, cosine similarity, normalisation
- [ ] **36.** 📘 F8: Embeddings and Sentence Transformers (the playground exercise)
- [ ] **37.** 📘 F9: Transformers intuition; tokens, max length, bi-encoder vs cross-encoder
- [ ] **38.** 📘 F10: Vector search and FAISS (exact vs approximate)
- [ ] **39.** 🔬 Read Sentence-BERT, DPR and FAISS (abstract and method), plus the model cards for MiniLM and BGE
- [ ] **40.** 🔬 Check whether the chunks fit inside the model's token limit, and record the result
- [ ] **41.** 🛠️ `indexing/dense_index.py` (encode, normalise, FAISS, cache) and `retrieval/dense.py`
- [ ] **42.** 🛠️ Dense tests (unit norm, cache, paraphrase in top 5, FAISS = NumPy); tests pass, then commit

**Hybrid and rerank**
- [ ] **43.** 📘 F12: Hybrid search, RRF (fuse two rankings by hand), and reranking
- [ ] **44.** 🔬 Read Cormack 2009 (RRF) and Nogueira & Cho 2019 (reranking)
- [ ] **45.** 🛠️ `retrieval/hybrid.py` (RRF) with a hand-computed test
- [ ] **46.** 🛠️ `retrieval/rerank.py` (works over any first-stage retriever) with tests
- [ ] **47.** 🛠️ `retrieval/factory.py`; all tests pass, then commit
- [ ] **48.** 📝 Write Methodology §3.4 (strategies) draft, plus the Phase 2–5 self-check answers 🔍

## Stage 5: Evaluation (Phases 6–7)

- [ ] **49.** 📘 F13: Precision, Recall, MRR, nDCG (compute all 4 by hand on one example)
- [ ] **50.** 🔬 Read Järvelin & Kekäläinen 2002 (nDCG)
- [ ] **51.** 🛠️ `evaluation/metrics.py` (pure functions, edge cases)
- [ ] **52.** 🛠️ Metric tests: ≥3 hand-worked examples per metric; tests pass, then commit
- [ ] **53.** 📘 F14: Statistics (CI, bootstrap, permutation test, p-values, multiple comparisons)
- [ ] **54.** 🔬 Read Smucker et al. 2007 (significance tests in IR)
- [ ] **55.** 🛠️ `evaluation/stats.py` (bootstrap CI and paired randomization test, seeded)
- [ ] **56.** 🛠️ Stats tests (identical inputs, a clearly separated case, determinism); tests pass, then commit
- [ ] **57.** 📝 Write Methodology §3.5 (metrics and statistics) draft
- [ ] **58.** ✅ Phase 6–7 self-check answers 🔍 (*recommended review: metrics correctness is critical*)

## Stage 6: Queries and ground truth (Phase 8), the core research contribution

- [ ] **59.** 📘 F15: Test collections, the Cranfield paradigm, pooling, labelling bias
- [ ] **60.** 🔬 Read BEIR (Thakur 2021) and Penha et al. 2022 (query variations)
- [ ] **61.** 🔬 Write the relevance definition and labelling protocol in the notebook, *before* labelling
- [ ] **62.** 🔬 Pick 20 information needs, spread across topics (by reading the chunks)
- [ ] **63.** 🔬 Write 20 **exact** queries
- [ ] **64.** 🔬 Write 20 **paraphrased** queries (paired with the exact ones)
- [ ] **65.** 🔬 Write 20 **terminology-mismatch** queries
- [ ] **66.** 🔬 Write 20 **distractor-context** queries
- [ ] **67.** 🔬 Write 16 **multi-concept** queries (≥2 chunks from ≥2 topics)
- [ ] **68.** 🛠️ `scripts/pool_candidates.py` plus a query/label validator test
- [ ] **69.** 🔬 Pooled judging: read every candidate and log each judgment with a reason in `judgments.jsonl`
- [ ] **70.** 🔬 **Freeze the labels** (record the sha256), then commit. *Never edit them silently afterwards.* 🔍

## Stage 7: Experiments (Phase 9)

- [ ] **71.** 📘 Latency measurement (warm-up, perf_counter, median and p95) and run metadata
- [ ] **72.** 🛠️ `evaluation/runner.py`: per-query rows, latency, CSV output
- [ ] **73.** 🛠️ `experiments/run.py` CLI (`main` / `distractor` / `ablation` / `all`)
- [ ] **74.** 🛠️ Smoke test (tiny corpus, 3 queries) and a determinism test; tests pass, then commit
- [ ] **75.** 📝 Write your **hypotheses** in the notebook *before* running (what you expect, and why)
- [ ] **76.** 🔬 Run **Experiment 1: main** (4 strategies × 5 categories)
- [ ] **77.** 🔬 Run **Experiment 2: distractor documents** (clean vs +distractors)
- [ ] **78.** 🔬 Hand-audit every distractor chunk that reached a top 5, and log the results
- [ ] **79.** 🔬 Ablation: RRF k ∈ {10, 60, 100}
- [ ] **80.** 🔬 Ablation: rerank depth ∈ {10, 20, 50}
- [ ] **81.** 🔬 Ablation: rerank over dense vs hybrid candidates
- [ ] **82.** 🔬 Ablation: BM25 stop words on/off
- [ ] **83.** 🔬 Ablation: MiniLM vs BGE encoder
- [ ] **84.** 🛠️ Generate the charts (PNG) and the summary tables from the CSVs
- [ ] **85.** 📝 Write the **Observed** list and, separately, the **Hypothesised explanation** list; then a 5–10 case error analysis 🔍

## Stage 8: API and dashboard (Phases 10–11)

- [ ] **86.** 📘 F16: The web, HTTP, JSON and REST (try `curl`)
- [ ] **87.** 📘 F17: FastAPI (the mini `/reverse` exercise)
- [ ] **88.** 🛠️ `api/app.py`: `/health`, `/search`, `/compare`, `/metrics`
- [ ] **89.** 🛠️ API tests with `TestClient` (valid and invalid input); tests pass, then commit
- [ ] **90.** ✅ Open `/docs` in the browser and call every endpoint by hand
- [ ] **91.** 📘 F18: Streamlit (the mini word-count exercise)
- [ ] **92.** 🛠️ Dashboard: query input and strategy selection
- [ ] **93.** 🛠️ Dashboard: retrieved chunks and source references
- [ ] **94.** 🛠️ Dashboard: side-by-side ranking comparison (highlighting relevant chunks)
- [ ] **95.** 🛠️ Dashboard: metric tables and performance charts from `results/`
- [ ] **96.** ✅ Run the full app end to end on a fresh clone (reproducibility check)
- [ ] **97.** 🛠️ Commit, and take screenshots for the README and paper

## Stage 9: README, paper and resume (Phase 12)

- [ ] **98.** 📝 README: purpose, setup, the reproduce commands, and the project structure
- [ ] **99.** 📝 README: results tables (copied from `results/`), hypotheses vs observations, limitations, licence
- [ ] **100.** 🔬 Finish the reading list, and build `docs/references.bib` (verify every citation)
- [ ] **101.** 📝 Paper §2: Related work
- [ ] **102.** 📝 Paper §3: Methodology (merge the drafts from steps 29, 48 and 57, plus the query design)
- [ ] **103.** 📝 Paper §4: Experimental setup (models, hardware, seeds)
- [ ] **104.** 📝 Paper §5: Results (all tables and figures from the files in `results/`)
- [ ] **105.** 📝 Paper §6: Discussion (hypotheses clearly labelled) and the error analysis
- [ ] **106.** 📝 Paper §7: Limitations and threats to validity
- [ ] **107.** 📝 Paper §1: Introduction, §8: Conclusion, and the Abstract (written last)
- [ ] **108.** 🔬 Optional: a friend labels about 20 queries, and you report Cohen's κ
- [ ] **109.** ✅ Final check: every number in the paper matches a file in `results/`
- [ ] **110.** 🔍 **Ask Claude for a full review** of the code, tests, results and paper
- [ ] **111.** 📝 Fix the review findings, then publish the code (GitHub) and the paper (arXiv or PDF)
- [ ] **112.** 📝 Resume bullets with your real numbers, plus interview-prep answers (Roadmap, final section)

---

## Change log (record important decisions and changes here)

| Date | Step | Decision / change | Reason |
|---|---|---|---|
| 2026-11-28 | — | Earlier pre-built code moved to `../../QueryShift_prebuilt_backup` | Starting from scratch for learning |
