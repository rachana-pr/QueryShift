# QueryShift: Evaluating the Robustness of Retrieval Strategies in Retrieval-Augmented Generation Systems Under Query Distribution Shift

*Draft. All numbers come from `results/` (see `results/tables.md`). Before
submitting: (1) have the labels human-verified (§3.3, §7); (2) verify every
reference in §9 against the original paper.*

---

## Abstract

Retrieval-augmented generation (RAG) systems depend on their retriever. If
the passage that answers a question is never retrieved, the generator cannot
use it. Retrievers are usually evaluated on queries whose wording is close to
the documents. Real users paraphrase, borrow vocabulary from other contexts,
and wrap their question in irrelevant detail. We present QueryShift, a small,
reproducible benchmark built on the Python 3.11 Language Reference (212
chunks, plus 59 hard-negative distractor chunks). It has 96 queries in five
categories. Four of them are rewordings of the same 20 information needs, so
differences between categories come from the wording alone. We compare BM25,
a dense bi-encoder, Reciprocal Rank Fusion (RRF) of the two, and RRF followed
by cross-encoder reranking.

Every strategy loses 0.32–0.59 nDCG@10 when moving from document wording to
shifted wording (all p < 0.002). Hybrid RRF is the most accurate strategy
overall (nDCG@10 0.704, against 0.587 for BM25 and 0.642 for dense). An
off-the-shelf MS MARCO cross-encoder *lowers* nDCG@10 to 0.622 at roughly 80×
the latency, and is hurt most by distractor-context queries. Adding
hard-negative distractor documents lowers every strategy by 0.014–0.026
nDCG@10. We release the code, the data, the labelling log and all per-query
results.

## 1. Introduction

RAG pipelines first retrieve a few passages and then condition a language
model on them (Lewis et al., 2020). The quality of retrieval therefore caps
the quality of the answers. Practitioners choose between keyword retrieval
(BM25), dense embedding retrieval, hybrid fusion and reranking, often using
benchmark numbers measured on queries that resemble the indexed text.

Deployed systems face a different distribution of queries. Users describe
symptoms instead of naming concepts ("why does my default list keep
growing?"). They use vocabulary from other languages ("destructor",
"try-with-resources"). They embed the real question in unrelated context.
Some questions need information from several places. The index itself may
also contain passages that share vocabulary with the query but do not answer
it.

We ask:

* **RQ1:** How much does each retrieval strategy degrade when the same
  information need is expressed in paraphrased, terminology-shifted or
  distractor-context wording?
* **RQ2:** Do hybrid fusion and cross-encoder reranking reduce this
  degradation?
* **RQ3:** How sensitive is each strategy to hard-negative distractor
  documents added to the index?
* **RQ4:** Which design choices (RRF constant, rerank depth and candidate
  source, stop words, encoder, input length) matter?

**Contributions:**
1. A paired query design that isolates the effect of wording, since four
   variants share each relevance label set.
2. A fully logged labelling protocol (pooled judgments with reasons) and a
   manual audit of the distractor documents.
3. A controlled comparison of four strategies, with bootstrap CIs, paired
   randomization tests and ablations.
4. Open, deterministic code (fixed seeds, hashed inputs) with an API and a
   dashboard.

## 2. Related work

*(Expand from the reading list in `implementaion_plan/03_RESEARCH_PAPER_PLAN.md`.)*

**Lexical and dense retrieval.** BM25 (Robertson & Zaragoza, 2009) remains
a strong baseline. Dense bi-encoders (Reimers & Gurevych, 2019; Karpukhin et
al., 2020) match on meaning rather than exact terms. BEIR (Thakur et al.,
2021) showed that dense models trained on one dataset often fail to beat BM25
in new domains.

**Fusion and reranking.** RRF (Cormack et al., 2009) combines rankings
without calibrating their scores. Cross-encoder rerankers (Nogueira & Cho,
2019) jointly encode the query and the passage, and are usually the most
accurate stage in a retrieval pipeline.

**Robustness.** Penha et al. (2022) generated query variations and found
large drops in effectiveness. Zhuang & Zuccon (2021) studied typos in
BERT-based retrieval. For RAG specifically, Cuconasu et al. (2024) studied
how irrelevant retrieved passages affect generation.

QueryShift differs from these in its small, fully inspectable scale, its
paired design over hand-written variants, and its pairing of
distractor-context *queries* with distractor *documents*.

## 3. Methodology

### 3.1 Corpus
We use the Language Reference topics bundled with CPython 3.11
(`pydoc_data.topics`). Library Reference topics are excluded. Aggregate
topics are processed last, and any paragraph already emitted elsewhere is
dropped, so every passage occurs in exactly one chunk. Chunks start at
section headings and pack paragraphs greedily up to 230 words (minimum 80),
with no overlap. This yields 212 chunks.

ASCII-table border lines are removed because they carry no content but used
up to 2,000 subword tokens. The median chunk is about 325 subword tokens, so
the dense encoder is run with a 512-token limit. With that limit, 22 of the
271 chunks (main plus distractor) are still truncated.

**Distractor documents:** the `ast` and `dis` module documentation (59
chunks). They share surface vocabulary with the language semantics (With,
Try, Lambda, RAISE) but describe syntax-tree nodes and bytecode.

### 3.2 Queries
We wrote 20 information needs while reading their source chunks, covering
scoping, exceptions, loops, functions, the data model, operators, pattern
matching, generators, context managers and literals. Each need has four
variants:

* **exact:** wording copied from the document.
* **paraphrased:** the same need in different words.
* **terminology:** vocabulary from other languages or colloquial usage
  (e.g. "destructor", "AggregateException", "method_missing").
* **distractor:** the paraphrased need preceded by irrelevant but
  topic-adjacent context (e.g. hashlib checksums before a question about
  `__hash__`).

There are also 16 **multi-concept** queries, each requiring chunks from at
least two different topics. In total there are 96 queries.

### 3.3 Relevance judgments
Relevance is binary. A chunk is relevant if it contains text that directly
answers the query; for multi-concept queries, it must answer at least one
required part.

We pooled the union of the top 5 of all four strategies over every variant of
a need (576 candidate pairs). Every candidate was judged and logged with a
reason and a basis:

| basis | count |
|---|---|
| seed (the source chunk of the need) | 54 |
| read | 149 |
| screened (the chunk never mentions the concept) | 427 |
| assessor-added (relevant, but not pooled) | 4 |

Queries have 1–6 relevant chunks. The labels were frozen, and their SHA-256
hash recorded, before any metric was computed. **The judgments in this draft
were produced by an AI assistant following this protocol, and must be
reviewed by a human before publication.**

### 3.4 Retrieval strategies
* **BM25:** Okapi BM25 (k1 = 1.5, b = 0.75). The tokenizer is lowercased,
  splits on alphanumeric characters and underscores, also emits the bare form
  of dunder names, and removes a fixed English stop-word list.
* **Dense:** `all-MiniLM-L6-v2`, with L2-normalised embeddings and exact
  inner-product search (FAISS `IndexFlatIP`).
* **Hybrid:** RRF with k = 60 over the top 50 of BM25 and of dense.
* **Hybrid + rerank:** the top 20 hybrid candidates are rescored by
  `cross-encoder/ms-marco-MiniLM-L6-v2`.

### 3.5 Metrics and statistics
We report Recall@5, Precision@5, MRR@10 and nDCG@10 (binary gain, ideal DCG
capped at k), macro-averaged over queries. Each metric implementation is
checked against hand-computed cases. We give 95% percentile bootstrap CIs
(2,000 resamples). We compare strategies with two-sided paired sign-flip
randomization tests (10,000 samples), Holm-corrected within each category.
Robustness is the per-need paired difference between each shifted variant
and the exact variant. Latency is wall-clock time per `search()` call after
warm-up, reported as median and p95.

## 4. Experimental setup
Everything runs on the CPU of an Apple M1 laptop (8 cores, 8 GB RAM), with
Python 3.11.9, torch 2.15.0 (4 threads), sentence-transformers 6.3.0,
faiss-cpu 1.16.0 and rank-bm25 0.2.2. The seed is 42. Each run records its
configuration, package versions and input hashes in `metadata.json`. A
single command runs every experiment:
`python -m queryshift.experiments.run all`.

## 5. Results

### 5.1 Main comparison (RQ1, RQ2)

**Table 1.** nDCG@10 [95% CI] per category.

| strategy | exact | paraphrased | terminology | distractor | multi_concept | all |
|---|---|---|---|---|---|---|
| BM25 | 0.938 [0.90, 0.97] | 0.474 [0.33, 0.63] | 0.350 [0.21, 0.50] | 0.401 [0.28, 0.54] | 0.816 [0.72, 0.90] | 0.587 [0.51, 0.65] |
| Dense | 0.874 [0.82, 0.93] | 0.503 [0.38, 0.63] | 0.551 [0.42, 0.69] | 0.532 [0.40, 0.66] | 0.778 [0.66, 0.88] | 0.642 [0.58, 0.70] |
| Hybrid | 0.955 [0.93, 0.98] | 0.557 [0.41, 0.71] | 0.587 [0.46, 0.71] | 0.578 [0.44, 0.71] | 0.875 [0.80, 0.94] | 0.704 [0.64, 0.76] |
| Hybrid+rerank | 0.883 [0.83, 0.93] | 0.541 [0.38, 0.71] | 0.537 [0.39, 0.69] | 0.364 [0.24, 0.51] | 0.825 [0.72, 0.91] | 0.622 [0.55, 0.69] |

**Table 2.** Change in nDCG@10 from exact wording, paired over 20 needs. All
p < 0.002.

| strategy | paraphrased | terminology | distractor |
|---|---|---|---|
| BM25 | −0.463 | −0.588 | −0.536 |
| Dense | −0.371 | −0.323 | −0.342 |
| Hybrid | −0.399 | −0.368 | −0.378 |
| Hybrid+rerank | −0.342 | −0.346 | −0.519 |

Overall, hybrid beats BM25 (Δ = 0.117, p_holm = 0.0006), dense (Δ = 0.061,
p_holm = 0.033) and hybrid+rerank (Δ = 0.082, p_holm = 0.003). Within single
categories, the significant differences after correction are: hybrid > dense
on exact queries, hybrid > BM25 on paraphrased, terminology and distractor
queries, and none on multi-concept queries.

Median latency per query is 0.5 ms (BM25), 8.3 ms (dense), 8.1 ms (hybrid)
and 673 ms (hybrid+rerank). The hybrid figure below the dense one is within
measurement noise.

### 5.2 Distractor documents (RQ3)
Adding the 59 distractor chunks lowers overall nDCG@10 by 0.026 (BM25), 0.014
(dense), 0.020 (hybrid) and 0.021 (hybrid+rerank), all with p_holm ≤ 0.035.
The largest category-level drop is hybrid+rerank on distractor-context
queries (0.364 → 0.303).

Distractors appear in the top 5 for 37, 17, 25 and 40 of the 96 queries
respectively. In the manual audit of all 108 (need, distractor) pairs that
reached a top 5, 102 do not answer the need and 6 partially do (e.g. the
`ast.For` documentation explains that `orelse` runs when the loop is not
broken). Counting those 6 as relevant does not restore the clean-index
scores.

### 5.3 Ablations (RQ4)

**Table 3.** nDCG@10 over all queries. Bold marks the default. The p-values
are paired against the default and *not* corrected for multiple comparisons.

| factor | settings | strategy | nDCG@10 | p vs default |
|---|---|---|---|---|
| RRF k | 10 / **60** / 100 | hybrid | 0.717 / **0.704** / 0.704 | 0.029 / – / 0.94 |
| rerank depth | 10 / **20** / 50 | hybrid+rerank | 0.662 / **0.622** / 0.601 | <0.001 / – / 0.049 |
| rerank candidates | **hybrid** / dense | hybrid+rerank | **0.622** / 0.656 | – / 0.002 |
| BM25 stop words | **removed** / kept | BM25 | **0.587** / 0.579 | – / 0.61 |
| encoder | **MiniLM** / BGE-small | dense | **0.642** / 0.664 | – / 0.43 |
| encoder | **MiniLM** / BGE-small | hybrid | **0.704** / 0.683 | – / 0.12 |
| max length | 256 / **512** | dense | 0.673 / **0.642** | 0.043 / – |

The defaults were fixed before any results were seen and were not re-tuned.

## 6. Discussion
*(Every explanation in this section is a hypothesis, not a tested finding.)*

**Wording matters more than the method.** For each strategy, the gap between
exact and shifted wording (≈0.3–0.6) is larger than the gap between the best
and worst strategy on shifted queries (≈0.1–0.2). Evaluations that use
document-aligned queries therefore overstate real-world quality for every
method.

**Lexical vs dense.** BM25 is the most brittle under terminology shift,
consistent with its reliance on exact terms. Dense retrieval degrades the
least on terminology queries. Fusion keeps most of BM25's strength on exact
and multi-concept queries while gaining dense retrieval's robustness, which
makes it the best default.

**Why reranking hurt.** The cross-encoder was trained on MS MARCO web search
queries, which are short and natural. Our queries and passages are long
technical text, and distractor-context queries are long and deliberately
misleading. We suspect the reranker scores passages that match the
irrelevant context, and that the shared 512-token limit truncates passages
when the query is long. The ablations are consistent with this: the less the
reranker reorders (depth 10), the better the result. Testing a
domain-adapted or larger reranker is future work.

**Input length.** The 256-token dense setting outperformed 512, even though
it truncates most chunks. One possible reason is that MiniLM was trained on
short inputs, and mean pooling over long code-heavy chunks dilutes the key
sentence, which usually appears early in a chunk.

**Error analysis (to complete):** go through 5–10 queries from
`results/main/per_query.csv` where hybrid+rerank loses to hybrid, e.g.
N10-distractor, N06-distractor and N03-distractor, and describe what was
ranked first and why.

## 7. Limitations and threats to validity
* The labels are AI-generated and not human-verified, with one assessor, no
  inter-annotator agreement, and a top-5 pool that may leave relevant chunks
  unlabelled.
* The sample is small (20 needs, 96 queries), so the CIs are wide.
* The corpus covers a single domain and language.
* A single author wrote the queries while reading the chunks; the exact
  category favours lexical matching by construction.
* The models are off the shelf, the hyper-parameters were explored only
  through the listed ablations, and the ablation p-values are uncorrected.
* Latency was measured on one laptop CPU.
* Only retrieval is evaluated, not the downstream answers.

## 8. Conclusion
Under realistic shifts in query wording, all four retrieval strategies lose a
large share of their effectiveness. Hybrid RRF of BM25 and dense retrieval is
the most accurate and robust choice in this setting, at negligible extra
cost. An off-the-shelf MS MARCO cross-encoder did not help and was about 80×
slower. RAG builders should evaluate retrievers with shifted, paired query
variants and in-domain hard negatives, rather than only with queries that
echo the documents.

## 9. References (verify each before citing)
* Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR.
* Cuconasu, F., et al. (2024). The Power of Noise: Redefining Retrieval for RAG Systems. SIGIR.
* Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. ACM TOIS.
* Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. IEEE Trans. Big Data.
* Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
* Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
* Nogueira, R., & Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085.
* Penha, G., Câmara, A., & Hauff, C. (2022). Evaluating the Robustness of Retrieval Pipelines with Query Variation Generators. ECIR.
* Reimers, N., & Gurevych, I. (2019). Sentence-BERT. EMNLP.
* Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. FnTIR.
* Smucker, M. D., Allan, J., & Carterette, B. (2007). A Comparison of Statistical Significance Tests for Information Retrieval Evaluation. CIKM.
* Thakur, N., et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets & Benchmarks.
* Xiao, S., et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding. arXiv:2309.07597.
* Zhuang, S., & Zuccon, G. (2021). Dealing with Typos for BERT-based Passage Retrieval and Ranking. EMNLP.
