# QueryShift — Research Paper Plan

**Working title:** *QueryShift: Evaluating the Robustness of Retrieval
Strategies in Retrieval-Augmented Generation Systems Under Query Distribution
Shift*

**Format:** about 6–8 pages, in a two-column ACL or arXiv style (LaTeX on
Overleaf). The realistic first target is an **arXiv preprint**; later, a
student or workshop venue (e.g. an IR/NLP student workshop).

**Rule:** every number in the paper must come from a file in `results/`. Write
each section as soon as its phase is done; don't leave it all to the end.

---

## Section-by-section plan

| § | Section | What goes in | Written after phase |
|---|---|---|---|
| — | Abstract | Problem, method, 2–3 key observed findings, and their implication (150–200 words) | 12 |
| 1 | Introduction | Why retrieval is RAG's bottleneck, the problem of real users phrasing queries differently, the research questions (RQ1–RQ3), and the contributions list | 9 |
| 2 | Related work | Lexical vs dense retrieval, hybrid fusion, reranking, robustness / query-variation studies, distractors in RAG | ongoing |
| 3 | Methodology | Corpus construction, the query taxonomy, the paired design, the labelling protocol, the strategies, the metrics and the statistical tests | 1–8 |
| 4 | Experimental setup | Models, hyperparameters, hardware, seeds, and the reproducibility details | 9 |
| 5 | Results | Main table, per-category robustness, distractor-document deltas, ablations, latency | 9 |
| 6 | Discussion | Explanations, clearly labelled as *hypotheses*, plus a qualitative error analysis of 5–10 failure cases | 9 |
| 7 | Limitations and threats to validity | See the list below | 9 |
| 8 | Conclusion | Answers to the RQs, and practical advice to RAG builders | 12 |

### Suggested research questions
- **RQ1:** How much does each strategy degrade from exact queries to paraphrased, terminology and distractor queries?
- **RQ2:** Do hybrid fusion and reranking reduce that degradation?
- **RQ3:** How sensitive is each strategy to hard-negative distractor documents in the index?
- **RQ4 (from the ablations):** Which design choices (RRF k, rerank depth, encoder) matter most?

### Planned tables and figures
1. **Table:** corpus and query statistics (chunk counts, words per chunk, queries per category, relevant IDs per query).
2. **Table:** main results, 4 strategies × 5 categories, nDCG@10 with 95% CIs (with full metrics in the appendix).
3. **Figure:** a robustness drop chart showing the Δ nDCG@10 from exact to each shifted category, per strategy.
4. **Table:** clean vs +distractor results, with deltas and the audit counts.
5. **Table:** the ablations.
6. **Figure:** latency against quality (median latency on the x-axis, nDCG@10 on the y-axis).
7. **Table:** paired significance tests, corrected with Holm–Bonferroni.

### Limitations to discuss honestly
- A small query set (about 96 queries), which gives wide CIs.
- A single domain (Python docs) and a single language (English).
- The queries were written by one person, the author, while reading the
  chunks, which biases the exact category toward lexical overlap.
- Single-annotator labels, with no inter-annotator agreement. If possible,
  have a friend label a sample of about 20 queries and report Cohen's κ.
- Pooling only to depth 5 may miss relevant chunks that no system retrieved.
- Off-the-shelf models, with no fine-tuning.
- Latency on a single CPU machine.

---

## Reading list (read the abstract and method of each; verify every citation before you cite it)

| Topic | Paper |
|---|---|
| RAG | Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* |
| BM25 | Robertson & Zaragoza, 2009, *The Probabilistic Relevance Framework: BM25 and Beyond* |
| Bi-encoders | Reimers & Gurevych, 2019, *Sentence-BERT* |
| Dense retrieval | Karpukhin et al., 2020, *Dense Passage Retrieval (DPR)* |
| Benchmarks / robustness | Thakur et al., 2021, *BEIR: A Heterogeneous Benchmark for Zero-shot IR* |
| RRF | Cormack, Clarke & Büttcher, 2009, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* |
| Reranking | Nogueira & Cho, 2019, *Passage Re-ranking with BERT* |
| Query variation | Penha, Câmara & Hauff, 2022, *Evaluating the Robustness of Retrieval Pipelines with Query Variation Generators* |
| Typos / robustness | Zhuang & Zuccon, 2021, *Dealing with Typos for BERT-based Passage Retrieval and Ranking* |
| Distractors in RAG | Cuconasu et al., 2024, *The Power of Noise: Redefining Retrieval for RAG Systems* |
| nDCG | Järvelin & Kekäläinen, 2002, *Cumulated Gain-based Evaluation of IR Techniques* |
| Significance tests | Smucker, Allan & Carterette, 2007, *A Comparison of Statistical Significance Tests for IR Evaluation* |
| FAISS | Johnson, Douze & Jégou, 2019, *Billion-scale similarity search with GPUs* |
| BGE | Xiao et al., 2023, *C-Pack: Packaged Resources To Advance General Chinese Embedding* |

Keep a `docs/references.bib` file and add each paper as you read it. For each
paper, write one paragraph in the lab notebook covering what it found and how
it relates to QueryShift. Section 2 of the paper is built from those
paragraphs.
