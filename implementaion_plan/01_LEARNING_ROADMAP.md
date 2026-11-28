# QueryShift — Learning Roadmap (start here, assumes zero background)

This is **project-based learning**. You don't need to master everything before
you start. Each topic has:

- **Why**: where it shows up in QueryShift
- **Learn**: the concepts, from the ground up
- **Do**: a tiny exercise (throwaway code in a `playground/` folder, *not* the real project)
- **Ready when**: you can do or explain this

Ask me "teach me topic F3" (for example) and I'll explain it step by step with
examples, check your understanding, and give you exercises. Go at your own
pace, and ask "why?" as often as you want.

Blocks **F1–F4 come before Phase 0**. The other topics are learned *just in
time*, right before the phase that needs them (shown in brackets).

---

## Block A: Programming foundations

### F1. Python essentials [needed for everything]
- **Learn:** variables, types, lists and dicts, loops, functions, reading and
  writing files, `import`, classes, `dataclasses`, type hints, exceptions
  (`try`/`except`/`raise`), list comprehensions, `pathlib`, and the `json`
  module.
- **Do:** write a script that reads a text file, splits it into paragraphs,
  counts the words in each, and saves the result as JSON.
- **Ready when:** you can write a 50-line script with functions and a
  dataclass without copying code.

### F2. Your tools: terminal, venv, pip, git, VS Code [Phase 0]
- **Learn:** basic terminal commands (`cd`, `ls`, `mkdir`); what a virtual
  environment is and why projects need one; `pip install` and
  `requirements.txt`; git (`init`, `add`, `commit`, `log`, `diff`) and what a
  commit means; running and debugging Python in VS Code.
- **Do:** create a venv, install `numpy`, make 3 commits, and view them with
  `git log`.
- **Ready when:** you can set up a fresh project from scratch without help.

### F3. Testing with pytest [every phase]
- **Learn:** what a unit test is, why tests matter in research ("are my
  metrics actually correct?"), `assert`, test files and functions, fixtures,
  `pytest.approx` for decimals, and `pytest.raises`.
- **Do:** write `add(a, b)` and 3 tests for it, including one that must fail.
- **Ready when:** you can write a test *before* writing the function.

### F4. NumPy and Pandas basics [Phases 3, 6, 9]
- **Learn:** arrays, shapes, the dot product, vectorised operations, and
  random seeds; then DataFrames, filtering, `groupby`, and saving to CSV.
- **Do:** make a DataFrame of 10 fake student scores, group by class, compute
  the means, and save a CSV and a Matplotlib bar chart.
- **Ready when:** you can explain what `df.groupby("category")["ndcg"].mean()`
  does.

---

## Block B: AI foundations, from zero to RAG

### F5. What AI, ML, deep learning and NLP are [before Phase 2]
- **Learn:** AI is the broad goal. ML means learning patterns from data
  instead of hand-writing rules. Deep learning is ML using neural networks.
  NLP means applying all of this to text. Also: what "a model", "training",
  "inference", "parameters" and "pretrained model" mean. **In this project you
  never train a model**; you only *use* pretrained ones (inference).
- **Ready when:** you can explain to a friend the difference between training a model and using one.

### F6. How computers search text: information retrieval [Phase 2]
- **Learn:** documents, queries, and ranking. Keyword search: tokenization,
  stop words, term frequency, and "rare words matter more" (IDF). Then BM25,
  the best-known keyword ranking formula (covered in detail in Phase 2).
- **Do:** by hand, rank 3 short sentences for the query "python list sort"
  by counting word overlaps.
- **Ready when:** you can explain why "car" and "automobile" don't match in keyword search.

### F7. Vectors and similarity: the math you actually need [Phase 3]
- **Learn:** a vector is a list of numbers, i.e. a point in space. Then
  vector length (norm), the dot product, cosine similarity (the angle between
  two vectors), and normalisation. No calculus is needed.
- **Do:** in NumPy, compute the cosine similarity of `[1,0]` with `[1,1]` and
  with `[0,1]`. Then normalise the vectors and check that
  dot product = cosine.
- **Ready when:** you can explain why "close vectors" means "similar meaning" once text is turned into vectors.

### F8. Embeddings [Phase 3]
- **Learn:** an embedding model turns text into a vector so that texts with
  similar meanings get nearby vectors. Also: how models learn this (an
  intuition for contrastive training), what "384-dimensional" means, and what
  Sentence Transformers is.
- **Do:** embed 5 sentences with `all-MiniLM-L6-v2` and print the similarity
  matrix. Check that "How do I sort a list?" sits close to "Ordering
  elements of an array".
- **Ready when:** you can explain why dense search finds paraphrases that BM25 misses.

### F9. Neural networks and transformers, intuition only [Phases 3, 5]
- **Learn:** neurons and layers at a high level; tokens and tokenizers; the
  *attention* idea (each word looks at the other words to understand context);
  what BERT is; the maximum token length (text past it is cut off).
  Bi-encoders (encode the query and the document separately: fast) versus
  cross-encoders (read them together: accurate but slow).
- **Ready when:** you can draw a diagram of a bi-encoder and a cross-encoder and say which is used for reranking, and why.

### F10. Vector databases and FAISS [Phase 3]
- **Learn:** storing many vectors and finding the nearest ones quickly. Exact
  search (brute force) versus approximate search (HNSW, IVF). FAISS is
  Meta's library for this.
- **Do:** put 1,000 random vectors into `faiss.IndexFlatIP` and search for
  the 5 nearest.
- **Ready when:** you can explain why exact search is fine for about 300 chunks but not for 100 million.

### F11. LLMs and RAG [before Phase 0, for the big picture]
- **Learn:** what a large language model is (it predicts the next token), why
  LLMs hallucinate, and what a context window is. **RAG** retrieves relevant
  text, puts it in the prompt, and lets the LLM answer from it. Also: why
  retrieval quality decides answer quality, and where chunking, embeddings,
  the vector database, hybrid search and reranking fit in a RAG pipeline.
- **Ready when:** you can draw the RAG pipeline end to end and point to the part QueryShift studies (the retrieval stage only).

### F12. Hybrid search and reranking [Phases 4, 5]
- **Learn:** why you'd combine keyword and vector search, why their scores
  can't simply be added, rank fusion (RRF), and two-stage "retrieve then
  rerank" pipelines.
- **Ready when:** you can fuse two small rankings with RRF on paper.

---

## Block C: Research and evaluation

### F13. How retrieval is evaluated [Phase 6]
- **Learn:** relevance labels (ground truth); what Precision, Recall, MRR and
  nDCG each reward; and why you average over many queries.
- **Do:** for one ranked list of 5 results, compute all 4 metrics by hand.
- **Ready when:** you can say which metric cares about *position* and which doesn't.

### F14. Just enough statistics [Phase 7]
- **Learn:** mean versus median, variance, and percentiles (p95 latency);
  what a confidence interval says; the bootstrap (resampling); hypothesis
  tests and p-values in plain words; and why 20 queries make results noisy.
- **Ready when:** you can explain "System A beat B by 0.05 nDCG, p = 0.30" (it's probably not a real difference).

### F15. How research works [Phases 8, 12]
- **Learn:** research questions, hypotheses versus observations, controlled
  experiments (change one thing at a time, which is what ablations do),
  reproducibility, test collections and labelling, bias and limitations, and
  how to read a paper (abstract, figures, method, then the rest).
- **Do:** read the BEIR paper abstract and summarise it in 3 sentences.
- **Ready when:** you can explain why labels must be frozen before you look at results.

---

## Block D: Building apps

### F16. The web and APIs [Phase 10]
- **Learn:** client and server; HTTP methods (GET, POST); URLs; JSON
  request and response bodies; status codes (200, 400, 404, 422, 500); what
  a REST API is; and `curl`.
- **Do:** call a public API with `curl` and read the JSON it returns.

### F17. FastAPI [Phase 10]
- **Learn:** creating an app and routes, Pydantic models for request
  validation, loading models once at startup, the automatic `/docs` page,
  running with `uvicorn`, and testing with `TestClient`.
- **Do:** build a mini API with `POST /reverse` that returns a reversed
  string, and add a test for it.

### F18. Streamlit [Phase 11]
- **Learn:** Streamlit reruns the whole script on every interaction; widgets
  (text input, selectbox); `st.dataframe`; charts; and caching
  (`st.cache_resource`).
- **Do:** build a page with a text box and a dropdown that shows the word count of the input.

---

## Suggested order and pacing

| Week | Learn | Then build |
|---|---|---|
| 1–2 | F1, F2, F3, F4, F11 (big picture), F5 | Phase 0 |
| 3 | F6, F15 (intro) | Phases 1–2 |
| 4 | F7, F8, F9, F10 | Phase 3 |
| 5 | F12, F13 | Phases 4–6 |
| 6 | F14 | Phases 7–8 |
| 7–8 | — | Phases 8–9 |
| 9 | F16, F17, F18 | Phases 10–11 |
| 10 | — | Phase 12 (README and paper) |

That's about 10 weeks for a true beginner. It's fine to go slower.
Understanding matters more than speed, because you'll have to explain all of
this in interviews.

## Interview prep (practise answering these out loud by the end)
1. What is RAG, and why does retrieval quality matter?
2. BM25 versus dense retrieval: how each works, and when each fails.
3. What is RRF, and why not just add the scores?
4. Bi-encoder versus cross-encoder?
5. What do nDCG@10 and MRR measure?
6. How did you make the ground truth trustworthy?
7. What was your most surprising result, and what are its limitations?
8. How would you scale this to 10 million documents?
