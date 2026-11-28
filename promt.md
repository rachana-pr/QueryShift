# Project: QueryShift

Act as a senior AI research engineer helping me build a reproducible research project.

## Research Title
QueryShift: Evaluating the Robustness of Retrieval Strategies in Retrieval-Augmented Generation Systems Under Query Distribution Shift.

## Objective
Build a research-oriented RAG retrieval benchmarking system to compare:

1. BM25 keyword retrieval
2. Dense vector retrieval
3. Hybrid retrieval using Reciprocal Rank Fusion
4. Hybrid retrieval with cross-encoder reranking

## Research Question
How do different retrieval strategies perform when queries are paraphrased, contain terminology mismatch, require multiple concepts, or encounter irrelevant distractor documents?

## Technology
- Python
- FastAPI
- Streamlit
- Sentence Transformers
- FAISS
- BM25
- Cross-Encoder
- Pandas
- NumPy
- Matplotlib

## Dataset
Use a small public technical document corpus.
Create 150–250 chunks and 60–100 test queries.
Every test query must have manually verified ground-truth relevant chunk IDs.

Do not fabricate ground-truth labels or experimental results.

## Experiments
Create five query categories:
- Exact queries
- Paraphrased queries
- Terminology mismatch
- Multi-concept queries
- Distractor queries

Evaluate:
- Recall@5
- Precision@5
- MRR@10
- nDCG@10
- Retrieval latency

Include an experiment comparing performance before and after adding distractor documents.

## Engineering requirements
- Modular Python architecture.
- Separate indexing, retrieval and evaluation modules.
- Reproducible experiments.
- Fixed random seeds where applicable.
- Unit tests.
- CSV/JSON experiment outputs.
- Clear error handling.
- Requirements file.
- Complete README.

## User interface
Create a Streamlit dashboard showing:
- Query input
- Retrieval strategy selection
- Retrieved chunks and source references
- Ranking comparison
- Evaluation metrics
- Performance charts

## Research quality
- Never invent results.
- Clearly explain assumptions.
- Separate observed results from hypotheses.
- Document limitations.
- Include ablation experiments.
- Ensure metrics are mathematically correct.

## Workflow
First create the architecture and development plan.
Then implement in small modules.
Run tests after every major implementation.
Do not generate the entire project in one unverified step.

The final result must be a reproducible research prototype, not just a chatbot.