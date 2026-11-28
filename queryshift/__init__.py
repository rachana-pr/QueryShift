"""QueryShift: robustness of RAG retrieval strategies under query distribution shift."""
import os

# FAISS and PyTorch each bundle an OpenMP runtime on macOS; limiting OpenMP to
# one thread avoids a known crash. PyTorch intra-op threads are still set
# explicitly via ExperimentConfig.torch_threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"
