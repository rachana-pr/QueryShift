"""CLI: build data/corpus/*.jsonl. Usage: python scripts/build_corpus.py [--docs-dir PATH]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from queryshift.corpus.build import build_all  # noqa: E402
from queryshift.errors import CorpusError  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", type=Path, default=None,
                    help="CPython Doc _sources directory (contains library/ast.rst.txt)")
    args = ap.parse_args()
    try:
        m = build_all(args.docs_dir)
    except CorpusError as e:
        sys.exit(f"error: {e}")
    print(json.dumps({k: m[k] for k in ("n_main_chunks", "n_distractor_chunks", "dedup")}, indent=2))
