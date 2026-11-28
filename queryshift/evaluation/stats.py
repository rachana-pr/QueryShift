"""Uncertainty and significance for per-query metric scores.

* ``bootstrap_ci``: percentile bootstrap CI of the mean, resampling queries.
* ``paired_randomization_test``: two-sided paired sign-flip permutation test on
  the mean difference between two systems evaluated on the same queries
  (Smucker et al., 2007). The p-value uses the (b + 1) / (n + 1) correction so
  it is never exactly 0.
* ``holm_bonferroni``: step-down correction for a family of p-values.

All randomness comes from ``numpy.random.default_rng(seed)``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], n_samples: int = 2000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, low, high)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_samples, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_randomization_test(a: Sequence[float], b: Sequence[float], n_samples: int = 10000,
                              seed: int = 42) -> dict[str, float]:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("paired test needs two non-empty arrays of equal length")
    d = x - y
    observed = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_samples, d.size))
    null = (signs * d).mean(axis=1)
    # two-sided; small tolerance so exact ties with the observed value count
    extreme = np.sum(np.abs(null) >= abs(observed) - 1e-12)
    return {"mean_diff": float(observed), "p_value": float((extreme + 1) / (n_samples + 1))}


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values (same order as input)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()
