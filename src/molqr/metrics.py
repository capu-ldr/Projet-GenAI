"""Retrieval metrics computed from 1-based ranks, with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np


def hits_at_k(ranks: np.ndarray, k: int) -> float:
    return float(np.mean(np.asarray(ranks) <= k))


def mrr(ranks: np.ndarray) -> float:
    return float(np.mean(1.0 / np.asarray(ranks, dtype=np.float64)))


def summarize(ranks: np.ndarray, top1_tanimoto: np.ndarray | None = None) -> dict[str, float]:
    ranks = np.asarray(ranks)
    out = {
        "hits@1": hits_at_k(ranks, 1),
        "hits@10": hits_at_k(ranks, 10),
        "mrr": mrr(ranks),
        "median_rank": float(np.median(ranks)),
        "n": len(ranks),
    }
    if top1_tanimoto is not None:
        out["top1_tanimoto"] = float(np.mean(top1_tanimoto))
    return out


def bootstrap_ci(values: np.ndarray, stat=np.mean, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for `stat` over per-query values."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.array([stat(values[i]) for i in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(values)), float(lo), float(hi)


def paired_bootstrap_delta(values_a: np.ndarray, values_b: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """CI on mean(b - a) over the same queries (e.g. reciprocal ranks of two systems)."""
    d = np.asarray(values_b, dtype=np.float64) - np.asarray(values_a, dtype=np.float64)
    return bootstrap_ci(d, n_boot=n_boot, seed=seed)


def summarize_with_ci(ranks: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    ranks = np.asarray(ranks, dtype=np.float64)
    return {
        "hits@1": list(bootstrap_ci((ranks <= 1).astype(float), n_boot=n_boot, seed=seed)),
        "hits@10": list(bootstrap_ci((ranks <= 10).astype(float), n_boot=n_boot, seed=seed)),
        "mrr": list(bootstrap_ci(1.0 / ranks, n_boot=n_boot, seed=seed)),
    }
