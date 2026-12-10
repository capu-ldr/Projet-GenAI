import numpy as np
import pytest

from molqr.metrics import bootstrap_ci, hits_at_k, mrr, paired_bootstrap_delta, summarize


def test_hits_and_mrr():
    ranks = np.array([1, 2, 10, 11])
    assert hits_at_k(ranks, 1) == 0.25
    assert hits_at_k(ranks, 10) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0.1 + 1 / 11) / 4)


def test_summarize_keys():
    s = summarize(np.array([1, 3]), np.array([1.0, 0.5]))
    assert set(s) >= {"hits@1", "hits@10", "mrr", "top1_tanimoto", "median_rank", "n"}


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(0).random(500)
    m, lo, hi = bootstrap_ci(v, n_boot=300)
    assert lo <= m <= hi
    assert hi - lo < 0.1


def test_paired_delta_detects_improvement():
    a = np.full(200, 0.1)
    b = np.full(200, 0.3)
    d, lo, _hi = paired_bootstrap_delta(a, b, n_boot=200)
    assert d == pytest.approx(0.2) and lo > 0
