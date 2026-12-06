import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from stroke_exp.metrics import (best_f1_threshold, binary_metrics, bootstrap_auc, delong_auc_variance,
                                delong_test)


def _data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    p1 = np.clip(0.5 * y + rng.normal(0.3, 0.25, n), 0, 1)
    p2 = np.clip(0.3 * y + rng.normal(0.3, 0.25, n), 0, 1)
    return y, p1, p2


def test_binary_metrics_match_sklearn():
    y, p, _ = _data()
    m = binary_metrics(y, p, 0.5)
    pred = (p >= 0.5).astype(int)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["f1"] == pytest.approx(f1_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred))
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["specificity"] == pytest.approx(((pred == 0) & (y == 0)).sum() / (y == 0).sum())
    assert m["accuracy"] == pytest.approx((pred == y).mean())
    assert m["n"] == len(y) and m["n_pos"] == y.sum()


def test_best_f1_threshold_is_optimal_and_tie_safe():
    y, p, _ = _data()
    thr = best_f1_threshold(y, p)
    best = f1_score(y, p >= thr)
    for t in np.unique(p):
        assert f1_score(y, p >= t) <= best + 1e-12
    # ties: identical scores must land on the same side
    y2 = np.array([1, 0, 1, 0, 0])
    p2 = np.array([0.9, 0.9, 0.5, 0.5, 0.1])
    t2 = best_f1_threshold(y2, p2)
    assert t2 in (0.9, 0.5)
    assert binary_metrics(y2, p2, t2)["f1"] == pytest.approx(max(f1_score(y2, p2 >= t) for t in (0.9, 0.5, 0.1)))


def _delong_slow(y, p):
    """Direct O(m n) structural components."""
    pos, neg = p[y == 1], p[y == 0]
    psi = (pos[:, None] > neg[None]).astype(float) + 0.5 * (pos[:, None] == neg[None])
    v10, v01 = psi.mean(1), psi.mean(0)
    return psi.mean(), v10, v01


def test_delong_matches_direct_computation():
    y, p1, p2 = _data(300)
    auc, var = delong_auc_variance(y, p1)
    a, v10, v01 = _delong_slow(y, p1)
    assert auc == pytest.approx(roc_auc_score(y, p1)) and auc == pytest.approx(a)
    assert var == pytest.approx(np.var(v10, ddof=1) / len(v10) + np.var(v01, ddof=1) / len(v01))
    _, w10, w01 = _delong_slow(y, p2)
    cov = np.cov(v10, w10)[0, 1] / len(v10) + np.cov(v01, w01)[0, 1] / len(v01)
    var2 = np.var(w10, ddof=1) / len(w10) + np.var(w01, ddof=1) / len(w01)
    z = (a - roc_auc_score(y, p2)) / np.sqrt(var + var2 - 2 * cov)
    r = delong_test(y, p1, p2)
    assert r["z"] == pytest.approx(z) and r["p"] < 0.05 and r["diff"] > 0


def test_delong_identical_scores():
    y, p, _ = _data()
    r = delong_test(y, p, p)
    assert r["diff"] == 0 and r["p"] == 1.0


def test_bootstrap_ci_contains_auc_and_clusters_matter():
    y, p1, p2 = _data(600)
    groups = np.repeat(np.arange(150), 4)
    out = bootstrap_auc(y, {"a": p1, "b": p2}, groups, n_boot=300, seed=1)
    for k in ("a", "b"):
        auc, lo, hi = out[k]
        assert lo < auc < hi
    assert out["_samples"]["a"].shape == (300,)
    # paired: same resamples for both
    assert np.mean(out["_samples"]["a"] > out["_samples"]["b"]) > 0.9
    flat = bootstrap_auc(y, {"a": p1}, None, n_boot=200, seed=1)
    assert flat["a"][1] < flat["a"][0] < flat["a"][2]
