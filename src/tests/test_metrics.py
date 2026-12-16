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


def _bootstrap_by_index(y, p, groups, n_boot, seed):
    """The previous implementation: materialise each resample's rows and call roc_auc_score."""
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == c) for c in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[c] for c in pick])
        out.append(roc_auc_score(y[idx], p[idx]) if y[idx].min() != y[idx].max() else np.nan)
    return np.array(out)


def test_fast_bootstrap_equals_resampling_rows():
    rng = np.random.default_rng(3)
    y, p1, _ = _data(400, seed=3)
    p1 = np.round(p1, 1)  # many ties
    groups = rng.integers(0, 120, 400)
    fast = bootstrap_auc(y, {"a": p1}, groups, n_boot=60, seed=7)["_samples"]["a"]
    slow = _bootstrap_by_index(y, p1, groups, 60, 7)
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-12)


def test_fast_bootstrap_accepts_tuple_keys():
    y, p1, p2 = _data(200)
    out = bootstrap_auc(y, {("a", 0): p1, ("a", 1): p2}, None, n_boot=20, seed=0)
    assert out[("a", 0)][0] == pytest.approx(roc_auc_score(y, p1))
    assert out["_samples"][("a", 1)].shape == (20,)


def _bootstrap_ap_by_index(y, p, groups, n_boot, seed):
    from sklearn.metrics import average_precision_score
    _, cluster_of = np.unique(groups, return_inverse=True)
    n = cluster_of.max() + 1
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(cluster_of == c) for c in range(n)]
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([members[c] for c in rng.integers(0, n, n)])
        out.append(average_precision_score(y[idx], p[idx]) if y[idx].min() != y[idx].max() else np.nan)
    return np.array(out)


def test_weighted_average_precision_equals_sklearn():
    from sklearn.metrics import average_precision_score
    from stroke_exp.metrics import _SortedScores
    rng = np.random.default_rng(5)
    y, p, _ = _data(300, seed=5)
    p = np.round(p, 1)  # ties
    ss = _SortedScores(y, p)
    for _ in range(5):
        w = rng.integers(0, 4, len(y)).astype(float)
        assert ss.ap(w) == pytest.approx(average_precision_score(y, p, sample_weight=w), abs=1e-12)
    assert ss.ap(np.ones(len(y))) == pytest.approx(average_precision_score(y, p), abs=1e-12)


def test_fast_ap_bootstrap_equals_resampling_rows():
    rng = np.random.default_rng(3)
    y, p1, p2 = _data(400, seed=3)
    p1 = np.round(p1, 1)
    groups = rng.integers(0, 120, 400)
    out = bootstrap_auc(y, {"a": p1, "b": p2}, groups, n_boot=60, seed=7, with_ap=True)
    slow = _bootstrap_ap_by_index(y, p1, groups, 60, 7)
    np.testing.assert_allclose(out["_samples_ap"]["a"], slow, rtol=0, atol=1e-12)
    ap, lo, hi = out["_ap"]["b"]
    assert lo <= ap <= hi
    assert "_ap" not in bootstrap_auc(y, {"a": p1}, groups, n_boot=5, seed=7)
