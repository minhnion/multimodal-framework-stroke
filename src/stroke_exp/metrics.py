"""Metrics, decision thresholds, cluster bootstrap confidence intervals and DeLong's test."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 (predict positive when p >= threshold). Chosen on validation rows
    and applied unchanged to test rows."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    # only cut where the score changes, so ties fall on one side
    last = np.r_[ps[1:] != ps[:-1], True]
    tp, fp, cand = tp[last], fp[last], ps[last]
    f1 = 2 * tp / (tp + fp + y.sum())
    return float(cand[int(np.argmax(f1))])


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    both = len(np.unique(y)) == 2
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "auc": roc_auc_score(y, p) if both else float("nan"),
        "auprc": average_precision_score(y, p) if both else float("nan"),
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "recall": recall,
        "precision": precision,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "accuracy": (tp + tn) / len(y),
        "brier": float(np.mean((p - y) ** 2)),
        "threshold": float(threshold),
        "n": len(y),
        "n_pos": int(y.sum()),
    }


# DeLong ------------------------------------------------------------------------------------------
def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def _delong_components(y: np.ndarray, scores: np.ndarray):
    """Fast DeLong (Sun & Xu 2014). scores: (k, n). Returns aucs (k,), covariance (k, k)."""
    y = np.asarray(y).astype(bool)
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_auc_variance(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    aucs, cov = _delong_components(y, np.asarray(p, dtype=float)[None, :])
    return float(aucs[0]), float(cov[0, 0])


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """Two-sided DeLong test for two correlated ROC AUCs on the same rows."""
    aucs, cov = _delong_components(y, np.vstack([p1, p2]).astype(float))
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        z, pval = (0.0, 1.0) if diff == 0 else (np.inf * np.sign(diff), 0.0)
    else:
        z = diff / np.sqrt(var)
        pval = 2 * stats.norm.sf(abs(z))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": float(diff), "z": float(z), "p": float(pval)}


# Bootstrap ---------------------------------------------------------------------------------------
def _cluster_indices(groups: np.ndarray | None, n: int) -> list[np.ndarray]:
    if groups is None:
        return [np.array([i]) for i in range(n)]
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]


def bootstrap_auc(y: np.ndarray, probs: dict[str, np.ndarray], groups: np.ndarray | None = None,
                  n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile CI of AUC by resampling patients (clusters) with replacement. With two or more
    score sets, the same resamples are used for every set, so differences are paired.
    Returns {name: (auc, lo, hi)} and the resampled AUCs under '_samples'."""
    y = np.asarray(y).astype(int)
    clusters = _cluster_indices(groups, len(y))
    sizes = np.array([len(c) for c in clusters])
    flat = np.concatenate(clusters)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    rng = np.random.default_rng(seed)
    samples = {k: np.empty(n_boot) for k in probs}
    for b in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        sz, st = sizes[pick], starts[pick]
        within = np.arange(sz.sum()) - np.repeat(np.cumsum(sz) - sz, sz)
        idx = flat[np.repeat(st, sz) + within]
        yb = y[idx]
        if yb.min() == yb.max():
            for k in probs:
                samples[k][b] = np.nan
            continue
        for k, p in probs.items():
            samples[k][b] = roc_auc_score(yb, np.asarray(p)[idx])
    alpha = (1 - level) / 2
    out = {}
    for k, p in probs.items():
        s = samples[k][~np.isnan(samples[k])]
        out[k] = (float(roc_auc_score(y, p)), float(np.quantile(s, alpha)), float(np.quantile(s, 1 - alpha)))
    out["_samples"] = samples
    return out
