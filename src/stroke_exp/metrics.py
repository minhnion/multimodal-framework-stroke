"""Metrics, decision thresholds, cluster bootstrap confidence intervals and DeLong's test."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


EPS = 1e-6


def logit_clipped(p) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


class Platt:
    """p_recal = sigmoid(a + b * logit(p)), fitted by (essentially unpenalised) logistic regression.
    With b > 0 the map is increasing, so it keeps the ranking (and the AUC) of the scores it is applied to."""

    def fit(self, p, y) -> "Platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit_clipped(p)[:, None], np.asarray(y).astype(int))
        self.a, self.b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
        return self

    def __call__(self, p) -> np.ndarray:
        return expit(self.a + self.b * logit_clipped(p))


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
class _SortedScores:
    """One score vector sorted once, so the AUC of any row weighting (a bootstrap resample is a
    vector of row multiplicities) costs one pass. Ties count one half, as in roc_auc_score."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        order = np.argsort(np.asarray(p, dtype=float), kind="mergesort")
        ps = np.asarray(p, dtype=float)[order]
        self.order = order
        self.pos = np.asarray(y)[order].astype(bool)
        # tie groups along the sorted order
        self.group = np.r_[0, np.cumsum(ps[1:] != ps[:-1])]
        self.n_groups = int(self.group[-1]) + 1

    def auc(self, w: np.ndarray) -> float:
        w = w[self.order]
        wp = np.where(self.pos, w, 0.0)
        wn = w - wp
        neg_in_group = np.bincount(self.group, weights=wn, minlength=self.n_groups)
        neg_below_group = np.r_[0.0, np.cumsum(neg_in_group)[:-1]]
        pos_in_group = np.bincount(self.group, weights=wp, minlength=self.n_groups)
        total_pos, total_neg = pos_in_group.sum(), neg_in_group.sum()
        if total_pos == 0 or total_neg == 0:
            return float("nan")
        num = np.sum(pos_in_group * (neg_below_group + 0.5 * neg_in_group))
        return float(num / (total_pos * total_neg))

    def ap(self, w: np.ndarray) -> float:
        """Average precision (area under the precision-recall curve, step-wise) of a row weighting,
        equal to sklearn's average_precision_score with these sample weights. Tied scores form one
        threshold."""
        w = w[self.order]
        wp = np.where(self.pos, w, 0.0)
        pos_in_group = np.bincount(self.group, weights=wp, minlength=self.n_groups)
        all_in_group = np.bincount(self.group, weights=w, minlength=self.n_groups)
        # thresholds from the highest score down: rows at or above each tie group
        tp = np.cumsum(pos_in_group[::-1])
        flagged = np.cumsum(all_in_group[::-1])
        gain = pos_in_group[::-1]
        if tp[-1] == 0:
            return float("nan")
        use = gain > 0
        return float(np.sum(gain[use] * tp[use] / flagged[use]) / tp[-1])


def bootstrap_auc(y: np.ndarray, probs: dict, groups: np.ndarray | None = None,
                  n_boot: int = 2000, seed: int = 0, level: float = 0.95, with_ap: bool = False) -> dict:
    """Percentile CI of AUC by resampling patients (clusters) with replacement. With two or more
    score sets, the same resamples are used for every set, so differences are paired.
    Returns {name: (auc, lo, hi)} and the resampled AUCs under '_samples'. with_ap: the same for the
    average precision (AUPRC) on the same resamples, under '_ap' and '_samples_ap'.

    A resample is represented by row multiplicities (how often each row's patient was drawn); the
    AUC of the resample equals the weighted AUC with those multiplicities."""
    y = np.asarray(y).astype(int)
    if groups is None:
        cluster_of = np.arange(len(y))
    else:
        _, cluster_of = np.unique(groups, return_inverse=True)
    n_clusters = int(cluster_of.max()) + 1 if len(y) else 0
    rng = np.random.default_rng(seed)
    sorted_scores = {k: _SortedScores(y, p) for k, p in probs.items()}
    samples = {k: np.empty(n_boot) for k in probs}
    samples_ap = {k: np.empty(n_boot) for k in probs} if with_ap else {}
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        w = np.bincount(pick, minlength=n_clusters)[cluster_of].astype(float)
        yw = np.bincount(y, weights=w, minlength=2)
        if yw[0] == 0 or yw[1] == 0:
            for k in probs:
                samples[k][b] = np.nan
                if with_ap:
                    samples_ap[k][b] = np.nan
            continue
        for k, ss in sorted_scores.items():
            samples[k][b] = ss.auc(w)
            if with_ap:
                samples_ap[k][b] = ss.ap(w)
    alpha = (1 - level) / 2
    out = {}
    for k, p in probs.items():
        s = samples[k][~np.isnan(samples[k])]
        out[k] = (float(roc_auc_score(y, p)), float(np.quantile(s, alpha)), float(np.quantile(s, 1 - alpha)))
    out["_samples"] = samples
    if with_ap:
        out["_ap"] = {}
        for k, p in probs.items():
            s = samples_ap[k][~np.isnan(samples_ap[k])]
            out["_ap"][k] = (float(average_precision_score(y, p)), float(np.quantile(s, alpha)),
                             float(np.quantile(s, 1 - alpha)))
        out["_samples_ap"] = samples_ap
    return out
