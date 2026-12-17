"""Tabular machine-learning baselines with grid search on the inner validation split.

Every model is trained on the fold's training rows with balanced class weights; the grid point
with the best validation AUC is kept. Gradient-boosting models use the validation rows for early
stopping as well.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

N_JOBS = 16


def _grid(space: dict) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    n, pos = len(y), y.sum()
    return np.where(y == 1, n / (2 * pos), n / (2 * (n - pos)))


class _Platt:
    """Sigmoid of a linear map of the SVM margin, fitted on the training rows."""

    def __init__(self, svm, x, y):
        self.svm = svm
        self.lr = LogisticRegression(C=1e6).fit(svm.decision_function(x)[:, None], y)

    def predict_proba(self, x):
        return self.lr.predict_proba(self.svm.decision_function(x)[:, None])


def make_model(kind: str, params: dict, seed: int, n_num: int, n_cat: int):
    if kind == "lr":
        return LogisticRegression(C=params["C"], class_weight="balanced", max_iter=5000)
    if kind == "svm":
        return make_pipeline(Nystroem(gamma=params["gamma"], n_components=1500, random_state=seed),
                             LinearSVC(C=params["C"], class_weight="balanced", max_iter=20000, dual="auto"))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=500, max_features=params["max_features"],
                                      min_samples_leaf=params["min_samples_leaf"], class_weight="balanced_subsample",
                                      n_jobs=N_JOBS, random_state=seed)
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=3000, learning_rate=params["learning_rate"], max_depth=params["max_depth"],
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=params["min_child_weight"],
                             tree_method="hist", eval_metric="logloss", early_stopping_rounds=100, n_jobs=N_JOBS,
                             random_state=seed)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=3000, learning_rate=params["learning_rate"], num_leaves=params["num_leaves"],
                              min_child_samples=params["min_child_samples"], subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, n_jobs=N_JOBS, random_state=seed, verbose=-1)
    if kind == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=5000, learning_rate=params["learning_rate"], depth=params["depth"],
                                  l2_leaf_reg=params["l2_leaf_reg"], auto_class_weights="Balanced",
                                  od_type="Iter", od_wait=200, eval_metric="Logloss", random_seed=seed,
                                  thread_count=N_JOBS, verbose=False, allow_writing_files=False)
    raise ValueError(kind)


GRIDS = {
    "lr": {"C": [0.001, 0.01, 0.1, 1.0, 10.0]},
    "svm": {"gamma": [0.005, 0.02, 0.05], "C": [0.01, 0.1, 1.0]},
    "rf": {"max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 5, 20]},
    "xgboost": {"max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1], "min_child_weight": [1, 5]},
    "lightgbm": {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1], "min_child_samples": [20, 100]},
    "catboost": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.1], "l2_leaf_reg": [3, 10]},
}

# Input representation per model: linear models need one-hot categoricals; trees take ordinal
# codes; CatBoost takes the categorical columns natively.
INPUT = {"lr": "onehot", "svm": "onehot", "rf": "ordinal", "xgboost": "ordinal", "lightgbm": "ordinal",
         "catboost": "catboost"}


def _fit(kind, model, xtr, ytr, xva, yva, cat_idx, sample_weight=None):
    """sample_weight (CatBoost only): per-row weights, multiplied by the balanced class weights."""
    if sample_weight is not None and kind != "catboost":
        raise ValueError(f"{kind}: sample weights are supported for CatBoost only")
    w = _balanced_weights(ytr)
    if kind == "svm":
        model.fit(xtr, ytr)
        return _Platt(model, xtr, ytr)
    if kind == "xgboost":
        model.fit(xtr, ytr, sample_weight=w, eval_set=[(xva, yva)], sample_weight_eval_set=[_balanced_weights(yva)],
                  verbose=False)
        return model
    if kind == "lightgbm":
        import lightgbm as lgb
        model.fit(xtr, ytr, sample_weight=w, eval_set=[(xva, yva)], eval_sample_weight=[_balanced_weights(yva)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        return model
    if kind == "catboost":
        from catboost import Pool
        model.fit(Pool(xtr, ytr, cat_features=cat_idx, weight=sample_weight),
                  eval_set=Pool(xva, yva, cat_features=cat_idx), use_best_model=True)
        return model
    if kind == "rf":
        model.fit(xtr, ytr)
        return model
    model.fit(xtr, ytr)
    return model


def grid_search(kind: str, xtr, ytr, xva, yva, seed: int, n_num: int, n_cat: int, cat_idx=None, log=print,
                sample_weight=None):
    """Returns (best fitted model, best params, list of {params, val_auc})."""
    results, best = [], (-1.0, None, None)
    for params in _grid(GRIDS[kind]):
        t = time.time()
        model = _fit(kind, make_model(kind, params, seed, n_num, n_cat), xtr, ytr, xva, yva, cat_idx, sample_weight)
        auc = roc_auc_score(yva, model.predict_proba(xva)[:, 1])
        results.append({"params": params, "val_auc": float(auc), "seconds": round(time.time() - t, 1)})
        log(f"    {kind} {params}: val AUC {auc:.4f} ({time.time() - t:.0f}s)")
        if auc > best[0]:
            best = (auc, model, params)
    return best[1], best[2], results
