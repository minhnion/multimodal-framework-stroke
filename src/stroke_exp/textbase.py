"""Classical baselines on the text and on text availability (experiment E1, specs/03).

- tfidf_lr: TF-IDF of the model text (the same string the encoders read) + logistic regression.
- tfidf_tab_lr: the TF-IDF block next to the tabular design matrix of the linear baselines
  (z-scored numerics, one-hot categoricals), scaled by a weight chosen on validation.
- catboost_tfidf: CatBoost on the tabular features plus a truncated SVD of the TF-IDF.
- catboost_flags: CatBoost on the tabular features plus the two text-availability flags; measures
  how much the care-process shortcut ("a neuro-imaging report exists") adds.
- flag_radiology: the availability flag itself as the score (no training).

The vectoriser and the SVD are fitted on the fold's training rows only. Every grid point is
fitted on the training rows and scored on the validation rows; the best validation AUC wins.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import classic

TFIDF = dict(min_df=5, max_features=200_000, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
SVD_DIM = 256
FLAGS = ["has_radiology", "has_clinical"]
GRIDS = {
    "tfidf_lr": {"C": [0.25, 1.0, 4.0, 16.0]},
    "tfidf_tab_lr": {"C": [0.25, 1.0, 4.0, 16.0], "tab_weight": [0.1, 0.3, 1.0]},
}


def _grid(space: dict) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]


def fit_tfidf(train_texts: pd.Series, min_df: int | None = None) -> TfidfVectorizer:
    kw = dict(TFIDF)
    if min_df is not None:
        kw["min_df"] = min_df
    return TfidfVectorizer(**kw).fit(train_texts.fillna("").to_numpy())


def _lr(C: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=5000, random_state=seed)


def search_lr(kind: str, X: dict, y: dict, seed: int, log=print, make=None):
    """Grid search of a logistic regression over GRIDS[kind]. `make(params)` returns the design
    matrices {split: X} for a grid point (default: X unchanged). Returns (model, params, results,
    design of the best point)."""
    best, results = (-1.0, None, None, None), []
    cache = {}
    def design_key(params):
        return tuple(sorted((k, v) for k, v in params.items() if k != "C"))
    for params in sorted(_grid(GRIDS[kind]), key=lambda q: (design_key(q), q["C"])):
        key = design_key(params)
        if key not in cache:
            cache = {key: X if make is None else make(params)}  # keep one design in memory
        D = cache[key]
        t = time.time()
        model = _lr(params["C"], seed).fit(D["train"], y["train"])
        auc = roc_auc_score(y["val"], model.predict_proba(D["val"])[:, 1])
        results.append({"params": params, "val_auc": float(auc), "seconds": round(time.time() - t, 1)})
        log(f"    {kind} {params}: val AUC {auc:.4f} ({time.time() - t:.0f}s)")
        if auc > best[0]:
            best = (auc, model, params, D)
    return best[1], best[2], results, best[3]


def tabular_with(prep, A: dict, extra: dict | None = None) -> dict:
    """CatBoost design frames: tabular columns (categoricals as codes) plus extra numeric columns."""
    out = {}
    for split, (xn, xc) in A.items():
        df = pd.DataFrame(xn, columns=prep.numeric)
        for j, c in enumerate(prep.categorical):
            df[c] = xc[:, j]
        if extra is not None:
            e = extra[split]
            df = pd.concat([df, pd.DataFrame(e, columns=[f"x{i}" for i in range(e.shape[1])])], axis=1)
        out[split] = df
    return out


def run(kind: str, texts: dict, flags: dict, prep, A: dict, y: dict, seed: int, log=print):
    """Fit one baseline. texts/flags/A: {split: ...} for 'train', 'val' and every split to predict.
    Returns (predictions {split: prob}, info)."""
    splits = list(A)
    t0 = time.time()
    info: dict = {}
    if kind in ("tfidf_lr", "tfidf_tab_lr", "catboost_tfidf"):
        vec = fit_tfidf(texts["train"])
        T = {s: vec.transform(texts[s].fillna("").to_numpy()) for s in splits}
        info["vocabulary"] = len(vec.vocabulary_)
    if kind == "tfidf_lr":
        model, params, grid, D = search_lr(kind, T, y, seed, log)
    elif kind == "tfidf_tab_lr":
        tab = {s: sparse.csr_matrix(prep.one_hot(*A[s])) for s in splits}

        def make(params):
            return {s: sparse.hstack([T[s], params["tab_weight"] * tab[s]], format="csr") for s in splits}
        model, params, grid, D = search_lr(kind, T, y, seed, log, make)
    elif kind == "catboost_tfidf":
        svd = TruncatedSVD(SVD_DIM, random_state=seed).fit(T["train"])
        info["svd_explained_variance"] = float(svd.explained_variance_ratio_.sum())
        D = tabular_with(prep, A, {s: svd.transform(T[s]).astype(np.float32) for s in splits})
    elif kind == "catboost_flags":
        D = tabular_with(prep, A, {s: flags[s].astype(np.float32) for s in splits})
    else:
        raise ValueError(kind)
    if kind.startswith("catboost"):
        n_num, n_cat = len(prep.numeric), len(prep.categorical)
        cat_idx = list(range(n_num, n_num + n_cat))
        model, params, grid = classic.grid_search("catboost", D["train"], y["train"], D["val"], y["val"], seed,
                                                  n_num, n_cat, cat_idx, log)
    preds = {s: model.predict_proba(D[s])[:, 1] for s in splits if s != "train"}
    info.update({"params": params, "grid": grid, "seconds": round(time.time() - t0, 1)})
    return preds, info
