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

Step 5b (specs/03): `TextPipeline` refits tfidf_tab_lr or catboost_tfidf at its selected grid point so
that it can predict new text (E6 conditions, eICU); `condition_texts` builds the text of a condition.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import classic
from .config import CLINICAL_PLACEHOLDER, MODEL_TEXT, RADIOLOGY_PLACEHOLDER, REMOVAL_CONDITIONS
from .textenc import stream_texts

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


def run(kind: str, texts: dict, flags: dict, prep, A: dict, y: dict, seed: int, log=print, train_aug=None):
    """Fit one baseline. texts/flags/A: {split: ...} for 'train', 'val' and every split to predict.
    Returns (predictions {split: prob}, info); info["_pipeline"] is the fitted TextPipeline for the
    PIPELINE_KINDS (not serialisable: the caller saves it).
    train_aug (catboost_tfidf only; modality dropout, specs/03): [(training texts, weight)]. The classifier
    is trained on the training rows once per entry, each copy with that text and sample weight; the
    vectoriser and the SVD are still fitted on texts['train'], and selection uses the validation rows."""
    if train_aug is not None and kind != "catboost_tfidf":
        raise ValueError(f"{kind}: training with modality dropout is implemented for catboost_tfidf only")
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
        info["_pipeline"] = TextPipeline(kind, dict(params), prep, vec, None, model)
    elif kind == "catboost_tfidf":
        svd = TruncatedSVD(SVD_DIM, random_state=seed).fit(T["train"])
        info["svd_explained_variance"] = float(svd.explained_variance_ratio_.sum())
        D = tabular_with(prep, A, {s: svd.transform(T[s]).astype(np.float32) for s in splits})
    elif kind == "catboost_flags":
        D = tabular_with(prep, A, {s: flags[s].astype(np.float32) for s in splits})
    else:
        raise ValueError(kind)
    ytr, weight = y["train"], None
    if train_aug is not None:
        D["train"] = pd.concat([tabular_with(prep, {"x": A["train"]},
                                             {"x": svd.transform(vec.transform(t.fillna("").to_numpy())).astype(np.float32)})["x"]
                                for t, _ in train_aug], ignore_index=True)
        ytr = np.tile(y["train"], len(train_aug))
        weight = np.repeat([float(w) for _, w in train_aug], len(y["train"]))
        info["train_rows"] = len(ytr)
    if kind.startswith("catboost"):
        n_num, n_cat = len(prep.numeric), len(prep.categorical)
        cat_idx = list(range(n_num, n_num + n_cat))
        model, params, grid = classic.grid_search("catboost", D["train"], ytr, D["val"], y["val"], seed,
                                                  n_num, n_cat, cat_idx, log, sample_weight=weight)
        if kind == "catboost_tfidf":
            info["_pipeline"] = TextPipeline(kind, dict(params), prep, vec, svd, model)
    preds = {s: model.predict_proba(D[s])[:, 1] for s in splits if s != "train"}
    info.update({"params": params, "grid": grid, "seconds": round(time.time() - t0, 1)})
    return preds, info


# Refitted pipelines (step 5b) ---------------------------------------------------------------------
PIPELINE_KINDS = ("tfidf_tab_lr", "catboost_tfidf")


def condition_texts(df: pd.DataFrame, condition: str) -> pd.Series:
    """Model text of every row under an E6 condition ('full' or a key of REMOVAL_CONDITIONS): a removed
    stream becomes its placeholder, in the format of the cohort's `text` column."""
    if condition == "full":
        return df["text"]
    variant = REMOVAL_CONDITIONS[condition]
    if variant is None:
        clin, rad = [CLINICAL_PLACEHOLDER] * len(df), [RADIOLOGY_PLACEHOLDER] * len(df)
    else:
        clin, rad = stream_texts(df, variant)
    return pd.Series([MODEL_TEXT.format(clinical=c, radiology=r) for c, r in zip(clin, rad)], index=df.index)


@dataclass
class TextPipeline:
    """A fitted tfidf_tab_lr or catboost_tfidf model: predicts any rows from their text and tabular arrays."""
    kind: str
    params: dict
    prep: object
    vec: TfidfVectorizer
    svd: TruncatedSVD | None
    model: object

    def design(self, texts: pd.Series, xn: np.ndarray, xc: np.ndarray):
        T = self.vec.transform(texts.fillna("").to_numpy())
        if self.kind == "tfidf_tab_lr":
            return sparse.hstack([T, self.params["tab_weight"] * sparse.csr_matrix(self.prep.one_hot(xn, xc))],
                                 format="csr")
        return tabular_with(self.prep, {"x": (xn, xc)}, {"x": self.svd.transform(T).astype(np.float32)})["x"]

    def predict(self, texts: pd.Series, xn: np.ndarray, xc: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.design(texts, xn, xc))[:, 1]


def fit_pipeline(kind: str, params: dict, texts: dict, prep, A: dict, y: dict, seed: int) -> TextPipeline:
    """The model `run` selects, fitted again at its grid point `params` (each grid point is fitted
    independently, so this is the same model). texts/A/y: {'train', 'val'}."""
    if kind not in PIPELINE_KINDS:
        raise ValueError(f"{kind}: no refitted pipeline (only {', '.join(PIPELINE_KINDS)})")
    vec = fit_tfidf(texts["train"])
    svd = None
    if kind == "catboost_tfidf":
        svd = TruncatedSVD(SVD_DIM, random_state=seed).fit(vec.transform(texts["train"].fillna("").to_numpy()))
    pipe = TextPipeline(kind, dict(params), prep, vec, svd, None)
    D = {s: pipe.design(texts[s], *A[s]) for s in ("train", "val")}
    if kind == "tfidf_tab_lr":
        pipe.model = _lr(params["C"], seed).fit(D["train"], y["train"])
    else:
        n_num, n_cat = len(prep.numeric), len(prep.categorical)
        pipe.model = classic._fit("catboost", classic.make_model("catboost", params, seed, n_num, n_cat), D["train"],
                                  y["train"], D["val"], y["val"], list(range(n_num, n_num + n_cat)))
    return pipe
