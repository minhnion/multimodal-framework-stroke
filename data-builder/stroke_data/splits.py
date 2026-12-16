"""Stratified 5-fold cross-validation with an inner validation split, grouped by patient.

The paper stratifies admissions. We also keep every admission of one patient
inside one part, otherwise the same person can sit in train and test.

sklearn's StratifiedGroupKFold balances labels poorly when shuffled, so the
folds are drawn over patients with an ordinary StratifiedKFold. A patient's
stratum is (number of stroke admissions, number of admissions), both capped,
which keeps the admission-level stroke rate of every part close to the cohort.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import N_FOLDS, SPLIT_SEED, VAL_FRACTION


def _patient_folds(labels: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Fold index (0..n_splits-1) for every row, constant within a group."""
    pat = pd.DataFrame({"g": groups, "y": labels}).groupby("g").y.agg(["sum", "size"])
    key = pat["sum"].clip(upper=2).astype(str) + "_" + pat["size"].clip(upper=3).astype(str)
    small = key.map(key.value_counts()) < n_splits
    key[small] = "pos" + pat["sum"][small].clip(upper=1).astype(str)
    small = key.map(key.value_counts()) < n_splits
    key[small] = "rest"
    small = key.map(key.value_counts()) < n_splits
    key[small] = key[~small].value_counts().idxmax() if (~small).any() else "rest"
    fold_of_group = pd.Series(-1, index=pat.index)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(skf.split(np.zeros(len(pat)), key.to_numpy())):
        fold_of_group.iloc[idx] = k
    return fold_of_group.loc[groups].to_numpy()


def make_splits(
    df: pd.DataFrame,
    id_col: str,
    label_col: str,
    group_col: str,
    n_folds: int = N_FOLDS,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
):
    """Return (fold Series aligned to df, splits dict).

    splits[k] = {"train": [...], "val": [...], "test": [...]} with ids from id_col.
    Fold k's test set is the rows with fold == k; its val set is about
    `val_fraction` of the remaining rows, again grouped and stratified.
    """
    y = df[label_col].to_numpy()
    groups = df[group_col].to_numpy()
    ids = df[id_col].to_numpy()
    fold = _patient_folds(y, groups, n_folds, seed)

    n_inner = max(2, int(round(1.0 / val_fraction)))
    splits = {}
    for k in range(n_folds):
        test_idx = np.where(fold == k)[0]
        pool_idx = np.where(fold != k)[0]
        inner = _patient_folds(y[pool_idx], groups[pool_idx], n_inner, seed + k + 1)
        val_idx = pool_idx[inner == 0]
        train_idx = pool_idx[inner != 0]
        splits[str(k)] = {
            "train": ids[train_idx].tolist(),
            "val": ids[val_idx].tolist(),
            "test": ids[test_idx].tolist(),
        }
    return pd.Series(fold, index=df.index, name="fold"), splits


def temporal_split(
    df: pd.DataFrame,
    id_col: str,
    label_col: str,
    group_col: str,
    period_col: str,
    test_periods,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict:
    """One split: test = rows whose period is in test_periods; validation = about val_fraction of the
    other rows, grouped by patient and stratified like the CV folds; train = the rest. A patient must
    not have rows on both sides of the time boundary (MIMIC's anchor-year group is per patient)."""
    test = df[period_col].isin(list(test_periods)).to_numpy()
    groups = df[group_col].to_numpy()
    if set(groups[test]) & set(groups[~test]):
        raise ValueError("a patient has rows on both sides of the time boundary")
    pool = np.where(~test)[0]
    n_inner = max(2, int(round(1.0 / val_fraction)))
    inner = _patient_folds(df[label_col].to_numpy()[pool], groups[pool], n_inner, seed)
    ids = df[id_col].to_numpy()
    return {"train": ids[pool[inner != 0]].tolist(), "val": ids[pool[inner == 0]].tolist(),
            "test": ids[np.where(test)[0]].tolist()}
