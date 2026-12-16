"""Cohort loading, cross-validation folds and per-fold tabular preprocessing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR


@dataclass
class Cohort:
    """A built cohort plus its column roles (from feature_spec.json)."""
    name: str
    df: pd.DataFrame
    numeric: list[str]
    categorical: list[str]
    id_col: str = "hadm_id"
    group_col: str = "subject_id"
    label_col: str = "stroke"

    @property
    def y(self) -> np.ndarray:
        return self.df[self.label_col].to_numpy(dtype=np.int64)

    @property
    def ids(self) -> np.ndarray:
        return self.df[self.id_col].to_numpy()

    @property
    def groups(self) -> np.ndarray:
        return self.df[self.group_col].to_numpy()


def load_cohort(name: str, processed_dir: Path = PROCESSED_DIR) -> Cohort:
    """name: 'mimic_stroke' or 'eicu_stroke'."""
    d = Path(processed_dir) / name
    spec = json.loads((d / "feature_spec.json").read_text())
    df = pd.read_pickle(d / "cohort.pkl").reset_index(drop=True)
    if df[spec["id"]].duplicated().any():
        raise ValueError(f"{name}: duplicated {spec['id']}")
    return Cohort(name, df, spec["numeric"], spec["categorical"], spec["id"], spec["group"], spec["label"])


@dataclass
class Fold:
    k: int
    train: np.ndarray  # row positions in the cohort frame
    val: np.ndarray
    test: np.ndarray


def load_folds(cohort: Cohort, processed_dir: Path = PROCESSED_DIR) -> list[Fold]:
    splits = json.loads((Path(processed_dir) / cohort.name / "splits.json").read_text())
    pos = pd.Series(np.arange(len(cohort.df)), index=cohort.df[cohort.id_col])
    folds = []
    for k in sorted(splits["folds"], key=int):
        parts = {p: pos.loc[splits["folds"][k][p]].to_numpy() for p in ("train", "val", "test")}
        folds.append(Fold(int(k), parts["train"], parts["val"], parts["test"]))
    check_folds(cohort, folds)
    return folds


def load_temporal_split(cohort: Cohort, processed_dir: Path = PROCESSED_DIR) -> Fold:
    """The temporal split of specs/03 E7 (splits_temporal.json, written by `build.py views`): train
    and validation rows from the earlier anchor-year groups, test rows from the last one."""
    splits = json.loads((Path(processed_dir) / cohort.name / "splits_temporal.json").read_text())
    if splits.get("kind") != "temporal" or list(splits["folds"]) != ["0"]:
        raise ValueError("not a temporal split file")
    pos = pd.Series(np.arange(len(cohort.df)), index=cohort.df[cohort.id_col])
    part = splits["folds"]["0"]
    fold = Fold(0, *(pos.loc[part[p]].to_numpy() for p in ("train", "val", "test")))
    check_temporal(cohort, fold, splits["test_periods"])
    return fold


def check_temporal(cohort: Cohort, fold: Fold, test_periods: list[str]) -> None:
    """Disjoint parts covering every row, the test part is exactly the test periods, no patient in
    two parts."""
    n = len(cohort.df)
    parts = [set(fold.train), set(fold.val), set(fold.test)]
    if sum(map(len, parts)) != n or len(set().union(*parts)) != n:
        raise ValueError("temporal split: parts overlap or miss rows")
    in_test = cohort.df["anchor_year_group"].isin(test_periods).to_numpy()
    if set(np.where(in_test)[0]) != parts[2]:
        raise ValueError("temporal split: the test part is not the test periods")
    g = cohort.groups
    pg = [set(g[fold.train]), set(g[fold.val]), set(g[fold.test])]
    if pg[0] & pg[1] or pg[0] & pg[2] or pg[1] & pg[2]:
        raise ValueError("temporal split: a patient is in two parts")


def check_folds(cohort: Cohort, folds: list[Fold]) -> None:
    """Disjoint parts, every row tested once, no patient in two parts of one fold."""
    n = len(cohort.df)
    tested = np.concatenate([f.test for f in folds])
    if len(tested) != n or len(np.unique(tested)) != n:
        raise ValueError("test folds must cover every row exactly once")
    g = cohort.groups
    for f in folds:
        parts = [set(f.train), set(f.val), set(f.test)]
        if sum(map(len, parts)) != n or len(set().union(*parts)) != n:
            raise ValueError(f"fold {f.k}: parts overlap or miss rows")
        pg = [set(g[f.train]), set(g[f.val]), set(g[f.test])]
        if pg[0] & pg[1] or pg[0] & pg[2] or pg[1] & pg[2]:
            raise ValueError(f"fold {f.k}: a patient is in two parts")


class TabularPreprocessor:
    """Paper section 4.2: numeric -> training median imputation + z-score; categorical -> training
    mode imputation + ordinal codes. Fitted on the training rows of a fold only. Categories unseen in
    training map to the training mode."""

    def __init__(self, numeric: list[str], categorical: list[str]):
        self.numeric = list(numeric)
        self.categorical = list(categorical)

    @staticmethod
    def _cat_values(s: pd.Series) -> pd.Series:
        # Flags are stored as floats (1.0 / 0.0 / NaN); keep one canonical string per value.
        def norm(v):
            if pd.isna(v):
                return np.nan
            if isinstance(v, (float, np.floating)) and float(v).is_integer():
                return str(int(v))
            return str(v)
        return s.map(norm)

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        num = df[self.numeric].astype(float)
        self.medians_ = num.median()
        if self.medians_.isna().any():
            raise ValueError(f"numeric features all missing in training: {list(self.medians_[self.medians_.isna()].index)}")
        filled = num.fillna(self.medians_)
        self.means_ = filled.mean()
        self.stds_ = filled.std(ddof=0).replace(0, 1.0)
        self.modes_, self.categories_ = {}, {}
        for c in self.categorical:
            v = self._cat_values(df[c])
            if v.notna().sum() == 0:
                raise ValueError(f"categorical feature {c} all missing in training")
            self.modes_[c] = v.mode().sort_values().iloc[0]
            self.categories_[c] = sorted(v.dropna().unique().tolist())
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.categories_[c]) for c in self.categorical]

    def transform_numeric(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.numeric].astype(float).fillna(self.medians_)
        return ((num - self.means_) / self.stds_).to_numpy(dtype=np.float32)

    def transform_categorical(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), len(self.categorical)), dtype=np.int64)
        for j, c in enumerate(self.categorical):
            v = self._cat_values(df[c]).fillna(self.modes_[c])
            index = {cat: i for i, cat in enumerate(self.categories_[c])}
            out[:, j] = v.map(index).fillna(index[self.modes_[c]]).to_numpy(dtype=np.int64)
        return out

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.transform_numeric(df), self.transform_categorical(df)

    def one_hot(self, x_num: np.ndarray, x_cat: np.ndarray) -> np.ndarray:
        """Design matrix for linear models: z-scored numerics + one-hot categoricals (binary flags
        keep one column)."""
        cols = [x_num]
        for j, card in enumerate(self.cardinalities):
            eye = np.eye(card, dtype=np.float32)[x_cat[:, j]]
            cols.append(eye[:, 1:] if card == 2 else eye)
        return np.concatenate(cols, axis=1)

    def one_hot_names(self) -> list[str]:
        names = list(self.numeric)
        for c in self.categorical:
            cats = self.categories_[c]
            names += [f"{c}={v}" for v in (cats[1:] if len(cats) == 2 else cats)]
        return names


def class_weights(y: np.ndarray) -> tuple[float, float]:
    """Paper eq. 20: alpha_pos = N / (2 N_pos), alpha_neg = N / (2 N_neg)."""
    y = np.asarray(y)
    n, n_pos = len(y), int(y.sum())
    if n_pos == 0 or n_pos == n:
        raise ValueError("both classes are needed")
    return n / (2 * n_pos), n / (2 * (n - n_pos))
