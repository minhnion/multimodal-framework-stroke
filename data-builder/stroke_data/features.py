"""Turning timestamped measurements into the per-admission tabular features."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import AGGREGATES, PLAUSIBLE_RANGES

_BOUND = re.compile(r"^\s*(?:<|>|<=|>=|less than|greater than)\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_NUMBER = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*$")


def parse_lab_value(valuenum: pd.Series, value: pd.Series) -> pd.Series:
    """valuenum, or the bound of a censored result such as '<0.01' when valuenum is empty."""
    out = pd.to_numeric(valuenum, errors="coerce")
    missing = out.isna() & value.notna()
    if missing.any():
        text = value[missing].astype(str)
        bound = text.str.extract(_BOUND)[0]
        plain = text.str.extract(_NUMBER)[0]
        out.loc[missing] = pd.to_numeric(bound.fillna(plain), errors="coerce")
    return out


def keep_plausible(events: pd.DataFrame, var_col: str = "var", value_col: str = "value") -> pd.DataFrame:
    """Drop values outside the plausible range of their variable, and empty values."""
    lo = events[var_col].map(lambda v: PLAUSIBLE_RANGES.get(v, (-np.inf, np.inf))[0])
    hi = events[var_col].map(lambda v: PLAUSIBLE_RANGES.get(v, (-np.inf, np.inf))[1])
    v = events[value_col]
    return events[v.notna() & (v >= lo) & (v <= hi)]


def in_window(times: pd.Series, start: pd.Series, end: pd.Series) -> pd.Series:
    """start <= t <= end. Works for datetimes and for eICU minute offsets."""
    return (times >= start) & (times <= end)


def aggregate_events(events: pd.DataFrame, id_col: str, var_col: str = "var", value_col: str = "value") -> pd.DataFrame:
    """Long events -> one row per id with the `<var>_<agg>` columns of AGGREGATES."""
    columns = [f"{var}_{agg}" for var, aggs in AGGREGATES.items() for agg in aggs]
    ev = events[events[var_col].isin(AGGREGATES.keys())]
    if ev.empty:
        return pd.DataFrame(columns=[id_col] + columns)
    stats = ev.groupby([id_col, var_col])[value_col].agg(["min", "max", "mean"]).unstack(var_col)
    out = pd.DataFrame(index=stats.index)
    for var, aggs in AGGREGATES.items():
        for agg in aggs:
            out[f"{var}_{agg}"] = stats[(agg, var)] if (agg, var) in stats.columns else np.nan
    return out.reset_index()


def compute_bmi(weight_kg: pd.Series, height_cm: pd.Series) -> pd.Series:
    w = weight_kg.where(weight_kg.between(*PLAUSIBLE_RANGES["weight_kg"]))
    h = height_cm.where(height_cm.between(*PLAUSIBLE_RANGES["height_cm"]))
    bmi = w / (h / 100.0) ** 2
    return bmi.where(bmi.between(*PLAUSIBLE_RANGES["bmi"]))


def race_group_mimic(race: pd.Series) -> pd.Series:
    r = race.fillna("").str.upper()
    out = pd.Series("OTHER", index=race.index)
    out[r.str.contains(r"UNKNOWN|UNABLE|DECLINED") | (r == "")] = "UNKNOWN"
    out[r.str.startswith("WHITE") | (r == "PORTUGUESE")] = "WHITE"
    out[r.str.contains("BLACK")] = "BLACK"
    out[r.str.contains(r"HISPANIC|LATINO|SOUTH AMERICAN")] = "HISPANIC"
    out[r.str.startswith("ASIAN")] = "ASIAN"
    return out


def race_group_eicu(ethnicity: pd.Series) -> pd.Series:
    mapping = {
        "Caucasian": "WHITE",
        "African American": "BLACK",
        "Hispanic": "HISPANIC",
        "Asian": "ASIAN",
        "Native American": "OTHER",
        "Other/Unknown": "UNKNOWN",
    }
    return ethnicity.map(mapping).fillna("UNKNOWN")


def parse_eicu_age(age: pd.Series) -> pd.Series:
    """'> 89' -> 90 (eICU top-codes ages above 89), '' -> NaN."""
    a = age.astype(str).str.strip()
    a = a.where(a != "> 89", "90")
    return pd.to_numeric(a, errors="coerce")
