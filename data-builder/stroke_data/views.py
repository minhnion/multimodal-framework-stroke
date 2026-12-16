"""Strict views of the MIMIC-IV cohort (specs/03-paper-experiments.md, E2) and the temporal split (E7).

A view keeps the rows, row order and folds of the built cohort and recomputes only what a model
could know at T0 + h, for h in STRICT_HORIZONS:
- comorbidity flags from admissions discharged before this one (ICD codes are assigned at discharge);
- vital signs and GCS from [T0, T0 + h], labs drawn in [pre_icu_start, T0 + h] and resulted by T0 + h;
- neuro-imaging reports performed in [pre_icu_start, T0 + h] and stored by T0 + h;
- no clinical text: the clinical stream comes from the discharge summary, written after the stay.

The rows themselves are the ones of the cohort, which was selected with the discharge note; the
views do not change who is in the study, only what is known about each row.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from . import mimic
from .config import CATEGORICAL_FEATURES, COMORBIDITIES, NUMERIC_FEATURES, OBSERVATION_HOURS, STRICT_HORIZONS
from .text import build_model_text, has_content


def _end(df: pd.DataFrame, h: int) -> pd.Series:
    return df.t0 + pd.Timedelta(hours=h)


def chart_until(chart: pd.DataFrame, cohort: pd.DataFrame, h: int) -> pd.DataFrame:
    """Chart rows (extracted for [T0, T0 + 24 h], static items up to T0 + 24 h) cut at T0 + h."""
    end = pd.Series(_end(cohort, h).to_numpy(), index=cohort.stay_id.to_numpy())
    return chart[chart.charttime <= chart.stay_id.map(end)]


def timed_until(rows: pd.DataFrame, cohort: pd.DataFrame, h: int) -> pd.DataFrame:
    """Lab or report rows (with charttime and storetime) done and stored by T0 + h."""
    end = rows.hadm_id.map(pd.Series(_end(cohort, h).to_numpy(), index=cohort.hadm_id.to_numpy()))
    return rows[(rows.charttime <= end) & (rows.storetime.isna() | (rows.storetime <= end))]


def build_view(base: pd.DataFrame, h: int, chart: pd.DataFrame, labs: pd.DataFrame, rad: pd.DataFrame,
               omr: pd.DataFrame, comorbid: pd.DataFrame) -> pd.DataFrame:
    """The strict view at horizon h. base: the built cohort; chart, labs (with storetime) and rad:
    rows extracted over the 24 h window of base; omr: BMI before admission; comorbid: strict flags."""
    if not 0 < h <= OBSERVATION_HOURS:
        raise ValueError(f"horizon must be in (0, {OBSERVATION_HOURS}] hours")
    df = base.copy()
    df["cutoff"] = _end(df, h)
    tab = mimic.tabular_features(df, chart_until(chart, df, h), timed_until(labs, df, h), omr)
    num = [c for c in NUMERIC_FEATURES if c not in ("age",)] + ["ecg_af_24h", "bmi_source"]
    df = df.drop(columns=num).merge(tab[["hadm_id"] + num], on="hadm_id", how="left")
    df = df.drop(columns=COMORBIDITIES).merge(comorbid, on="hadm_id", how="left")
    df[COMORBIDITIES] = df[COMORBIDITIES].fillna(0).astype(int)
    radv = mimic.radiology_text(timed_until(rad, df, h))
    rad_cols = ["rad_text", "rad_n_reports", "rad_exams", "rad_first_time", "rad_last_time", "rad_last_storetime"]
    df = df.drop(columns=rad_cols).merge(radv, on="hadm_id", how="left")
    df["rad_text"] = df.rad_text.fillna("")
    df["rad_n_reports"] = df.rad_n_reports.fillna(0).astype(int)
    df["rad_exams"] = df.rad_exams.fillna("")
    df["clinical_text"] = ""
    df["has_clinical"] = 0
    df["has_radiology"] = df.rad_text.map(has_content).astype(int)
    df["text"] = [build_model_text("", r) for r in df.rad_text]
    df["source"] = f"mimic_strict{h}"
    if not df.hadm_id.equals(base.hadm_id):
        raise AssertionError("a view must keep the rows and row order of the cohort")
    return df[base.columns]


def view_checks(base: pd.DataFrame, views: Dict[int, pd.DataFrame], base_comorbid: pd.DataFrame) -> List[Dict]:
    """Checks on the views, as rows {check, ok, detail} like stroke_data.report.validate."""
    out = []

    def add(name, ok, detail=""):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    for h, v in views.items():
        add(f"S{h}: same rows and order as the cohort", v.hadm_id.equals(base.hadm_id))
        add(f"S{h}: labels unchanged", v.stroke.equals(base.stroke))
        add(f"S{h}: no clinical text", (v.has_clinical == 0).all() and (v.clinical_text == "").all())
        flags = v[COMORBIDITIES].to_numpy() <= base[COMORBIDITIES].to_numpy()
        add(f"S{h}: strict comorbidities never exceed the cohort's", flags.all())
        late = v.rad_last_storetime.notna() & (v.rad_last_storetime > v.t0 + pd.Timedelta(hours=h))
        add(f"S{h}: no report stored after T0 + h", not late.any(), f"{int(late.sum())} rows")
    hs = sorted(views)
    for a, b in zip(hs, hs[1:]):
        more = (views[a].rad_n_reports.to_numpy() <= views[b].rad_n_reports.to_numpy()).all()
        add(f"S{a} has no more reports than S{b}", more)
    if OBSERVATION_HOURS in views:
        v = views[OBSERVATION_HOURS]
        same = [c for c in NUMERIC_FEATURES + ["ecg_af_24h"]
                if not np.allclose(v[c].astype(float), base[c].astype(float), equal_nan=True)]
        add(f"S{OBSERVATION_HOURS}: tabular features equal the cohort's (same window)", not same, f"differ: {same}")
        add(f"S{OBSERVATION_HOURS}: radiology text equals the cohort's (same window)", v.rad_text.equals(base.rad_text))
        cur = base_comorbid.set_index("hadm_id").loc[base.hadm_id, COMORBIDITIES].to_numpy()
        add("cohort comorbidities recomputed from raw match the cohort", (cur == base[COMORBIDITIES].to_numpy()).all())
    return out


def view_stats(base: pd.DataFrame, views: Dict[int, pd.DataFrame]) -> Dict:
    stroke = base.stroke == 1
    rows = {"R": base, **{f"S{h}": v for h, v in sorted(views.items())}}
    out = {}
    for name, v in rows.items():
        out[name] = {
            "radiology_pct": 100 * v.has_radiology.mean(),
            "radiology_pct_stroke": 100 * v.has_radiology[stroke].mean(),
            "radiology_pct_nonstroke": 100 * v.has_radiology[~stroke].mean(),
            "clinical_pct": 100 * v.has_clinical.mean(),
            "reports_mean": float(v.rad_n_reports.mean()),
            **{f"{c}_pct": 100 * v[c].mean() for c in COMORBIDITIES},
            "missing_pct": {c: 100 * v[c].isna().mean() for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES},
        }
    return out


def stats_markdown(stats: Dict, checks: List[Dict]) -> str:
    names = list(stats)
    lines = ["# Strict views (specs/03, E2)\n", "## Checks\n", "| Check | OK | Detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {'yes' if c['ok'] else '**no**'} | {c['detail'] if not c['ok'] else ''} |"
              for c in checks]
    lines += ["", "## What each setting knows\n", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label in (("radiology_pct", "Neuro-imaging report, % of rows"),
                       ("radiology_pct_stroke", "  among strokes"), ("radiology_pct_nonstroke", "  among non-strokes"),
                       ("clinical_pct", "Clinical text, % of rows"), ("reports_mean", "Reports per row (mean)")):
        lines.append(f"| {label} | " + " | ".join(f"{stats[n][key]:.2f}" for n in names) + " |")
    for c in COMORBIDITIES:
        lines.append(f"| {c}, % | " + " | ".join(f"{stats[n][c + '_pct']:.1f}" for n in names) + " |")
    lines += ["", "Missing values, % of rows:\n", "| Feature | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        lines.append(f"| {c} | " + " | ".join(f"{stats[n]['missing_pct'][c]:.1f}" for n in names) + " |")
    return "\n".join(lines) + "\n"


__all__ = ["STRICT_HORIZONS", "build_view", "chart_until", "timed_until", "view_checks", "view_stats",
           "stats_markdown"]
