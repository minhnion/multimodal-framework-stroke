"""MIMIC-IV 3.1 + MIMIC-IV-Note 2.2 -> one row per ICU admission, stroke vs non-stroke.

Index time T0 is the start of the first ICU stay of the hospital admission and
the cutoff is T0 + 24 h. Vital signs and GCS come from [T0, cutoff]. Labs and
neuro-imaging reports also cover the ED / ward period before the ICU, from
max(hospital arrival, T0 - 24 h). Nothing recorded after the cutoff is used,
except the discharge-summary sections that describe the admission (see text.py).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import codes
from .config import (
    CATEGORICAL_FEATURES,
    COMORBIDITIES,
    MIMIC_AF_RHYTHM_PREFIX,
    MIMIC_CHART_ITEMS,
    MIMIC_LAB_ITEMS,
    NUMERIC_FEATURES,
    OBSERVATION_HOURS,
    PRE_ICU_LOOKBACK_HOURS,
    PLAUSIBLE_RANGES,
    RawPaths,
)
from .features import (
    aggregate_events,
    compute_bmi,
    in_window,
    keep_plausible,
    parse_lab_value,
    race_group_mimic,
)
from .io import Cache, log, read_csv_filtered
from .text import (
    build_clinical_text,
    build_model_text,
    build_radiology_text,
    extract_sections,
    has_content,
    is_neuro_exam,
)

OMR_LOOKBACK_DAYS = 3 * 365


def _frame_key(df: pd.DataFrame) -> str:
    return str(int(pd.util.hash_pandas_object(df, index=False).sum()))


# ------------------------------------------------------------------- cohort
def load_base_cohort(raw: RawPaths) -> pd.DataFrame:
    icu = pd.read_csv(
        raw.mimic_icu / "icustays.csv.gz",
        usecols=["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"],
        parse_dates=["intime", "outtime"],
    )
    n_stays = icu.groupby("hadm_id").stay_id.size().rename("n_icu_stays")
    icu = icu.sort_values(["hadm_id", "intime", "stay_id"]).drop_duplicates("hadm_id", keep="first")
    adm = pd.read_csv(
        raw.mimic_hosp / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime", "edregtime", "admission_type", "race"],
        parse_dates=["admittime", "dischtime", "edregtime"],
    )
    pat = pd.read_csv(
        raw.mimic_hosp / "patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"],
    )
    df = icu.merge(adm.drop(columns="subject_id"), on="hadm_id", how="inner").merge(pat, on="subject_id", how="inner")
    df = df.merge(n_stays, left_on="hadm_id", right_index=True, how="left")
    df["age"] = df.anchor_age + (df.admittime.dt.year - df.anchor_year)
    df["t0"] = df.intime
    df["cutoff"] = df.t0 + pd.Timedelta(hours=OBSERVATION_HOURS)
    arrival = df[["edregtime", "admittime"]].min(axis=1)
    arrival = arrival.where(arrival < df.t0, df.t0)
    df["pre_icu_start"] = arrival.where(arrival > df.t0 - pd.Timedelta(hours=PRE_ICU_LOOKBACK_HOURS),
                                        df.t0 - pd.Timedelta(hours=PRE_ICU_LOOKBACK_HOURS))
    df["race"] = race_group_mimic(df.race)
    return df.reset_index(drop=True)


def load_diagnoses(raw: RawPaths) -> pd.DataFrame:
    dx = pd.read_csv(
        raw.mimic_hosp / "diagnoses_icd.csv.gz",
        dtype={"icd_code": str},
        usecols=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
    )
    dx["icd_version"] = dx.icd_version.astype(int)
    return dx


def labels_for(cohort: pd.DataFrame, dx: pd.DataFrame) -> pd.DataFrame:
    lab = codes.label_diagnoses(dx[dx.hadm_id.isin(cohort.hadm_id)], "hadm_id")
    out = cohort[["hadm_id"]].merge(lab, on="hadm_id", how="left")
    out["stroke"] = out.stroke.fillna(0).astype(int)
    out["stroke_primary"] = out.stroke_primary.fillna(0).astype(int)
    out["stroke_subtype"] = out.stroke_subtype.fillna("none")
    return out


def comorbidities_for(cohort: pd.DataFrame, dx: pd.DataFrame, raw: RawPaths, strict: bool = False) -> pd.DataFrame:
    """Flags from ICD codes of this admission and of every earlier admission of the patient.

    strict=True (the strict setting, specs/03 E2) keeps only admissions discharged by the time this
    one starts: ICD codes are assigned at discharge, so the codes of the current admission are not
    known at prediction time."""
    flags = codes.comorbidity_table(dx[dx.subject_id.isin(cohort.subject_id)], "hadm_id")
    adm = pd.read_csv(raw.mimic_hosp / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
                      parse_dates=["admittime", "dischtime"])
    flags = flags.merge(adm.rename(columns={"hadm_id": "src_hadm", "admittime": "src_time", "dischtime": "src_disch"}),
                        left_on="hadm_id", right_on="src_hadm").drop(columns="hadm_id")
    cur = cohort[["hadm_id", "subject_id", "admittime"]]
    pairs = cur.merge(flags, on="subject_id")
    if strict:
        pairs = pairs[(pairs.src_hadm != pairs.hadm_id) & (pairs.src_disch <= pairs.admittime)]
    else:
        pairs = pairs[pairs.src_time <= pairs.admittime]
    out = pairs.groupby("hadm_id")[COMORBIDITIES].max().reset_index()
    out = cur[["hadm_id"]].merge(out, on="hadm_id", how="left")
    out[COMORBIDITIES] = out[COMORBIDITIES].fillna(0).astype(int)
    return out


# ------------------------------------------------------------- chartevents
def extract_chart(raw: RawPaths, cohort: pd.DataFrame, cache: Cache) -> pd.DataFrame:
    """Chart rows of the index ICU stay in [T0, cutoff].

    Weight and height are static: the admission weight is often charted a little
    before `intime`, so for them any row of the stay up to the cutoff counts.
    """
    windows = cohort[["stay_id", "t0", "cutoff"]]
    item_ids = sorted({i for ids in MIMIC_CHART_ITEMS.values() for i in ids})
    static_ids = sorted(MIMIC_CHART_ITEMS["weight_kg"] + MIMIC_CHART_ITEMS["height_cm"]
                        + MIMIC_CHART_ITEMS["height_in"])

    def keep(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk[chunk.itemid.isin(item_ids)]
        chunk = chunk.merge(windows, on="stay_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk.charttime)
        static = chunk.itemid.isin(static_ids) & (chunk.charttime <= chunk.cutoff)
        chunk = chunk[static | in_window(chunk.charttime, chunk.t0, chunk.cutoff)]
        return chunk[["stay_id", "charttime", "itemid", "value", "valuenum"]]

    return cache.get_or_build(
        "mimic_chart",
        {"items": item_ids, "windows": _frame_key(windows), "static_any_time_before_cutoff": static_ids},
        lambda: read_csv_filtered(
            raw.mimic_icu / "chartevents.csv.gz",
            ["stay_id", "charttime", "itemid", "value", "valuenum"],
            keep,
            dtype={"value": str},
        ),
    )


def chart_events_long(chart: pd.DataFrame) -> pd.DataFrame:
    """Numeric chart items as long (stay_id, var, value), plausibility-filtered."""
    item_to_var = {i: var for var, ids in MIMIC_CHART_ITEMS.items() for i in ids
                   if var not in ("rhythm", "weight_kg", "height_cm", "height_in")}
    ev = chart[chart.itemid.isin(item_to_var.keys())]
    ev = pd.DataFrame({"stay_id": ev.stay_id, "var": ev.itemid.map(item_to_var),
                       "value": pd.to_numeric(ev.valuenum, errors="coerce")})
    return keep_plausible(ev)


def rhythm_af(chart: pd.DataFrame) -> pd.DataFrame:
    r = chart[chart.itemid.isin(MIMIC_CHART_ITEMS["rhythm"]) & chart.value.notna()]
    is_af = r.value.str.match(rf"^{MIMIC_AF_RHYTHM_PREFIX}\b") | r.value.str.contains("atrial fib", case=False)
    return pd.DataFrame({"stay_id": r.stay_id, "af": is_af.astype(int)}).groupby("stay_id").af.max() \
        .rename("ecg_af_24h").reset_index()


def chart_bmi(chart: pd.DataFrame) -> pd.DataFrame:
    w = chart[chart.itemid.isin(MIMIC_CHART_ITEMS["weight_kg"])].copy()
    w["weight"] = pd.to_numeric(w.valuenum, errors="coerce")
    w = w[w.weight.between(*PLAUSIBLE_RANGES["weight_kg"])]
    # Admission weight first, then the earliest daily weight.
    w["rank"] = (w.itemid != MIMIC_CHART_ITEMS["weight_kg"][0]).astype(int)
    w = w.sort_values(["stay_id", "rank", "charttime"]).drop_duplicates("stay_id")[["stay_id", "weight"]]
    h = chart[chart.itemid.isin(MIMIC_CHART_ITEMS["height_cm"] + MIMIC_CHART_ITEMS["height_in"])].copy()
    h["height"] = pd.to_numeric(h.valuenum, errors="coerce")
    h.loc[h.itemid.isin(MIMIC_CHART_ITEMS["height_in"]), "height"] *= 2.54
    h = h[h.height.between(*PLAUSIBLE_RANGES["height_cm"])].groupby("stay_id").height.median().reset_index()
    out = w.merge(h, on="stay_id", how="outer")
    out["bmi_chart"] = compute_bmi(out.weight, out.height)
    return out[["stay_id", "bmi_chart"]]


def omr_bmi(raw: RawPaths, cohort: pd.DataFrame) -> pd.DataFrame:
    """Latest outpatient BMI within 3 years before (or on) the admission date."""
    omr = pd.read_csv(raw.mimic_hosp / "omr.csv.gz", usecols=["subject_id", "chartdate", "result_name", "result_value"],
                      parse_dates=["chartdate"])
    omr = omr[omr.result_name.str.startswith("BMI") & omr.subject_id.isin(cohort.subject_id)]
    omr["bmi"] = pd.to_numeric(omr.result_value, errors="coerce")
    omr = omr[omr.bmi.between(*PLAUSIBLE_RANGES["bmi"])]
    cur = cohort[["hadm_id", "subject_id", "admittime"]].copy()
    cur["admit_date"] = cur.admittime.dt.normalize()
    pairs = cur.merge(omr[["subject_id", "chartdate", "bmi"]], on="subject_id")
    pairs = pairs[(pairs.chartdate <= pairs.admit_date)
                  & (pairs.chartdate >= pairs.admit_date - pd.Timedelta(days=OMR_LOOKBACK_DAYS))]
    pairs = pairs.sort_values(["hadm_id", "chartdate"]).drop_duplicates("hadm_id", keep="last")
    return pairs[["hadm_id", "bmi"]].rename(columns={"bmi": "bmi_omr"})


# --------------------------------------------------------------- labevents
def extract_labs(raw: RawPaths, cohort: pd.DataFrame, cache: Cache, keep_storetime: bool = False) -> pd.DataFrame:
    """Lab rows drawn in [pre_icu_start, cutoff] and resulted by the cutoff. keep_storetime keeps the
    result time, which the strict views need to cut at an earlier horizon."""
    windows = cohort[["hadm_id", "subject_id", "pre_icu_start", "cutoff"]]
    item_ids = sorted({i for ids in MIMIC_LAB_ITEMS.values() for i in ids})
    out_cols = ["hadm_id", "charttime", "itemid", "value", "valuenum"] + (["storetime"] if keep_storetime else [])

    def keep(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk[chunk.itemid.isin(item_ids)]
        chunk = chunk.merge(windows, on="subject_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk.charttime)
        chunk["storetime"] = pd.to_datetime(chunk.storetime)
        ok = in_window(chunk.charttime, chunk.pre_icu_start, chunk.cutoff) & (
            chunk.storetime.isna() | (chunk.storetime <= chunk.cutoff))
        return chunk.loc[ok, out_cols]

    return cache.get_or_build(
        "mimic_labs_timed" if keep_storetime else "mimic_labs",
        {"items": item_ids, "windows": _frame_key(windows)},
        lambda: read_csv_filtered(
            raw.mimic_hosp / "labevents.csv.gz",
            ["subject_id", "itemid", "charttime", "storetime", "value", "valuenum"],
            keep,
            dtype={"value": str},
        ),
    )


def lab_events_long(labs: pd.DataFrame) -> pd.DataFrame:
    item_to_var = {i: var for var, ids in MIMIC_LAB_ITEMS.items() for i in ids}
    ev = pd.DataFrame({"hadm_id": labs.hadm_id, "var": labs.itemid.map(item_to_var),
                       "value": parse_lab_value(labs.valuenum, labs.value)})
    return keep_plausible(ev)


def tabular_features(df: pd.DataFrame, chart: pd.DataFrame, labs: pd.DataFrame, omr: pd.DataFrame) -> pd.DataFrame:
    """Numeric features, ecg_af_24h and BMI of every row of df (hadm_id, stay_id) from chart and lab
    rows that are already restricted to the observation window. Shared by the cohort build and the
    strict views, so both compute features the same way."""
    vit = chart_events_long(chart).merge(df[["stay_id", "hadm_id"]], on="stay_id")[["hadm_id", "var", "value"]]
    agg = aggregate_events(pd.concat([vit, lab_events_long(labs)], ignore_index=True), "hadm_id")
    out = df[["hadm_id", "stay_id"]].merge(agg, on="hadm_id", how="left")
    out = out.merge(rhythm_af(chart), on="stay_id", how="left")
    out = out.merge(chart_bmi(chart), on="stay_id", how="left").merge(omr, on="hadm_id", how="left")
    out["bmi"] = out.bmi_chart.combine_first(out.bmi_omr)
    out["bmi_source"] = np.select([out.bmi_chart.notna(), out.bmi_omr.notna()], ["icu_chart", "omr"], "missing")
    return out.drop(columns=["stay_id", "bmi_chart", "bmi_omr"])


# -------------------------------------------------------------------- notes
def extract_discharge_sections(raw: RawPaths, cohort: pd.DataFrame, cache: Cache) -> pd.DataFrame:
    hadm_ids = set(cohort.hadm_id)

    def keep(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk[chunk.hadm_id.isin(hadm_ids)]
        rows = []
        for hadm_id, text in zip(chunk.hadm_id, chunk.text):
            s = extract_sections(text)
            rows.append({"hadm_id": hadm_id, "cc_raw": s["chief_complaint"], "hpi_raw": s["hpi"], "pmh_raw": s["pmh"]})
        return pd.DataFrame(rows, columns=["hadm_id", "cc_raw", "hpi_raw", "pmh_raw"])

    return cache.get_or_build(
        "mimic_discharge_sections",
        {"hadm": _frame_key(cohort[["hadm_id"]]), "v": 2},
        lambda: read_csv_filtered(raw.mimic_note / "discharge.csv.gz", ["hadm_id", "text"], keep, chunksize=50_000),
    )


def neuro_note_ids(raw: RawPaths) -> pd.DataFrame:
    """note_id -> exam names, for reports with at least one neuro-imaging exam.

    An addendum without its own exam name inherits the exams of its parent report.
    """
    det = pd.read_csv(raw.mimic_note / "radiology_detail.csv.gz", usecols=["note_id", "field_name", "field_value"])
    exams = det[det.field_name == "exam_name"][["note_id", "field_value"]].rename(columns={"field_value": "exam"})
    parents = det[det.field_name == "parent_note_id"][["note_id", "field_value"]].rename(
        columns={"field_value": "parent"})
    orphan = parents[~parents.note_id.isin(exams.note_id)]
    inherited = orphan.merge(exams, left_on="parent", right_on="note_id", suffixes=("", "_p"))[["note_id", "exam"]]
    exams = pd.concat([exams, inherited], ignore_index=True)
    exams["neuro"] = exams.exam.map(is_neuro_exam)
    g = exams.groupby("note_id")
    out = pd.DataFrame({"neuro": g.neuro.any(), "exam_names": g.exam.agg(lambda s: "; ".join(sorted(set(s))))})
    return out[out.neuro].reset_index()[["note_id", "exam_names"]]


def extract_radiology(raw: RawPaths, cohort: pd.DataFrame, cache: Cache) -> pd.DataFrame:
    windows = cohort[["hadm_id", "subject_id", "pre_icu_start", "cutoff"]]

    def build() -> pd.DataFrame:
        neuro = neuro_note_ids(raw)
        neuro_ids = set(neuro.note_id)
        subjects = set(windows.subject_id)

        def keep(chunk: pd.DataFrame) -> pd.DataFrame:
            chunk = chunk[chunk.note_id.isin(neuro_ids) & chunk.subject_id.isin(subjects)]
            chunk = chunk.merge(windows, on="subject_id", how="inner")
            chunk["charttime"] = pd.to_datetime(chunk.charttime)
            chunk["storetime"] = pd.to_datetime(chunk.storetime)
            ok = in_window(chunk.charttime, chunk.pre_icu_start, chunk.cutoff) & (
                chunk.storetime.isna() | (chunk.storetime <= chunk.cutoff))
            return chunk.loc[ok, ["hadm_id", "note_id", "note_type", "charttime", "storetime", "text"]]

        rad = read_csv_filtered(
            raw.mimic_note / "radiology.csv.gz",
            ["note_id", "subject_id", "note_type", "charttime", "storetime", "text"],
            keep,
            chunksize=200_000,
        )
        return rad.merge(neuro, on="note_id", how="left")

    return cache.get_or_build("mimic_radiology", {"windows": _frame_key(windows), "v": 2}, build)


def radiology_text(rad: pd.DataFrame) -> pd.DataFrame:
    if rad.empty:
        return pd.DataFrame(columns=["hadm_id", "rad_text", "rad_n_reports", "rad_exams", "rad_first_time",
                                     "rad_last_time", "rad_last_storetime"])
    rad = rad.sort_values(["hadm_id", "charttime", "note_id"])
    rows = []
    for hadm_id, g in rad.groupby("hadm_id", sort=False):
        rows.append({
            "hadm_id": hadm_id,
            "rad_text": build_radiology_text(g.text, g.exam_names),
            "rad_n_reports": len(g),
            "rad_exams": " | ".join(g.exam_names.fillna("")),
            "rad_first_time": g.charttime.min(),
            "rad_last_time": g.charttime.max(),
            "rad_last_storetime": g.storetime.max(),
        })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- build
def build(raw: RawPaths, cache: Cache) -> Tuple[pd.DataFrame, List[Dict]]:
    flow: List[Dict] = []
    log("MIMIC: base cohort")
    df = load_base_cohort(raw)
    flow.append({"step": "ICU admissions (first ICU stay of each hospital admission)", "n": len(df)})
    df = df[df.age.between(*PLAUSIBLE_RANGES["age"])].reset_index(drop=True)
    flow.append({"step": "age 18 or older", "n": len(df)})

    log("MIMIC: diagnoses, labels, comorbidities")
    dx = load_diagnoses(raw)
    df = df.merge(labels_for(df, dx), on="hadm_id", how="left")
    df = df.merge(comorbidities_for(df, dx, raw), on="hadm_id", how="left")

    log("MIMIC: chartevents")
    chart = extract_chart(raw, df, cache)
    log("MIMIC: labevents")
    labs = extract_labs(raw, df, cache)
    df = df.merge(tabular_features(df, chart, labs, omr_bmi(raw, df)), on="hadm_id", how="left")

    has_vitals = df[["hr_mean", "sbp_mean", "spo2_mean"]].notna().any(axis=1)
    df = df[has_vitals].reset_index(drop=True)
    flow.append({"step": "has vital signs in the first 24 h of ICU", "n": len(df)})

    log("MIMIC: discharge-summary sections")
    sec = extract_discharge_sections(raw, df, cache)
    df = df.merge(sec, on="hadm_id", how="left")
    df["has_discharge_note"] = df.cc_raw.notna().astype(int)
    for col in ["cc_raw", "hpi_raw", "pmh_raw"]:
        df[col] = df[col].fillna("")
    df["clinical_text"] = [build_clinical_text({"chief_complaint": a, "hpi": b, "pmh": c})
                           for a, b, c in zip(df.cc_raw, df.hpi_raw, df.pmh_raw)]
    df = df.drop(columns=["cc_raw", "hpi_raw", "pmh_raw"])

    log("MIMIC: radiology")
    df = df.merge(radiology_text(extract_radiology(raw, df, cache)), on="hadm_id", how="left")
    df["rad_text"] = df.rad_text.fillna("")
    df["rad_n_reports"] = df.rad_n_reports.fillna(0).astype(int)
    df["rad_exams"] = df.rad_exams.fillna("")
    df["has_clinical"] = df.clinical_text.map(has_content).astype(int)
    df["has_radiology"] = df.rad_text.map(has_content).astype(int)
    df = df[(df.has_clinical == 1) | (df.has_radiology == 1)].reset_index(drop=True)
    flow.append({"step": "has clinical note or neuro-imaging report (paper's alignment rule)", "n": len(df)})

    df["text"] = [build_model_text(c, r) for c, r in zip(df.clinical_text, df.rad_text)]
    df["gender"] = df.gender.where(df.gender.isin(["M", "F"]))
    df["source"] = "mimic"
    return finalize_columns(df), flow


META_COLUMNS = [
    "subject_id", "hadm_id", "stay_id", "source", "anchor_year_group", "admission_type", "first_careunit",
    "n_icu_stays", "admittime", "edregtime", "t0", "cutoff", "pre_icu_start", "dischtime",
]
LABEL_COLUMNS = ["stroke", "stroke_subtype", "stroke_primary"]
TEXT_COLUMNS = ["text", "clinical_text", "rad_text", "has_clinical", "has_radiology", "has_discharge_note",
                "rad_n_reports", "rad_exams", "rad_first_time", "rad_last_time", "rad_last_storetime"]
AUDIT_COLUMNS = ["bmi_source"]


def finalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = META_COLUMNS + LABEL_COLUMNS + NUMERIC_FEATURES + CATEGORICAL_FEATURES + TEXT_COLUMNS + AUDIT_COLUMNS
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols].copy()
