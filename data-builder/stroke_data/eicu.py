"""eICU-CRD 2.0 -> external test cohort with the same 31 features.

One row per hospital stay, built from its first ICU unit stay. Offsets are in
minutes from unit admission: vital signs and GCS use [0, 1440], labs use
[-1440, 1440] like the MIMIC pre-ICU lookback. eICU has no free-text notes and
no radiology reports, so both text streams are empty and the model input is
the paper's placeholder string.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import codes
from .config import (
    COMORBIDITIES,
    EICU_AF_DX_PATTERN,
    EICU_APERIODIC_COLUMNS,
    EICU_LAB_NAMES,
    EICU_NURSE_LABELS,
    EICU_PERIODIC_COLUMNS,
    EICU_STROKE_DX_PREFIX,
    OBSERVATION_HOURS,
    PLAUSIBLE_RANGES,
    PRE_ICU_LOOKBACK_HOURS,
    RawPaths,
)
from .features import (
    aggregate_events,
    compute_bmi,
    keep_plausible,
    parse_eicu_age,
    parse_lab_value,
    race_group_eicu,
)
from .io import Cache, log, read_csv_filtered
from .mimic import finalize_columns
from .text import build_model_text

OBS_MIN = OBSERVATION_HOURS * 60
LOOKBACK_MIN = PRE_ICU_LOOKBACK_HOURS * 60

PAST_HISTORY_PATTERNS = {
    "hypertension": r"/Hypertension Requiring Treatment/",
    "atrial_fibrillation": r"atrial fibrillation",
    "diabetes": r"Insulin Dependent Diabetes/",
    "ischemic_heart_disease": r"/(?:Myocardial Infarction|Angina|Coronary Artery Bypass|Procedural Coronary Intervention)/",
}
_GCS_PATH = re.compile(r"Neurologic/GCS/(Eyes|Verbal|Motor) Score/([1-6])$")
APACHE_STROKE_DX = {
    "CVA, cerebrovascular accident/stroke",
    "Hemorrhage/hematoma, intracranial",
    "Subarachnoid hemorrhage/intracranial aneurysm",
    "Subarachnoid hemorrhage/arteriovenous malformation",
}


def _key(values) -> str:
    return str(int(pd.util.hash_pandas_object(pd.Series(sorted(values)), index=False).sum()))


def load_units(raw: RawPaths) -> pd.DataFrame:
    p = pd.read_csv(
        raw.eicu / "patient.csv.gz",
        usecols=["patientunitstayid", "patienthealthsystemstayid", "uniquepid", "gender", "age", "ethnicity",
                 "hospitalid", "apacheadmissiondx", "admissionheight", "admissionweight", "hospitaladmitoffset",
                 "unitvisitnumber", "unittype", "unitadmitsource", "hospitaldischargeyear"],
        dtype={"age": str},
    )
    return p


def first_units(units: pd.DataFrame) -> pd.DataFrame:
    """The earliest unit stay of each hospital stay (hospital admission closest before it)."""
    u = units.sort_values(["patienthealthsystemstayid", "hospitaladmitoffset", "unitvisitnumber", "patientunitstayid"],
                          ascending=[True, False, True, True])
    return u.drop_duplicates("patienthealthsystemstayid", keep="first").reset_index(drop=True)


def diagnosis_tables(dx: pd.DataFrame, unit_to_hosp: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(labels per hospital stay, comorbidity flags per hospital stay) from the diagnosis table."""
    d = dx.copy()
    d["hosp"] = d.patientunitstayid.map(unit_to_hosp)
    d = d[d.hosp.notna()]
    d["hosp"] = d.hosp.astype("int64")

    string = d.diagnosisstring.fillna("")
    from_string = np.select(
        [~string.str.startswith(EICU_STROKE_DX_PREFIX) | string.str.contains("traumatic"),
         string.str.contains("subarachnoid"),
         string.str.contains("ischemic stroke") & ~string.str.contains("hemorrhagic stroke"),
         string.str.contains("hemorrhagic stroke")],
        [None, "sah", "ischemic", "ich"],
        "unspecified",
    )
    long = d.assign(icd=d.icd9code.map(codes.split_eicu_codes)).explode("icd")
    long["version"] = long.icd.map(codes.guess_icd_version)
    long["icd_subtype"] = [codes.stroke_subtype(c, v) if v else None for c, v in zip(long.icd, long.version)]
    icd_sub = long.groupby(level=0).icd_subtype.agg(codes.pick_subtype)
    d["subtype"] = [codes.pick_subtype([a, b]) for a, b in zip(from_string, icd_sub.reindex(d.index))]
    strokes = d[d.subtype.notna()]
    g = strokes.groupby("hosp")
    labels = pd.DataFrame({
        "stroke": 1,
        "stroke_subtype": g.subtype.agg(codes.pick_subtype),
        "stroke_primary": g.diagnosispriority.agg(lambda s: int((s == "Primary").any())),
    }).reset_index()

    icd_rows = long[long.version > 0].rename(columns={"icd": "icd_code", "version": "icd_version"})
    icd_flags = codes.comorbidity_table(icd_rows[["hosp", "icd_code", "icd_version"]], "hosp") if len(icd_rows) \
        else pd.DataFrame(columns=["hosp"] + COMORBIDITIES)
    return labels, icd_flags


def past_history_flags(ph: pd.DataFrame, unit_to_hosp: pd.Series) -> pd.DataFrame:
    p = ph.assign(hosp=ph.patientunitstayid.map(unit_to_hosp)).dropna(subset=["hosp"])
    out = pd.DataFrame({"hosp": p.hosp.astype("int64")})
    for name, pattern in PAST_HISTORY_PATTERNS.items():
        out[name] = p.pasthistorypath.fillna("").str.contains(pattern, case=False, regex=True).astype(int).values
    return out.groupby("hosp").max().reset_index()


def ecg_af_flag(dx: pd.DataFrame, cohort_units: set) -> pd.DataFrame:
    """Atrial fibrillation entered on the problem list in the first 24 h of the first unit stay."""
    d = dx[dx.patientunitstayid.isin(cohort_units) & (dx.diagnosisoffset <= OBS_MIN)]
    by_string = d.diagnosisstring.fillna("").str.contains(EICU_AF_DX_PATTERN, regex=True)
    by_icd = d.icd9code.map(lambda f: any(codes.comorbidity_flags(c, codes.guess_icd_version(c))["atrial_fibrillation"]
                                          for c in codes.split_eicu_codes(f) if codes.guess_icd_version(c)))
    af_units = set(d.patientunitstayid[by_string | by_icd.astype(bool)])
    return pd.DataFrame({"patientunitstayid": sorted(cohort_units)}).assign(
        ecg_af_24h=lambda x: x.patientunitstayid.isin(af_units).astype(int))


# ------------------------------------------------------------------- events
def extract_vitals(raw: RawPaths, units: set, cache: Cache) -> pd.DataFrame:
    def build() -> pd.DataFrame:
        frames = []
        per = read_csv_filtered(
            raw.eicu / "vitalPeriodic.csv.gz", ["patientunitstayid", "observationoffset"] + list(EICU_PERIODIC_COLUMNS),
            lambda c: c[c.patientunitstayid.isin(units) & c.observationoffset.between(0, OBS_MIN)])
        frames.append(per.melt(["patientunitstayid", "observationoffset"], var_name="col", value_name="value")
                      .assign(var=lambda x: x.col.map(EICU_PERIODIC_COLUMNS)))
        ape = read_csv_filtered(
            raw.eicu / "vitalAperiodic.csv.gz",
            ["patientunitstayid", "observationoffset"] + list(EICU_APERIODIC_COLUMNS),
            lambda c: c[c.patientunitstayid.isin(units) & c.observationoffset.between(0, OBS_MIN)])
        frames.append(ape.melt(["patientunitstayid", "observationoffset"], var_name="col", value_name="value")
                      .assign(var=lambda x: x.col.map(EICU_APERIODIC_COLUMNS)))
        labels = pd.DataFrame(list(EICU_NURSE_LABELS.keys()), columns=["nursingchartcelltypevallabel",
                                                                       "nursingchartcelltypevalname"])
        labels["var"] = list(EICU_NURSE_LABELS.values())

        def keep_nurse(c: pd.DataFrame) -> pd.DataFrame:
            c = c[c.patientunitstayid.isin(units) & c.nursingchartoffset.between(0, OBS_MIN)]
            return c.merge(labels, on=["nursingchartcelltypevallabel", "nursingchartcelltypevalname"])

        nurse = read_csv_filtered(
            raw.eicu / "nurseCharting.csv.gz",
            ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel", "nursingchartcelltypevalname",
             "nursingchartvalue"],
            keep_nurse, dtype={"nursingchartvalue": str})
        frames.append(pd.DataFrame({"patientunitstayid": nurse.patientunitstayid, "var": nurse["var"],
                                    "value": pd.to_numeric(nurse.nursingchartvalue, errors="coerce")}))
        ex = read_csv_filtered(
            raw.eicu / "physicalExam.csv.gz", ["patientunitstayid", "physicalexamoffset", "physicalexampath"],
            lambda c: c[c.patientunitstayid.isin(units) & c.physicalexamoffset.between(0, OBS_MIN)
                        & c.physicalexampath.str.contains("Neurologic/GCS/", regex=False, na=False)])
        m = ex.physicalexampath.str.extract(_GCS_PATH)
        ex = ex.assign(var="gcs_" + m[0].str.lower().replace({"eyes": "eye"}), value=pd.to_numeric(m[1]))
        frames.append(ex.dropna(subset=["value"])[["patientunitstayid", "var", "value"]])
        out = pd.concat([f[["patientunitstayid", "var", "value"]] for f in frames], ignore_index=True)
        out["value"] = pd.to_numeric(out.value, errors="coerce")
        return out

    return cache.get_or_build("eicu_vitals", {"units": _key(units), "v": 2}, build)


def extract_labs(raw: RawPaths, units: set, cache: Cache) -> pd.DataFrame:
    name_to_var = {n: var for var, names in EICU_LAB_NAMES.items() for n in names}

    def build() -> pd.DataFrame:
        lab = read_csv_filtered(
            raw.eicu / "lab.csv.gz", ["patientunitstayid", "labresultoffset", "labname", "labresult", "labresulttext"],
            lambda c: c[c.patientunitstayid.isin(units) & c.labname.isin(name_to_var.keys())
                        & c.labresultoffset.between(-LOOKBACK_MIN, OBS_MIN)],
            dtype={"labresulttext": str})
        return pd.DataFrame({"patientunitstayid": lab.patientunitstayid, "var": lab.labname.map(name_to_var),
                             "value": parse_lab_value(lab.labresult, lab.labresulttext)})

    return cache.get_or_build("eicu_labs", {"units": _key(units), "v": 1}, build)


def apache_gcs(raw: RawPaths, units: set) -> pd.DataFrame:
    a = pd.read_csv(raw.eicu / "apacheApsVar.csv.gz", usecols=["patientunitstayid", "eyes", "motor", "verbal"])
    a = a[a.patientunitstayid.isin(units)]
    a = a.rename(columns={"eyes": "apache_eye", "motor": "apache_motor", "verbal": "apache_verbal"})
    for c in ["apache_eye", "apache_motor", "apache_verbal"]:
        a[c] = a[c].where(a[c] > 0)
    return a.drop_duplicates("patientunitstayid")


# -------------------------------------------------------------------- build
def build(raw: RawPaths, cache: Cache) -> Tuple[pd.DataFrame, List[Dict]]:
    flow: List[Dict] = []
    log("eICU: patients")
    all_units = load_units(raw)
    df = first_units(all_units)
    flow.append({"step": "hospital stays (first ICU unit stay of each)", "n": len(df)})
    df["age"] = parse_eicu_age(df.age)
    df = df[df.age.between(*PLAUSIBLE_RANGES["age"])].reset_index(drop=True)
    flow.append({"step": "age 18 or older", "n": len(df)})

    unit_to_hosp = all_units.set_index("patientunitstayid").patienthealthsystemstayid
    unit_to_hosp = unit_to_hosp[unit_to_hosp.isin(df.patienthealthsystemstayid)]

    log("eICU: diagnoses")
    dx = pd.read_csv(raw.eicu / "diagnosis.csv.gz",
                     usecols=["patientunitstayid", "diagnosisoffset", "diagnosisstring", "icd9code", "diagnosispriority"],
                     dtype={"icd9code": str})
    dx = dx[dx.patientunitstayid.isin(unit_to_hosp.index)]
    with_dx = set(dx.patientunitstayid.map(unit_to_hosp))
    df = df[df.patienthealthsystemstayid.isin(with_dx)].reset_index(drop=True)
    flow.append({"step": "has at least one diagnosis entry (label can be checked)", "n": len(df)})
    unit_to_hosp = unit_to_hosp[unit_to_hosp.isin(df.patienthealthsystemstayid)]
    dx = dx[dx.patientunitstayid.isin(unit_to_hosp.index)]

    labels, icd_flags = diagnosis_tables(dx, unit_to_hosp)
    df = df.merge(labels.rename(columns={"hosp": "patienthealthsystemstayid"}), on="patienthealthsystemstayid",
                  how="left")
    df["stroke"] = df.stroke.fillna(0).astype(int)
    df["stroke_primary"] = df.stroke_primary.fillna(0).astype(int)
    df["stroke_subtype"] = df.stroke_subtype.fillna("none")

    ph = pd.read_csv(raw.eicu / "pastHistory.csv.gz", usecols=["patientunitstayid", "pasthistorypath"])
    ph_flags = past_history_flags(ph[ph.patientunitstayid.isin(unit_to_hosp.index)], unit_to_hosp)
    flags = pd.concat([icd_flags, ph_flags], ignore_index=True).fillna(0).groupby("hosp").max().reset_index()
    df = df.merge(flags.rename(columns={"hosp": "patienthealthsystemstayid"}), on="patienthealthsystemstayid",
                  how="left")
    for c in COMORBIDITIES:
        df[c] = df[c].fillna(0).astype(int)

    units = set(df.patientunitstayid)
    df = df.merge(ecg_af_flag(dx, units), on="patientunitstayid", how="left")

    log("eICU: vital signs and GCS")
    vit = keep_plausible(extract_vitals(raw, units, cache))
    log("eICU: labs")
    labs = keep_plausible(extract_labs(raw, units, cache))
    agg = aggregate_events(pd.concat([vit, labs], ignore_index=True), "patientunitstayid")
    df = df.merge(agg, on="patientunitstayid", how="left")
    ap = apache_gcs(raw, units)
    df = df.merge(ap, on="patientunitstayid", how="left")
    df["gcs_eye_min"] = df.gcs_eye_min.combine_first(df.apache_eye)
    df["gcs_verbal_min"] = df.gcs_verbal_min.combine_first(df.apache_verbal)
    df["gcs_motor_min"] = df.gcs_motor_min.combine_first(df.apache_motor)

    has_vitals = df[["hr_mean", "sbp_mean", "spo2_mean"]].notna().any(axis=1)
    df = df[has_vitals].reset_index(drop=True)
    flow.append({"step": "has vital signs in the first 24 h of ICU", "n": len(df)})

    df["bmi"] = compute_bmi(df.admissionweight, df.admissionheight)
    df["bmi_source"] = np.where(df.bmi.notna(), "admission_record", "missing")
    df["race"] = race_group_eicu(df.ethnicity)
    df["gender"] = df.gender.map({"Male": "M", "Female": "F"})
    df["apache_stroke_dx"] = df.apacheadmissiondx.isin(APACHE_STROKE_DX).astype(int)

    df["clinical_text"] = ""
    df["rad_text"] = ""
    df["text"] = build_model_text("", "")
    df["has_clinical"] = 0
    df["has_radiology"] = 0
    df["has_discharge_note"] = 0
    df["rad_n_reports"] = 0
    df["rad_exams"] = ""
    df["source"] = "eicu"
    df = df.rename(columns={"uniquepid": "subject_id", "patienthealthsystemstayid": "hadm_id",
                            "patientunitstayid": "stay_id", "unittype": "first_careunit",
                            "unitadmitsource": "admission_type", "hospitaldischargeyear": "anchor_year_group"})
    out = finalize_columns(df)
    out["hospitalid"] = df.hospitalid.values
    out["apache_stroke_dx"] = df.apache_stroke_dx.values
    return out, flow
