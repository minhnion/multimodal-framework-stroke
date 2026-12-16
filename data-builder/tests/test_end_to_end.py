import json

import numpy as np
import pandas as pd
import pytest

import build as build_cli
from stroke_data import eicu, mimic
from stroke_data.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RawPaths
from stroke_data.io import Cache
from stroke_data.report import cohort_stats, to_markdown, validate
from synthetic_raw import make_eicu, make_mimic


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    make_mimic(root)
    make_eicu(root)
    return RawPaths(root)


@pytest.fixture(scope="module")
def mimic_out(raw):
    return mimic.build(raw, Cache(None))


@pytest.fixture(scope="module")
def eicu_out(raw):
    return eicu.build(raw, Cache(None))


def test_mimic_flow(mimic_out):
    df, flow = mimic_out
    assert [f["n"] for f in flow] == [5, 4, 3, 2]
    assert sorted(df.hadm_id) == [101, 201]


def test_mimic_first_icu_stay_is_used(raw):
    base = mimic.load_base_cohort(raw)
    row = base.set_index("hadm_id").loc[301]
    assert row.stay_id == 3002 and row.n_icu_stays == 2


def test_mimic_stroke_row(mimic_out):
    r = mimic_out[0].set_index("hadm_id").loc[101]
    assert r.stroke == 1 and r.stroke_subtype == "ischemic" and r.stroke_primary == 1
    assert r.age == 60 and r.gender == "M" and r.race == "WHITE"
    # comorbidities: earlier admission counts, later admission does not
    assert r.hypertension == 1 and r.diabetes == 1 and r.atrial_fibrillation == 0
    assert r.smoking_history == 0 and r.ischemic_heart_disease == 0
    assert r.ecg_af_24h == 1
    assert (r.hr_min, r.hr_max, r.hr_mean) == (80, 120, 100)
    assert (r.sbp_max, r.sbp_mean, r.dbp_max) == (175, 162.5, 90)
    assert (r.spo2_min, r.spo2_mean) == (95, 96)
    assert (r.gcs_eye_min, r.gcs_verbal_min, r.gcs_motor_min, r.gcs_motor_max) == (3, 4, 5, 6)
    assert (r.glucose_min, r.glucose_max, r.glucose_mean) == (140, 200, 170)
    assert r.troponin_t_max == pytest.approx(0.01)
    assert (r.inr_max, r.pt_max, r.platelet_min, r.hemoglobin_min) == (1.2, 13, 100, 12)
    assert r.bmi == pytest.approx(80 / 1.8 ** 2) and r.bmi_source == "icu_chart"
    assert r.pre_icu_start == pd.Timestamp("2150-01-01 08:00:00")
    assert r.cutoff == pd.Timestamp("2150-01-02 12:00:00")


def test_mimic_stroke_text(mimic_out):
    r = mimic_out[0].set_index("hadm_id").loc[101]
    assert r.has_clinical == 1 and r.has_radiology == 1
    assert r.clinical_text.startswith("chief complaint: right sided weakness, aphasia history of present illness:")
    assert "found to have" not in r.clinical_text and "mca infarct" not in r.clinical_text
    assert r.rad_n_reports == 4  # CT head, CTA neck, CT addendum, second CT head; chest film and late MR left out
    rad = r.rad_text
    assert rad.index("no hemorrhage") < rad.index("patent carotids") < rad.index("subtle hypodensity") < \
        rad.index("evolving left insular infarct")
    assert "clear lungs" not in rad and "acute left mca infarct" not in rad
    assert "[MASK] with right sided weakness" in rad
    assert "technique" not in rad and "mdct" not in rad and "954" not in rad
    assert r.text == f"clinical: {r.clinical_text} [SEP] radiology: {rad}"


def test_mimic_non_stroke_row(mimic_out):
    r = mimic_out[0].set_index("hadm_id").loc[201]
    assert r.stroke == 0 and r.stroke_subtype == "none" and r.stroke_primary == 0
    assert r.smoking_history == 1 and r.hypertension == 0
    assert r.ecg_af_24h == 0
    assert r.bmi == pytest.approx(31.5) and r.bmi_source == "omr"
    assert r.platelet_min == 150 and np.isnan(r.glucose_max) and np.isnan(r.troponin_t_max)
    assert r.race == "BLACK" and r.gender == "F"
    assert r.has_clinical == 1 and r.has_radiology == 0
    assert "treated for pneumonia" not in r.clinical_text
    assert r.text.endswith("[SEP] radiology: no radiology report")


def test_mimic_columns_and_checks(mimic_out):
    df, flow = mimic_out
    for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert c in df.columns
    failed = [c for c in validate(df, None, require_text=True) if not c["ok"]]
    assert not failed, failed


def test_eicu_flow(eicu_out):
    df, flow = eicu_out
    assert [f["n"] for f in flow] == [5, 4, 3, 2]
    assert sorted(df.hadm_id) == [1, 2]


def test_eicu_stroke_row(eicu_out):
    r = eicu_out[0].set_index("hadm_id").loc[1]
    assert r.stay_id == 11  # first unit stay
    assert r.stroke == 1 and r.stroke_subtype == "ich" and r.stroke_primary == 1  # hemorrhagic dx on 2nd unit stay
    assert r.age == 90 and r.gender == "M" and r.race == "WHITE"
    assert r.hypertension == 1 and r.atrial_fibrillation == 1 and r.ecg_af_24h == 1
    assert (r.hr_min, r.hr_max) == (80, 80)
    assert (r.sbp_max, r.sbp_mean, r.dbp_max) == (180, 170, 95)
    assert r.spo2_min == 96
    assert (r.gcs_eye_min, r.gcs_verbal_min, r.gcs_motor_min, r.gcs_motor_max) == (2, 3, 5, 6)
    assert (r.glucose_min, r.glucose_max, r.glucose_mean) == (180, 250, 215)
    assert r.troponin_t_max == pytest.approx(0.01)
    assert np.isnan(r.hemoglobin_min)
    assert (r.inr_max, r.pt_max, r.platelet_min) == (1.1, 12, 250)
    assert r.bmi == pytest.approx(70 / 1.7 ** 2)
    assert r.apache_stroke_dx == 1


def test_eicu_non_stroke_row(eicu_out):
    r = eicu_out[0].set_index("hadm_id").loc[2]
    assert r.stroke == 0  # traumatic SAH is not a stroke
    assert r.atrial_fibrillation == 1 and r.ecg_af_24h == 0  # AF entered after 24 h
    assert r.diabetes == 1
    assert r.sbp_max == 130 and r.hr_max == 100
    assert (r.gcs_eye_min, r.gcs_motor_min, r.gcs_verbal_min) == (3, 6, 5)  # nurse eye, APACHE fallback
    assert np.isnan(r.bmi)  # weight 0 is not plausible
    assert r.race == "BLACK" and r.gender == "F"
    assert r.text == "clinical: no clinical history [SEP] radiology: no radiology report"


def test_eicu_checks(eicu_out):
    df, _ = eicu_out
    failed = [c for c in validate(df, None, require_text=False) if not c["ok"]]
    assert not failed, failed


def test_report_and_cli_outputs(tmp_path, raw, mimic_out):
    # The tiny cohort is too small for 5 folds, so check the writers on a cohort
    # made of many copies of the two built rows, each copy a new patient.
    df, flow = mimic_out
    big = pd.concat([df.assign(hadm_id=df.hadm_id * 1000 + i, subject_id=df.subject_id * 1000 + i)
                     for i in range(60)], ignore_index=True)
    ok = build_cli.write_outputs(big, flow, tmp_path / "out", "test cohort", with_splits=True)
    assert ok
    out = tmp_path / "out"
    for name in ["cohort.pkl", "cohort.csv", "splits.json", "feature_spec.json", "build_report.json",
                 "build_report.md"]:
        assert (out / name).exists()
    splits = json.loads((out / "splits.json").read_text())
    assert splits["n_folds"] == 5 and set(splits["folds"]) == {"0", "1", "2", "3", "4"}
    back = pd.read_csv(out / "cohort.csv")
    assert len(back) == len(big) and set(back.fold) == {0, 1, 2, 3, 4}
    stats = json.loads((out / "build_report.json").read_text())["stats"]
    assert stats["n_rows"] == 120 and stats["n_stroke"] == 60
    md = to_markdown("x", cohort_stats(big.assign(fold=back.fold.values), flow), [])
    assert "Cohort flow" in md


def test_cli_end_to_end_eicu(tmp_path, raw):
    code = build_cli.main(["eicu", "--raw-root", str(raw.root), "--out-root", str(tmp_path), "--no-cache"])
    assert code == 0
    df = pd.read_pickle(tmp_path / "eicu_stroke" / "cohort.pkl")
    assert len(df) == 2


def test_cache_reuses_extraction(tmp_path, raw):
    cache = Cache(tmp_path / "cache")
    a, _ = mimic.build(raw, cache)
    n_files = len(list((tmp_path / "cache").iterdir()))
    b, _ = mimic.build(raw, cache)
    assert n_files == len(list((tmp_path / "cache").iterdir())) and n_files >= 4
    pd.testing.assert_frame_equal(a, b)
