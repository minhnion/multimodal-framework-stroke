import numpy as np
import pandas as pd
import pytest

from stroke_data import features as F
from stroke_data.splits import make_splits


def test_parse_lab_value_handles_censored_results():
    out = F.parse_lab_value(pd.Series([0.05, np.nan, np.nan, np.nan, np.nan]),
                            pd.Series(["0.05", "<0.01", "> 2000", "12.5", "HEMOLYZED"]))
    assert out.tolist()[:4] == [0.05, 0.01, 2000.0, 12.5]
    assert np.isnan(out.iloc[4])


def test_keep_plausible_drops_out_of_range_and_empty():
    ev = pd.DataFrame({"var": ["hr", "hr", "hr", "spo2", "spo2", "glucose"],
                       "value": [80, 0, 999, 101, 95, np.nan]})
    kept = F.keep_plausible(ev)
    assert kept.value.tolist() == [80, 95]


def test_aggregate_events_produces_all_columns():
    ev = pd.DataFrame({"id": [1, 1, 1, 2], "var": ["hr", "hr", "sbp", "glucose"], "value": [60, 100, 150, 200]})
    out = F.aggregate_events(ev, "id").set_index("id")
    assert out.loc[1, "hr_min"] == 60 and out.loc[1, "hr_max"] == 100 and out.loc[1, "hr_mean"] == 80
    assert out.loc[1, "sbp_max"] == 150 and np.isnan(out.loc[1, "glucose_max"])
    assert out.loc[2, "glucose_mean"] == 200 and np.isnan(out.loc[2, "hr_mean"])
    assert "troponin_t_max" in out.columns and "gcs_motor_max" in out.columns


def test_compute_bmi():
    out = F.compute_bmi(pd.Series([70.0, 70.0, 5.0]), pd.Series([175.0, 30.0, 175.0]))
    assert out.iloc[0] == pytest.approx(22.857, rel=1e-3)
    assert np.isnan(out.iloc[1]) and np.isnan(out.iloc[2])


def test_race_groups():
    r = pd.Series(["WHITE - RUSSIAN", "BLACK/AFRICAN AMERICAN", "HISPANIC/LATINO - PUERTO RICAN", "ASIAN - CHINESE",
                   "UNKNOWN", "PATIENT DECLINED TO ANSWER", "AMERICAN INDIAN/ALASKA NATIVE", None, "PORTUGUESE",
                   "SOUTH AMERICAN", "BLACK/CAPE VERDEAN"])
    assert F.race_group_mimic(r).tolist() == ["WHITE", "BLACK", "HISPANIC", "ASIAN", "UNKNOWN", "UNKNOWN", "OTHER",
                                              "UNKNOWN", "WHITE", "HISPANIC", "BLACK"]
    e = pd.Series(["Caucasian", "African American", "Other/Unknown", None, "Native American"])
    assert F.race_group_eicu(e).tolist() == ["WHITE", "BLACK", "UNKNOWN", "UNKNOWN", "OTHER"]


def test_parse_eicu_age():
    out = F.parse_eicu_age(pd.Series(["> 89", "45", "", None]))
    assert out.iloc[0] == 90 and out.iloc[1] == 45 and out.iloc[2:].isna().all()


def _toy_cohort(n_patients=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    hadm = 0
    for p in range(n_patients):
        for _ in range(rng.integers(1, 4)):
            rows.append({"hadm_id": hadm, "subject_id": p, "stroke": int(rng.random() < 0.15)})
            hadm += 1
    return pd.DataFrame(rows)


@pytest.mark.filterwarnings("error")
def test_splits_are_grouped_stratified_and_deterministic():
    df = _toy_cohort(3000)
    fold, splits = make_splits(df, "hadm_id", "stroke", "subject_id")
    assert set(fold) == {0, 1, 2, 3, 4}
    # one patient never spans two test folds
    assert (df.assign(fold=fold).groupby("subject_id").fold.nunique() == 1).all()
    rate = df.stroke.mean()
    for k, part in splits.items():
        tr, va, te = map(set, (part["train"], part["val"], part["test"]))
        assert not (tr & va or tr & te or va & te)
        assert tr | va | te == set(df.hadm_id)
        assert te == set(df.hadm_id[fold == int(k)])
        subj = df.set_index("hadm_id").subject_id
        assert not set(subj.loc[list(va)]) & set(subj.loc[list(tr)])
        assert 0.115 < len(va) / (len(va) + len(tr)) < 0.135
        lab = df.set_index("hadm_id").stroke
        assert abs(lab.loc[list(te)].mean() - rate) < 0.005
        assert abs(lab.loc[list(va)].mean() - rate) < 0.01
    fold2, splits2 = make_splits(df, "hadm_id", "stroke", "subject_id")
    assert (fold == fold2).all() and splits == splits2
