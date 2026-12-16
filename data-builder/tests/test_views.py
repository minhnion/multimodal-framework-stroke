"""Strict views (specs/03 E2) and the temporal split (E7) on the synthetic raw tree."""
import json

import numpy as np
import pandas as pd
import pytest

import build as build_cli
from stroke_data import mimic, views
from stroke_data.config import COMORBIDITIES, NUMERIC_FEATURES, RawPaths
from stroke_data.io import Cache
from stroke_data.splits import temporal_split
from synthetic_raw import make_mimic


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    make_mimic(root)
    return RawPaths(root)


@pytest.fixture(scope="module")
def parts(raw):
    base, _ = mimic.build(raw, Cache(None))
    cache = Cache(None)
    dx = mimic.load_diagnoses(raw)
    return {
        "base": base,
        "chart": mimic.extract_chart(raw, base, cache),
        "labs": mimic.extract_labs(raw, base, cache, keep_storetime=True),
        "rad": mimic.extract_radiology(raw, base, cache),
        "omr": mimic.omr_bmi(raw, base),
        "strict": mimic.comorbidities_for(base, dx, raw, strict=True),
        "current": mimic.comorbidities_for(base, dx, raw),
    }


def view(parts, h):
    p = parts
    return views.build_view(p["base"], h, p["chart"], p["labs"], p["rad"], p["omr"], p["strict"])


def test_strict_comorbidities_use_only_earlier_discharged_admissions(parts):
    s = parts["strict"].set_index("hadm_id")
    c = parts["current"].set_index("hadm_id")
    assert s.loc[101, "hypertension"] == 1  # coded on an earlier admission
    assert s.loc[101, "diabetes"] == 0 and c.loc[101, "diabetes"] == 1  # coded on this admission only
    assert s.loc[101, "atrial_fibrillation"] == 0  # later admission never counts
    assert s.loc[201, "smoking_history"] == 0 and c.loc[201, "smoking_history"] == 1


def test_six_hour_view(parts):
    r = view(parts, 6).set_index("hadm_id").loc[101]
    assert r.cutoff == pd.Timestamp("2150-01-01 18:00:00")
    assert (r.hr_min, r.hr_max) == (80, 80)  # the next-morning value is past T0 + 6 h
    assert r.gcs_motor_max == 5  # the 20:00 score is past T0 + 6 h
    assert r.ecg_af_24h == 1  # AF charted exactly at T0 + 6 h: the window is closed
    assert r.platelet_min == 220  # the 100 was resulted after T0 + 6 h
    assert r.glucose_max == 200 and r.bmi == pytest.approx(80 / 1.8 ** 2)
    assert r.rad_n_reports == 3 and "evolving" not in r.rad_text and "subtle hypodensity" in r.rad_text
    assert r.hypertension == 1 and r.diabetes == 0


def test_twelve_hour_view(parts):
    r = view(parts, 12).set_index("hadm_id").loc[101]
    assert r.hr_max == 80 and r.gcs_motor_max == 6 and r.platelet_min == 100
    assert r.rad_n_reports == 4 and "evolving left insular infarct" in r.rad_text


def test_views_have_no_clinical_text_and_keep_rows(parts):
    base = parts["base"]
    for h in (6, 12, 24):
        v = view(parts, h)
        assert v.hadm_id.equals(base.hadm_id) and v.stroke.equals(base.stroke)
        assert list(v.columns) == list(base.columns)
        assert (v.has_clinical == 0).all() and (v.clinical_text == "").all()
        assert all(t.startswith("clinical: no clinical history [SEP] radiology: ") for t in v.text)
    r = view(parts, 6).set_index("hadm_id").loc[201]
    assert r.has_radiology == 0 and r.text == "clinical: no clinical history [SEP] radiology: no radiology report"


def test_24_hour_view_reproduces_the_cohort_except_comorbidities_and_clinical_text(parts):
    base, v = parts["base"], view(parts, 24)
    for c in NUMERIC_FEATURES + ["ecg_af_24h"]:
        np.testing.assert_allclose(v[c].astype(float), base[c].astype(float), equal_nan=True, err_msg=c)
    assert v.rad_text.equals(base.rad_text) and v.cutoff.equals(base.cutoff)


def test_checks_pass_and_catch_a_late_report(parts):
    built = {h: view(parts, h) for h in (6, 12, 24)}
    checks = views.view_checks(parts["base"], built, parts["current"])
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    bad = dict(built)
    bad[6] = built[6].assign(rad_last_storetime=built[6].t0 + pd.Timedelta(hours=7))
    assert not all(c["ok"] for c in views.view_checks(parts["base"], bad, parts["current"]))
    md = views.stats_markdown(views.view_stats(parts["base"], built), checks)
    assert "S6" in md and "Neuro-imaging report" in md


def test_horizon_must_be_inside_the_observation_window(parts):
    with pytest.raises(ValueError):
        view(parts, 30)


def test_temporal_split():
    rng = np.random.default_rng(0)
    n = 4000
    subject = rng.integers(0, 1500, n)
    period = np.array(["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019"])[subject % 4]
    df = pd.DataFrame({"hadm_id": np.arange(n), "subject_id": subject, "anchor_year_group": period,
                       "stroke": (rng.random(n) < 0.1).astype(int)})
    s = temporal_split(df, "hadm_id", "stroke", "subject_id", "anchor_year_group", ["2017 - 2019"], 0.125, 42)
    ids = {k: set(v) for k, v in s.items()}
    assert ids["test"] == set(df.hadm_id[df.anchor_year_group == "2017 - 2019"])
    assert ids["train"] | ids["val"] == set(df.hadm_id[df.anchor_year_group != "2017 - 2019"])
    assert not ids["train"] & ids["val"]
    sub = df.set_index("hadm_id").subject_id
    assert not set(sub[list(ids["train"])]) & set(sub[list(ids["val"])])
    assert 0.09 < len(ids["val"]) / (len(ids["train"]) + len(ids["val"])) < 0.16
    df.loc[0, "anchor_year_group"] = "2017 - 2019"  # one patient on both sides
    df.loc[df.subject_id == df.subject_id[0], "anchor_year_group"] = "2008 - 2010"
    df.loc[0, "anchor_year_group"] = "2017 - 2019"
    with pytest.raises(ValueError):
        temporal_split(df, "hadm_id", "stroke", "subject_id", "anchor_year_group", ["2017 - 2019"])


def test_views_command_writes_each_view(raw, parts, tmp_path, monkeypatch):
    base_dir = tmp_path / "mimic_stroke"
    base_dir.mkdir()
    parts["base"].assign(fold=0).to_pickle(base_dir / "cohort.pkl")
    (base_dir / "feature_spec.json").write_text(json.dumps({"id": "hadm_id"}))
    (base_dir / "splits.json").write_text(json.dumps({"folds": {}}))
    monkeypatch.setattr(build_cli, "temporal_split", lambda df, *a, **k: {"train": [101], "val": [], "test": [201]})
    code = build_cli.main(["views", "--raw-root", str(raw.root), "--out-root", str(tmp_path), "--no-cache"])
    assert code == 0
    for h in (6, 12, 24):
        d = tmp_path / f"mimic_strict{h}"
        v = pd.read_pickle(d / "cohort.pkl")
        assert list(v.hadm_id) == list(parts["base"].hadm_id) and "fold" in v
        assert (d / "splits.json").read_text() == (base_dir / "splits.json").read_text()
        assert json.loads((d / "splits_temporal.json").read_text())["folds"]["0"]["test"] == [201]
    assert (base_dir / "splits_temporal.json").exists() and (tmp_path / "strict_views_report.md").exists()
