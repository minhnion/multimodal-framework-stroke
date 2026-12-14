"""E4 (calibration, operating points, decision curves) and E8 (subgroups) from saved predictions."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from stroke_exp import evaluation as ev
from test_seeds_baselines import _write_runs


def _calibrated(n=40000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(-2, 1.5, n)
    p = expit(z)
    y = (rng.random(n) < p).astype(int)
    return y, p


def test_calibration_measures_on_calibrated_and_shifted_scores():
    y, p = _calibrated()
    m = ev.calibration_metrics(y, p)
    assert abs(m["intercept"]) < 0.05 and abs(m["slope"] - 1) < 0.05 and m["ece"] < 0.01
    over = expit(ev._logit(p) + 1.0)  # systematic over-prediction
    m2 = ev.calibration_metrics(y, over)
    assert m2["intercept"] == pytest.approx(-1.0, abs=0.06) and m2["ece"] > 0.03
    hot = expit(2 * ev._logit(p))  # too extreme
    assert ev.calibration_slope(y, hot) == pytest.approx(0.5, abs=0.03)


def test_platt_recovers_the_map():
    y, p = _calibrated(seed=1)
    distorted = expit(0.5 + 2.0 * ev._logit(p))
    cal = ev.Platt().fit(distorted, y)
    np.testing.assert_allclose(cal(distorted), p, atol=0.02)
    assert cal.b == pytest.approx(0.5, abs=0.03)


def test_operating_point_thresholds_are_tight():
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.1).astype(int)
    p = np.round(rng.random(3000) * 0.7 + 0.3 * y, 3)  # with ties
    t = ev.threshold_for_specificity(y, p, 0.9)
    spec = lambda thr: np.mean(p[y == 0] < thr)
    assert spec(t) >= 0.9
    lower = np.unique(p)[np.unique(p) < t]
    assert len(lower) == 0 or spec(lower.max()) < 0.9  # the lowest threshold that reaches the target
    t2 = ev.threshold_for_sensitivity(y, p, 0.9)
    sens = lambda thr: np.mean(p[y == 1] >= thr)
    assert sens(t2) >= 0.9
    higher = np.unique(p)[np.unique(p) > t2]
    assert len(higher) == 0 or sens(higher.min()) < 0.9
    r = ev.rates(y, p, t2)
    assert r["sensitivity"] == pytest.approx(sens(t2)) and r["alerts_per_100"] == pytest.approx(100 * np.mean(p >= t2))


def test_net_benefit_by_hand():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    nb = ev.net_benefit(y, p, thresholds=[0.5])
    assert nb[0] == pytest.approx(1 / 10 - 1 / 10 * 0.5 / 0.5)
    assert ev.treat_all(y, [0.2])[0] == pytest.approx(0.2 - 0.8 * 0.25)


def _entry(tmp_path, seeds=(0, 1)):
    from stroke_exp import report
    rng = np.random.default_rng(0)
    for s in seeds:
        _write_runs(tmp_path, "crossattn", s, quality=1.5, rng=rng)
    _write_runs(tmp_path, "catboost", 0, quality=0.8, rng=rng)
    return report.load_predictions(tmp_path)


def test_run_table_recalibrates_from_validation_only(tmp_path):
    preds = _entry(tmp_path)
    tests, ops = ev.run_table(preds["crossattn"])
    assert len(tests) == 2 * 300 and len(ops) == 10
    for (s, k), g in tests.groupby(["seed", "fold"]):
        order = np.argsort(g.prob.to_numpy())
        assert np.all(np.diff(g.prob_recal.to_numpy()[order]) >= -1e-12)  # monotone: ranking kept
        p = preds["crossattn"]["pred"]
        val = p[(p.seed == s) & (p.fold == k) & (p.split == "val")]
        cal = ev.Platt().fit(val.prob.to_numpy(), val.y.to_numpy())
        np.testing.assert_allclose(g.prob_recal, cal(g.prob.to_numpy()))
    assert ops.spec90_specificity.between(0, 1).all()


def test_subgroup_auc_matches_direct_computation(tmp_path):
    preds = _entry(tmp_path, seeds=(0,))
    tests, _ = ev.run_table(preds["crossattn"])
    mask = np.zeros(300, dtype=bool)
    mask[::2] = True
    out = ev.subgroup_metrics(tests, {"half": mask, "all": np.ones(300, dtype=bool)}, n_boot=50)
    t = tests[mask[tests.row.to_numpy()]]
    r = out.set_index("subgroup").loc["half"]
    assert r.n == len(t) and r.auc == pytest.approx(roc_auc_score(t.y, t.prob_recal))
    assert r.auc_lo <= r.auc <= r.auc_hi


def test_run_clinical_end_to_end(tmp_path):
    _entry(tmp_path)
    rng = np.random.default_rng(0)
    n = 300
    y = (np.arange(n) % 4 == 0).astype(int)
    df = pd.DataFrame({"row": np.arange(n), "stroke": y, "age": rng.integers(20, 95, n),
                       "gender": rng.choice(["M", "F"], n), "race": rng.choice(["WHITE", "BLACK", "UNKNOWN"], n),
                       "first_careunit": rng.choice(["Neuro SICU", "MICU"], n), "has_radiology": rng.integers(0, 2, n),
                       "has_clinical": 1, "anchor_year_group": rng.choice(["2008 - 2010", "2017 - 2019"], n),
                       "stroke_subtype": np.where(y == 1, rng.choice(["ischemic", "ich", "sah"], n), "none"),
                       "stroke_primary": np.where(y == 1, rng.integers(0, 2, n), 0)})
    text = ev.run_clinical(tmp_path, n_boot=30, log=lambda *_: None, cohort=df, names=["catboost", "crossattn"])
    assert "Brier raw" in text and "Sens @ 90% spec" in text and "Subtype: ich" in text
    for f in ("tables/calibration.md", "tables/fairness.md", "figures/calibration.png",
              "figures/decision_curve.png", "figures/forest_auc.png"):
        assert (tmp_path / f).exists(), f


def test_binary_rule_has_no_raw_calibration(tmp_path):
    from test_seeds_baselines import _write_runs as w
    w(tmp_path, "flag_radiology", 0, quality=1.0)
    for f in (tmp_path / "predictions" / "flag_radiology").glob("fold*.pkl"):
        d = pd.read_pickle(f)
        d["prob"] = (d.prob > 0.5).astype(float)
        d.to_pickle(f)
    n = 300
    df = pd.DataFrame({"row": np.arange(n), "stroke": (np.arange(n) % 4 == 0).astype(int), "age": 70, "gender": "M",
                       "race": "WHITE", "has_radiology": 1, "has_clinical": 1, "stroke_subtype": "none",
                       "stroke_primary": 0})
    text = ev.run_clinical(tmp_path, n_boot=10, log=lambda *_: None, cohort=df, names=["flag_radiology"])
    row = next(l for l in text.splitlines() if l.startswith("| Neuro-imaging"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "-" and cells[2] != "-" and cells[3] == "-" and cells[4] != "-"
