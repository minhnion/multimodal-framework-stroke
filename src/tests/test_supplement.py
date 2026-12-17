"""Supplement material (specs/03, "Supplement material"): predictors MIMIC-IV vs eICU, flow diagram,
analysis sets, eICU heterogeneity across hospitals, hyperparameters and compute."""

import json
from dataclasses import replace

import numpy as np
import pytest

from stroke_exp import classic, runner, supplement, textbase
from stroke_exp.config import MAIN_ENCODER, SETTINGS
from synth import make_processed, make_stores

FAST = replace(SETTINGS, train=replace(SETTINGS.train, max_epochs=2, patience=2, batch_size=32, num_workers=0,
                                       lr=1e-3))


def _quiet(*_):
    pass


def test_smd():
    a, b = np.array([0.0, 2.0]), np.array([1.0, 3.0])  # means 1 and 2, sd sqrt(2) each: SMD of a against b
    assert supplement.smd(a, b) == pytest.approx(-1 / np.sqrt(2))
    assert supplement.smd_proportion(0.5, 0.5) == 0
    assert supplement.smd_proportion(0.2, 0.4) == pytest.approx(-0.2 / np.sqrt((0.16 + 0.24) / 2))


def test_random_effects_pools_like_inverse_variance_without_heterogeneity():
    est, var = np.array([1.0, 1.0, 1.0]), np.array([0.1, 0.2, 0.4])
    r = supplement.random_effects(est, var)
    assert r["estimate"] == pytest.approx(1.0) and r["tau2"] == 0 and r["i2"] == 0
    assert r["se"] == pytest.approx(np.sqrt(1 / np.sum(1 / var)))
    r2 = supplement.random_effects(np.array([0.0, 1.0, 2.0, 3.0]), np.full(4, 0.01))
    assert r2["tau2"] > 0 and r2["i2"] > 0.9
    assert r2["pi"][0] < r2["ci"][0] and r2["pi"][1] > r2["ci"][1]  # prediction interval is wider


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    root = tmp_path_factory.mktemp("supp")
    processed = make_processed(root / "processed")
    for name, flow in (("mimic_stroke", [("ICU admissions", 500), ("has text", 400)]),
                       ("eicu_stroke", [("hospital stays", 150), ("has vitals", 120)])):
        (processed / name / "build_report.json").write_text(
            json.dumps({"stats": {"flow": [{"step": s, "n": n} for s, n in flow]}}))
    make_stores(processed, root / "text", encoders=(MAIN_ENCODER,))
    c = runner.Context(processed_dir=processed, results_dir=root / "results", text_root=root / "text")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner, "SETTINGS", FAST)
        mp.setattr(classic, "GRIDS", {"catboost": {"depth": [4], "learning_rate": [0.1], "l2_leaf_reg": [3, 10]}})
        mp.setattr(classic, "N_JOBS", 2)
        mp.setattr(textbase, "TFIDF", {**textbase.TFIDF, "min_df": 2})
        mp.setattr(textbase, "SVD_DIM", 8)
        for n in ("catboost", "strokeformer", "mmtrans_mdrop", "catboost_tfidf_mdrop"):
            runner.run_experiment(n, device="cpu", ctx=c, log=_quiet)
    assert c.processed_dir == processed
    return c


def test_predictors(ctx):
    t = supplement.run_predictors(ctx=ctx, log=_quiet)
    md = (ctx.results / "tables" / "predictors.md").read_text()
    for f in ctx.mimic.numeric + ctx.mimic.categorical:
        assert f"| {f}" in md
    assert "SMD" in md
    row = t[t.feature == "age"].iloc[0]
    a, b = ctx.eicu.df.age.dropna().to_numpy(), ctx.mimic.df.age.dropna().to_numpy()
    assert row.smd == pytest.approx(supplement.smd(a, b))


def test_flow_and_sets(ctx):
    supplement.run_flow(ctx=ctx, log=_quiet)
    assert (ctx.results / "figures" / "flow.png").exists()
    sets = supplement.run_sets(ctx=ctx, log=_quiet)
    f0 = ctx.folds[0]
    r = sets[(sets.analysis == "CV fold 0") & (sets.part == "test")].iloc[0]
    assert r.n == len(f0.test) and r.stroke == int(ctx.mimic.y[f0.test].sum())
    assert (sets.analysis == "Temporal split").any() and (sets.analysis == "eICU external").any()


def test_sites(ctx):
    out = supplement.run_sites(ctx=ctx, log=_quiet, min_class=3)
    assert set(out["pooled"]) == {"catboost", "strokeformer", "mmtrans_mdrop", "catboost_tfidf_mdrop"}
    per = out["per_site"]
    df = ctx.eicu.df
    for h, g in per[per.model == "catboost"].groupby("hospital"):
        y = df.stroke[df.hospitalid == h]
        assert g.n.iloc[0] == len(y) and (y == 1).sum() >= 3 and (y == 0).sum() >= 3
    md = (ctx.results / "tables" / "eicu_sites.md").read_text()
    assert "I²" in md and "prediction interval" in md
    assert (ctx.results / "figures" / "eicu_sites.png").exists()


def test_hyperparameters(ctx):
    supplement.run_hyper(ctx=ctx, log=_quiet)
    md = (ctx.results / "tables" / "hyperparameters.md").read_text()
    assert "l2_leaf_reg" in md and "best epoch" in md.lower() and "Training time" in md
