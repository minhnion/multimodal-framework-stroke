"""Strict settings (specs/03 E2): a setting's own cohort, store and results folder; the horizon report."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from stroke_exp import classic, config, report, runner, textbase
from stroke_exp.config import MAIN_ENCODER
from synth import make_processed, make_stores
from test_pipeline import FAST, SMALL_GRIDS, TEXT, _quiet


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(runner, "SETTINGS", FAST)
    monkeypatch.setattr(classic, "GRIDS", SMALL_GRIDS)
    monkeypatch.setattr(classic, "N_JOBS", 2)
    monkeypatch.setattr(textbase, "TFIDF", {**textbase.TFIDF, "min_df": 2})
    monkeypatch.setattr(textbase, "GRIDS", {"tfidf_lr": {"C": [1.0]}, "tfidf_tab_lr": {"C": [1.0], "tab_weight": [1.0]}})


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("settings")
    processed = make_processed(root / "processed")
    base = processed / "mimic_stroke"
    view = processed / "mimic_strict24"
    view.mkdir()
    df = pd.read_pickle(base / "cohort.pkl")
    df = df.assign(clinical_text="", has_clinical=0, hypertension=0,
                   text=["clinical: no clinical history [SEP] radiology: " + (r if h else "no radiology report")
                         for r, h in zip(df.rad_text, df.has_radiology)])
    df.to_pickle(view / "cohort.pkl")
    for f in ("feature_spec.json", "splits.json"):
        shutil.copy(base / f, view / f)
    make_stores(processed, root / "text", encoders=(MAIN_ENCODER,), variants=("both",))
    from stroke_exp.data import load_cohort
    from stroke_exp.textenc import encode_cohort, store_dir
    from synth import tiny_encoder
    tok, model = tiny_encoder()
    c = load_cohort("mimic_strict24", processed)
    enc = config.Encoder(MAIN_ENCODER, MAIN_ENCODER, config.ENCODERS["clinicalbert"].hf_id, 128)
    encode_cohort(c.df, c.ids, enc, "both", store_dir(MAIN_ENCODER, "both", "mimic_strict24", root / "text"),
                  device="cpu", tokenizer=tok, model=model, log=lambda *_: None)
    return root, processed


def _ctx(tree, setting):
    root, processed = tree
    results = root / "results" if setting == "R" else root / "results" / "settings" / setting
    return runner.Context(processed_dir=processed, results_dir=results, text_root=root / "text", setting=setting)


def test_results_folder_of_each_setting():
    assert config.results_dir_for("R") == config.RESULTS_DIR
    assert config.results_dir_for("S24") == config.RESULTS_DIR / "settings" / "S24"
    with pytest.raises(ValueError):
        config.results_dir_for("S48")


def test_a_strict_setting_uses_its_own_cohort_store_and_folder(tree):
    r, s = _ctx(tree, "R"), _ctx(tree, "S24")
    assert r.mimic.name == "mimic_stroke" and s.mimic.name == "mimic_strict24"
    assert (s.mimic.df.has_clinical == 0).all() and (r.mimic.df.has_clinical == 1).any()
    assert [f.test.tolist() for f in s.folds] == [f.test.tolist() for f in r.folds]
    for ctx in (r, s):
        runner.run_experiment(TEXT, folds=[0], device="cpu", ctx=ctx, log=_quiet, setting=ctx.setting)
    assert s.store(MAIN_ENCODER, "both", s.mimic).path.parts[-1] == "mimic_strict24"
    a = pd.read_pickle(r.pred_path(TEXT, 0)).sort_values(["split", "row"])
    b = pd.read_pickle(s.pred_path(TEXT, 0)).sort_values(["split", "row"])
    assert (a.split == "eicu").any() and not (b.split == "eicu").any()  # eICU only in setting R
    a = a[a.split != "eicu"]
    root = tree[0] / "results"
    assert s.pred_path(TEXT, 0).relative_to(root).parts[:2] == ("settings", "S24")
    assert r.pred_path(TEXT, 0).relative_to(root).parts[0] == "predictions"
    assert (a.row.to_numpy() == b.row.to_numpy()).all() and not np.allclose(a.prob, b.prob)
    with pytest.raises(ValueError):
        runner.run_experiment(TEXT, folds=[0], device="cpu", ctx=s, log=_quiet, setting="R")


def test_strict_tabular_and_text_baselines_read_the_view(tree):
    s = _ctx(tree, "S24")
    for name in ("catboost", "tfidf_lr", "catboost_flags"):
        out = runner.run_experiment(name, folds=[0], device="cpu", ctx=s, log=_quiet, setting="S24")[0]
        assert np.isfinite(out["test"]["auc"])
    prep, A = runner._tab_arrays(s, s.folds[0])
    assert prep.categorical and "hypertension" in prep.categorical
    j = prep.categorical.index("hypertension")
    assert len(np.unique(A["train"][1][:, j])) == 1  # the view's flag is constant here


def _summary(models: dict, main="mmtrans") -> dict:
    return {"setting": "x", "selection": {"main_method": main},
            "mimic": {n: {"pooled_auc": [a, a - 0.01, a + 0.01], "mean": {"auprc": a - 0.1}} for n, a in models.items()}}


def test_horizon_report(tmp_path):
    t = tmp_path / "tables"
    t.mkdir()
    (t / "summary.json").write_text(json.dumps(_summary({"catboost": 0.83, "mmtrans": 0.95, "crossattn": 0.949})))
    for st, auc in (("S6", 0.80), ("S12", 0.83), ("S24", 0.86)):
        d = tmp_path / "settings" / st / "tables"
        d.mkdir(parents=True)
        models = {"catboost": auc - 0.05, "mmtrans": auc, TEXT: auc - 0.02}
        if st == "S24":
            models["crossattn"] = auc
        (d / "summary.json").write_text(json.dumps(_summary(models)))
    text = report.write_horizons(tmp_path, log=_quiet)
    row = next(l for l in text.splitlines() if l.startswith("| Cross-attention"))
    assert row.count(" - ") == 4  # S6 and S12: AUC and AUPRC not run
    assert "0.8600 (0.8500-0.8700)" in text and (tmp_path / "figures" / "horizon.png").exists()
    with pytest.raises(FileNotFoundError):
        report.write_horizons(tmp_path / "settings", log=_quiet)


def test_strict_report_compares_against_the_main_method_of_r(tmp_path):
    from test_seeds_baselines import _write_runs
    rng = np.random.default_rng(1)
    _write_runs(tmp_path, "mmtrans", 0, quality=1.2, rng=rng)
    _write_runs(tmp_path, "crossattn", 0, quality=1.6, rng=rng)  # wins validation in this setting
    _write_runs(tmp_path, "catboost", 0, quality=0.5, rng=rng)
    text = report.write_report(tmp_path, n_boot=50, log=_quiet, with_cohort=False, setting="S24",
                               main_method="mmtrans")
    js = json.loads((tmp_path / "tables" / "summary.json").read_text())
    assert js["setting"] == "S24" and js["selection"]["main_method"] == "crossattn"
    assert js["selection"]["reference"] == "mmtrans" and "catboost" in js["comparisons_vs_main"]
    assert "strict setting at t0 + 24 h" in text and "the main method chosen in setting R" in text
    assert "Not run in this setting" in text and "Not finished" not in text
    assert "ΔAUPRC (A − B), 95% CI" in text and "pooled_auprc" in js["mimic"]["mmtrans"]
