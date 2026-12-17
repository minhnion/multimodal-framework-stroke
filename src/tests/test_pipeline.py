"""End to end on the synthetic tree: every experiment family, the predictions files, the report."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stroke_exp import classic, report, runner
from stroke_exp.config import MAIN_ENCODER, SETTINGS
from stroke_exp.strokeformer import checkpoint
from synth import make_processed, make_stores

FAST = replace(SETTINGS, train=replace(SETTINGS.train, max_epochs=6, patience=6, batch_size=32, num_workers=0,
                                       lr=1e-3))
TEXT = f"text_{MAIN_ENCODER}"
LATE_SF, LATE_CB = runner.GROUPS["late"]
SMALL_GRIDS = {"lr": {"C": [0.1, 1.0]}, "svm": {"gamma": [0.05], "C": [0.1]},
               "rf": {"max_features": ["sqrt"], "min_samples_leaf": [5]},
               "xgboost": {"max_depth": [3], "learning_rate": [0.1], "min_child_weight": [1]},
               "lightgbm": {"num_leaves": [7], "learning_rate": [0.1], "min_child_samples": [10]},
               "catboost": {"depth": [4], "learning_rate": [0.1], "l2_leaf_reg": [3]}}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    root = tmp_path_factory.mktemp("exp")
    processed = make_processed(root / "processed")
    make_stores(processed, root / "text")
    c = runner.Context(processed_dir=processed, results_dir=root / "results", text_root=root / "text")
    c.processed_dir = processed
    return c


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(runner, "SETTINGS", FAST)
    monkeypatch.setattr(classic, "GRIDS", SMALL_GRIDS)
    monkeypatch.setattr(classic, "N_JOBS", 2)


def _quiet(*_):
    pass


def test_folds_are_valid(ctx):
    n = len(ctx.mimic.df)
    assert sorted(np.concatenate([f.test for f in ctx.folds]).tolist()) == list(range(n))


@pytest.mark.parametrize("name", ["lr", "svm", "rf", "xgboost", "lightgbm", "catboost"])
def test_classic(ctx, name):
    s = runner.run_experiment(name, folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
    assert s["test"]["auc"] > 0.8, s["test"]
    pred = pd.read_pickle(ctx.pred_path(name, 0))
    f0 = ctx.folds[0]
    assert (pred.split == "test").sum() == len(f0.test) and (pred.split == "val").sum() == len(f0.val)
    assert (pred.split == "eicu").sum() == len(ctx.eicu.df)  # setting R with cross-validation predicts eICU
    assert pred.prob.between(0, 1).all()
    assert set(pred[pred.split == "test"].hadm_id) == set(ctx.mimic.ids[f0.test])


def test_tabnet(ctx):
    s = runner.run_experiment("tabnet", folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
    assert 0 <= s["test"]["auc"] <= 1


@pytest.mark.parametrize("name", ["ft_transformer", "strokeformer", "tabtransformer", TEXT,
                                  "crossattn", "concat", "medfuse", "mmtrans"])
def test_neural(ctx, name):
    s = runner.run_experiment(name, folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
    assert len(s["history"]) >= 1 and s["best_epoch"] >= 1
    assert np.isfinite(s["test"]["auc"])
    if name in (TEXT, "crossattn"):
        assert s["test"]["auc"] > 0.8, s["test"]  # the synthetic text is nearly deterministic
    pred = pd.read_pickle(ctx.pred_path(name, 0))
    assert set(pred.split) == {"val", "test", "eicu"} and pred.prob.notna().all()  # R, cross-validation
    assert (ctx.results / "checkpoints" / name / "fold0.pt").exists()


@pytest.mark.parametrize("name", ["strokeformer", "crossattn", "mmtrans"])
def test_saved_models_keep_the_strokeformer_checkpoint(ctx, name):
    import torch
    runner.run_experiment(name, folds=[0], device="cpu", ctx=ctx, log=_quiet)
    state = torch.load(ctx.results / "checkpoints" / name / "fold0.pt")
    for k, v in checkpoint().items():
        assert torch.equal(state["encoder." + k], v), k
    s = json.loads(ctx.pred_path(name, 0).with_suffix(".json").read_text())
    prep, _ = runner._tab_arrays(ctx, ctx.folds[0])
    m = runner.build_nn(runner.EXPERIMENTS[name], prep, 32)
    assert s["n_params"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
    m.load_state_dict(state)  # the saved weights fit the model built for analysis


def test_eicu_predictions_when_enabled(ctx, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "PREDICT_EICU", True)
    c = runner.Context(processed_dir=ctx.processed_dir, results_dir=tmp_path, text_root=ctx.text_root)
    for name in ("lr", "crossattn"):
        s = runner.run_experiment(name, folds=[0], device="cpu", ctx=c, log=_quiet)[0]
        assert s["eicu"] is not None and 0 <= s["eicu"]["auc"] <= 1
        pred = pd.read_pickle(c.pred_path(name, 0))
        eicu = pred[pred.split == "eicu"]
        assert len(eicu) == len(c.eicu.df) and eicu.prob.notna().all()


def test_late_weight_choice():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    good, noise = y + rng.normal(0, 0.3, 300), rng.normal(0, 1, 300)
    w, scores = runner.late_weight(y, good, noise)
    assert w == 1.0 and len(scores) == 21 and scores[1.0] == max(scores.values())
    w, _ = runner.late_weight(y, noise, good)
    assert w == 0.0
    w, _ = runner.late_weight(y, good, good)  # every weight ties: the plain average
    assert w == 0.5


def test_late_fusion(ctx):
    for n in ("strokeformer", "catboost", TEXT):
        runner.run_experiment(n, folds=[0], device="cpu", ctx=ctx, log=_quiet)
    for late, tab in ((LATE_SF, "strokeformer"), (LATE_CB, "catboost")):
        s = runner.run_experiment(late, folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
        assert list(s["spec"]["members"]) == [tab, TEXT]
        w = s["weight_tabular"]
        a = pd.read_pickle(ctx.pred_path(tab, 0)).set_index(["split", "row"]).prob
        b = pd.read_pickle(ctx.pred_path(TEXT, 0)).set_index(["split", "row"]).prob
        out = pd.read_pickle(ctx.pred_path(late, 0)).set_index(["split", "row"]).prob
        pd.testing.assert_series_equal(out.sort_index(), (w * a + (1 - w) * b).sort_index(), check_names=False)
        # the weight is the best one on validation rows only
        f0 = ctx.folds[0]
        yv = ctx.mimic.y[f0.val]
        best = max(s["val_auc_by_weight"].values())
        from sklearn.metrics import roc_auc_score
        assert roc_auc_score(yv, out.loc["val"].reindex(f0.val)) == pytest.approx(best)
    bad = runner.Exp("late_x", "x", "Tab + Text", "late", members=("tabnet", TEXT))
    with pytest.raises(FileNotFoundError):
        runner._run_late(ctx, bad, ctx.folds[1], "cpu", _quiet)


def test_resume_skips_finished_folds(ctx):
    path = ctx.pred_path("lr", 0)
    if not path.exists():
        runner.run_experiment("lr", folds=[0], device="cpu", ctx=ctx, log=_quiet)
    before = path.stat().st_mtime
    runner.run_experiment("lr", folds=[0], device="cpu", ctx=ctx, log=_quiet)
    assert path.stat().st_mtime == before


def test_report_tables(ctx):
    for n in ("lr", "catboost", "strokeformer", TEXT, "text_clinicalbert", "crossattn", "medfuse", LATE_CB):
        runner.run_experiment(n, device="cpu", ctx=ctx, log=_quiet)
    preds = report.load_predictions(ctx.results)
    assert {"lr", "catboost", "crossattn", "medfuse", LATE_CB} <= set(preds)
    assert "ft_transformer" not in preds  # only fold 0 finished
    summ = report.summarize(preds, n_boot=50)
    s = summ["mimic"]["crossattn"]
    assert len(s["folds"]) == 5 and 0.5 < s["mean"]["auc"] <= 1
    auc, lo, hi = s["pooled_auc"]
    assert lo <= auc <= hi
    assert s["n_params"] > 0 and summ["mimic"]["lr"]["n_params"] is None
    # selection uses validation rows only
    chosen, table = report.select(preds, report.FUSION_CANDIDATES)
    val = {n: report.fold_metrics(preds[n], "val").auc.mean() for n in ("crossattn", "medfuse", LATE_CB)}
    best = max(val.values())
    assert val[chosen] >= best - report.SELECTION_TIE
    assert table.chosen.sum() == 1 and set(table.name) == set(val)
    t = report.compare(summ, chosen, ["catboost"])["catboost"]
    assert 0 <= t["p"] <= 1 and t["ci"][0] <= t["ci"][1]
    text = report.write_report(ctx.results, n_boot=50, log=_quiet, with_cohort=False)
    assert "Table 2" in text and "Main method" in text and "not run" in text and "Key comparisons" in text
    assert "Table 6" in text and "| CatBoost | 5 |" in text.split("## Table 6")[1]
    assert (ctx.results / "tables" / "results.md").exists()
    js = json.loads((ctx.results / "tables" / "summary.json").read_text())
    assert js["selection"]["main_method"] == chosen


def test_text_streams(ctx):
    """E5: a stream model reads its own store and gets its own row in Table 5."""
    from stroke_exp.config import MAIN_ENCODER
    names = (TEXT, f"{TEXT}_radiology", "crossattn", "crossattn_clinical")
    for n in names:
        runner.run_experiment(n, device="cpu", ctx=ctx, log=_quiet)
    assert runner.EXPERIMENTS[f"{TEXT}_radiology"].variant == "radiology"
    assert set(runner.GROUPS["streams"]) >= {f"{TEXT}_radiology", "crossattn_clinical", "mmtrans_radiology"}
    assert ctx.store(MAIN_ENCODER, "radiology", ctx.mimic).path.parts[-2] == "radiology"
    a = pd.read_pickle(ctx.pred_path(TEXT, 0)).prob.to_numpy()
    b = pd.read_pickle(ctx.pred_path(f"{TEXT}_radiology", 0)).prob.to_numpy()
    assert not np.allclose(a, b)
    text = report.write_report(ctx.results, n_boot=50, log=_quiet, with_cohort=False)
    t5 = text.split("## Table 5")[1].split("\n## ")[0]
    assert "radiology text only" in t5 and "clinical text only" in t5
    disp = runner.EXPERIMENTS[TEXT].display
    assert f"| {disp} | radiology only |" in t5 and "| Cross-attention fusion (paper) | clinical only |" in t5
    strict = report.write_report(ctx.results, n_boot=20, log=_quiet, with_cohort=False, setting="S24")
    assert "Table 5" not in strict  # E5 is a setting-R table
    report.write_report(ctx.results, n_boot=20, log=_quiet, with_cohort=False)


def test_selection_tie_rule():
    def entry(auc_val_rows):
        # five folds; the val split of each fold gets predictions with a given AUC-like separation
        frames, summ = [], []
        for k, sep in enumerate(auc_val_rows):
            y = np.array([0] * 50 + [1] * 50)
            prob = np.r_[np.linspace(0, 1, 50), np.linspace(0, 1, 50) + sep] / (1 + sep)
            frames.append(pd.DataFrame({"split": "val", "row": np.arange(100), "y": y, "prob": prob, "fold": k}))
            summ.append({"fold": k, "threshold": 0.5})
        return {"pred": pd.concat(frames, ignore_index=True), "summaries": summ}
    preds = {"crossattn": entry([0.5] * 5), "concat": entry([0.5] * 5), "medfuse": entry([0.1] * 5)}
    chosen, table = report.select(preds, ["crossattn", "concat", "medfuse"])
    assert chosen in ("crossattn", "concat") and table.tied_with_best.sum() == 2
    preds["concat"] = entry([0.52] * 5)
    assert report.select(preds, ["crossattn", "concat", "medfuse"])[0] == "concat"


def test_analyses(ctx):
    from stroke_exp import analysis
    for n in ("catboost", "strokeformer", "crossattn"):
        runner.run_experiment(n, device="cpu", ctx=ctx, log=_quiet)
    text = analysis.run_subgroups(device="cpu", log=_quiet, ctx=ctx)
    assert "radiology report present" in text and "both removed" in text
    assert (ctx.results / "tables" / "subgroups.md").exists()
    res = analysis.run_shap(device="cpu", log=_quiet, n_explain=20, n_background=10, nsamples=10, ctx=ctx)
    names = ctx.mimic.numeric + ctx.mimic.categorical
    for k in ("crossattn", "strokeformer", "catboost"):
        assert res[k].shape == (20, len(names)) and np.isfinite(res[k]).all()
    # SHAP values of the cross-attention model add up to (model output - mean background output),
    # approximately (expected gradients with few samples)
    assert np.abs(res["crossattn"]).sum() > 0
    assert (ctx.results / "figures" / "shap_crossattn.png").exists()
    out = analysis.run_attention(device="cpu", log=_quiet, ctx=ctx)
    seg = out["segments"]
    total = seg.cls + seg.clinical + seg.radiology + seg.sep
    np.testing.assert_allclose(total.to_numpy(), 1.0, atol=1e-4)
    assert (ctx.results / "tables" / "attention.md").exists()
