"""E6 (modality dropout, text removed at test time, eICU from checkpoints) and E7 (temporal split)."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from stroke_exp import classic, report, runner, textbase, train
from stroke_exp.config import (CLINICAL_PLACEHOLDER, MAIN_ENCODER, MODALITY_DROPOUT, RADIOLOGY_PLACEHOLDER,
                               SETTINGS)
from stroke_exp.metrics import best_f1_threshold
from synth import make_processed, make_stores

FAST = replace(SETTINGS, train=replace(SETTINGS.train, max_epochs=3, patience=3, batch_size=32, num_workers=0,
                                       lr=1e-3))
GRIDS = {"catboost": {"depth": [4], "learning_rate": [0.1], "l2_leaf_reg": [3]},
         "lightgbm": {"num_leaves": [7], "learning_rate": [0.1], "min_child_samples": [10]},
         "lr": {"C": [1.0]}}


def _quiet(*_):
    pass


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("rob")
    processed = make_processed(root / "processed")
    make_stores(processed, root / "text", encoders=(MAIN_ENCODER,))
    return processed, root / "text", root


@pytest.fixture
def ctx(tree):
    processed, text, root = tree
    return runner.Context(processed_dir=processed, results_dir=root / "results", text_root=text)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(runner, "SETTINGS", FAST)
    monkeypatch.setattr(classic, "GRIDS", GRIDS)
    monkeypatch.setattr(classic, "N_JOBS", 2)
    monkeypatch.setattr(textbase, "TFIDF", {**textbase.TFIDF, "min_df": 2})
    monkeypatch.setattr(textbase, "SVD_DIM", 8)
    monkeypatch.setattr(textbase, "GRIDS", {"tfidf_lr": {"C": [1.0]}, "tfidf_tab_lr": {"C": [1.0], "tab_weight": [0.1, 1.0]}})


# Modality dropout -------------------------------------------------------------------------------
class _Const:
    """A store whose every row is a one-token sequence with a constant value."""

    def __init__(self, value, hidden=4):
        self.value, self.hidden = value, hidden

    def get(self, row):
        return np.full((1, self.hidden), self.value, dtype=np.float16)


def test_mixed_dataset_draws_per_epoch():
    n = 4000
    x = np.zeros((n, 1), np.float32)
    rows = np.arange(n)
    probs = list(MODALITY_DROPOUT.values())
    ds = train.MixedTextDataset(x, x.astype(np.int64), np.zeros(n), [(_Const(v), rows) for v in range(4)], probs, 7)
    first = ds.source.copy()
    np.testing.assert_allclose(np.bincount(first, minlength=4) / n, probs, atol=0.03)
    assert all(float(ds[i]["tokens"][0, 0]) == first[i] for i in range(50))  # each row reads its drawn source
    ds.set_epoch(2)
    assert (ds.source != first).mean() > 0.3  # a new draw each epoch
    ds.set_epoch(1)
    np.testing.assert_array_equal(ds.source, first)  # reproducible
    with pytest.raises(ValueError):
        train.MixedTextDataset(x, x.astype(np.int64), np.zeros(n), [(_Const(0), rows)], [0.5], 0)


def test_fit_redraws_every_epoch(monkeypatch):
    seen = []

    class Spy(train.RowDataset):
        def set_epoch(self, epoch):
            seen.append(epoch)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, 1)

        def forward(self, b):
            return self.w(b["x_num"]).squeeze(-1)

    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 1)).astype(np.float32)
    y = (x[:, 0] > 0).astype(float)
    ds = Spy(x, np.zeros((64, 1), np.int64), y)
    train.fit(Tiny(), ds, train.RowDataset(x, np.zeros((64, 1), np.int64), y), FAST.train, (1.0, 1.0), "cpu", 0, _quiet)
    assert seen == [1, 2, 3]


def test_no_text_store_is_the_both_removed_sequence(ctx):
    eicu = ctx.no_text_store(MAIN_ENCODER)
    rad = ctx.store(MAIN_ENCODER, "radiology", ctx.mimic)
    row = int(np.where(ctx.mimic.df.has_radiology.to_numpy() == 0)[0][0])
    np.testing.assert_array_equal(np.asarray(eicu.get_ids(0)), np.asarray(rad.get_ids(row)))
    store, rows = ctx.text_source(MAIN_ENCODER, "no_text", np.array([3, 5]))
    assert store is eicu and rows.tolist() == [0, 0]
    assert ctx.text_source(MAIN_ENCODER, "no_radiology", np.array([3]))[0].path.parts[-2] == "clinical"
    assert ctx.text_source(MAIN_ENCODER, "no_clinical", np.array([3]))[0].path.parts[-2] == "radiology"


def test_dropout_training_and_removal(ctx):
    s = runner.run_experiment("crossattn_mdrop", folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
    assert s["spec"]["dropout"] and s["eicu"] is not None
    with pytest.raises(FileNotFoundError):  # the trained model must exist first
        runner.run_experiment("crossattn__no_text", folds=[0], device="cpu", ctx=ctx, log=_quiet)
    runner.run_experiment("crossattn", folds=[0], device="cpu", ctx=ctx, log=_quiet)
    full = pd.read_pickle(ctx.pred_path("crossattn", 0))
    base_thr = json.loads(ctx.pred_path("crossattn", 0).with_suffix(".json").read_text())["threshold"]
    out = {}
    for c in ("no_radiology", "no_clinical", "no_text"):
        r = runner.run_experiment(f"crossattn__{c}", folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
        assert r["threshold"] == base_thr and r["eicu"] is None and r["condition"] == c
        out[c] = pd.read_pickle(ctx.pred_path(f"crossattn__{c}", 0))
        assert set(out[c].split) == {"val", "test"}
        assert np.array_equal(out[c].row.to_numpy(), full[full.split != "eicu"].row.to_numpy())
    test = lambda d: d[d.split == "test"].prob.to_numpy()
    assert not np.allclose(test(out["no_radiology"]), test(full))
    # no text on MIMIC is the eICU input: the same model gives the eICU score to a row with the same tabular data
    model = runner._load_nn(ctx, runner.EXPERIMENTS["crossattn"], ctx.folds[0], 0,
                            *_prep_and_hidden(ctx), "cpu")
    prep, A = runner._tab_arrays(ctx, ctx.folds[0], eicu=False)
    f0 = ctx.folds[0]
    st, rows = ctx.text_source(MAIN_ENCODER, "no_text", f0.test)
    p = train.predict(model, train.RowDataset(*A["test"], ctx.mimic.y[f0.test], st, rows), "cpu")
    np.testing.assert_allclose(p, test(out["no_text"]), atol=1e-6)
    # dropout model tested with text removed
    for c in ("no_text",):
        runner.run_experiment(f"crossattn_mdrop__{c}", folds=[0], device="cpu", ctx=ctx, log=_quiet)


def _prep_and_hidden(ctx):
    prep, _ = runner._tab_arrays(ctx, ctx.folds[0], eicu=False)
    return prep, ctx.store(MAIN_ENCODER, "both", ctx.mimic).hidden


def test_registry():
    assert runner.GROUPS["dropout"] == ["crossattn_mdrop", "mmtrans_mdrop", "catboost_tfidf_mdrop"]
    assert len(runner.GROUPS["removal"]) == 21 and "mmtrans_mdrop__no_text" in runner.GROUPS["removal"]
    e = runner.EXPERIMENTS["mmtrans__no_clinical"]
    assert e.family == "removal" and e.base == "mmtrans" and e.model == "mmtrans" and e.condition == "no_clinical"
    e = runner.EXPERIMENTS["catboost_tfidf__no_text"]
    assert e.family == "removal" and e.base == "catboost_tfidf" and e.condition == "no_text"
    assert "tfidf_tab_lr__no_radiology" in runner.GROUPS["removal"]
    e = runner.EXPERIMENTS["catboost_tfidf_mdrop"]
    assert e.family == "classic_text" and e.model == "catboost_tfidf" and e.dropout
    assert "catboost_tfidf_mdrop__no_clinical" in runner.GROUPS["removal"]
    assert "mmtrans_mdrop" not in report.FUSION_CANDIDATES  # never a main-method candidate


# eICU from checkpoints ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["catboost", "strokeformer", "crossattn", "catboost_tfidf", "tfidf_tab_lr"])
def test_add_eicu_equals_training_with_eicu(tree, monkeypatch, tmp_path, name):
    processed, text, _ = tree
    on = runner.Context(processed_dir=processed, results_dir=tmp_path / "on", text_root=text)
    runner.run_experiment(name, folds=[1], device="cpu", ctx=on, log=_quiet)
    monkeypatch.setattr(runner, "PREDICT_EICU", False)
    off = runner.Context(processed_dir=processed, results_dir=tmp_path / "off", text_root=text)
    runner.run_experiment(name, folds=[1], device="cpu", ctx=off, log=_quiet)
    assert not (pd.read_pickle(off.pred_path(name, 1)).split == "eicu").any()
    with pytest.raises(ValueError):  # eICU is off
        runner.add_eicu(name, folds=[1], device="cpu", ctx=off, log=_quiet)
    monkeypatch.setattr(runner, "PREDICT_EICU", True)
    s = runner.add_eicu(name, folds=[1], device="cpu", ctx=off, log=_quiet)[0]
    a = pd.read_pickle(on.pred_path(name, 1))
    b = pd.read_pickle(off.pred_path(name, 1))
    for split in ("val", "test", "eicu"):
        np.testing.assert_allclose(b[b.split == split].prob.to_numpy(), a[a.split == split].prob.to_numpy(), atol=1e-5)
    ref = json.loads(on.pred_path(name, 1).with_suffix(".json").read_text())["eicu"]
    assert s["eicu"]["auc"] == pytest.approx(ref["auc"], abs=1e-6)
    before = off.pred_path(name, 1).stat().st_mtime
    runner.add_eicu(name, folds=[1], device="cpu", ctx=off, log=_quiet)  # done already: untouched
    assert off.pred_path(name, 1).stat().st_mtime == before


def test_add_eicu_refuses_a_different_model(tree, tmp_path, monkeypatch):
    processed, text, _ = tree
    monkeypatch.setattr(runner, "PREDICT_EICU", False)
    c = runner.Context(processed_dir=processed, results_dir=tmp_path, text_root=text)
    runner.run_experiment("lr", folds=[2], device="cpu", ctx=c, log=_quiet)
    path = c.pred_path("lr", 2)
    pred = pd.read_pickle(path)
    pred.loc[pred.split == "test", "prob"] = 0.5  # not what the saved model predicts
    pred.to_pickle(path)
    monkeypatch.setattr(runner, "PREDICT_EICU", True)
    with pytest.raises(ValueError, match="differs"):
        runner.add_eicu("lr", folds=[2], device="cpu", ctx=c, log=_quiet)
    with pytest.raises(ValueError):
        runner.add_eicu("tfidf_lr", folds=[2], device="cpu", ctx=c, log=_quiet)


# Classical reference with text removed (step 5b) -------------------------------------------------
def test_condition_texts(ctx):
    df = ctx.mimic.df
    assert textbase.condition_texts(df, "full").tolist() == df.text.tolist()
    assert set(textbase.condition_texts(df, "no_text")) == set(ctx.eicu.df.text)  # one string: the eICU text
    nr = textbase.condition_texts(df, "no_radiology").to_numpy()
    assert all(t.endswith(f"radiology: {RADIOLOGY_PLACEHOLDER}") for t in nr)
    head = lambda t: t.split(" [SEP] ")[0]
    assert [head(t) for t in nr] == [head(t) for t in df.text]  # clinical part unchanged
    nc = textbase.condition_texts(df, "no_clinical").to_numpy()
    assert all(t.startswith(f"clinical: {CLINICAL_PLACEHOLDER} [SEP]") for t in nc)
    tail = lambda t: t.split(" [SEP] ")[1]
    assert [tail(t) for t in nc] == [tail(t) for t in df.text]


def test_classic_removal(tree, tmp_path):
    processed, text, _ = tree
    c = runner.Context(processed_dir=processed, results_dir=tmp_path, text_root=text)
    with pytest.raises(FileNotFoundError):  # the trained model's summary must exist first
        runner.run_experiment("catboost_tfidf__no_text", folds=[0], device="cpu", ctx=c, log=_quiet)
    runner.run_experiment("catboost_tfidf", folds=[0], device="cpu", ctx=c, log=_quiet)
    base = json.loads(c.pred_path("catboost_tfidf", 0).with_suffix(".json").read_text())
    full = pd.read_pickle(c.pred_path("catboost_tfidf", 0))
    test = lambda d: d[d.split == "test"].prob.to_numpy()
    out = {}
    for cond in ("no_radiology", "no_clinical", "no_text"):
        r = runner.run_experiment(f"catboost_tfidf__{cond}", folds=[0], device="cpu", ctx=c, log=_quiet)[0]
        assert r["threshold"] == base["threshold"] and r["eicu"] is None and r["condition"] == cond
        out[cond] = pd.read_pickle(c.pred_path(f"catboost_tfidf__{cond}", 0))
        assert set(out[cond].split) == {"val", "test"}
    assert c.ckpt_path("catboost_tfidf", 0, 0, ".pkl").exists()
    assert not np.allclose(test(out["no_text"]), test(full))
    # with no text, a test row gets the score of an eICU row with the same text: the base model's no-text input
    f0 = c.folds[0]
    pipe = runner.text_pipeline(c, runner.EXPERIMENTS["catboost_tfidf"], f0, log=_quiet)
    _, A = runner._tab_arrays(c, f0, eicu=False)
    eicu_text = pd.Series([c.eicu.df.text.iloc[0]] * len(f0.test))
    np.testing.assert_allclose(pipe.predict(eicu_text, *A["test"]), test(out["no_text"]), atol=1e-9)
    with pytest.raises(ValueError):  # one seed: the classical models are deterministic
        runner.run_experiment("catboost_tfidf__no_text", folds=[0], device="cpu", ctx=c, log=_quiet, seed=1)
    full.loc[full.split == "test", "prob"] = 0.5  # the saved predictions no longer match the refitted model
    full.to_pickle(c.pred_path("catboost_tfidf", 0))
    with pytest.raises(ValueError, match="differs"):
        runner.run_experiment("catboost_tfidf__no_clinical", folds=[0], device="cpu", ctx=c, log=_quiet, force=True)


def test_classic_dropout(tree, tmp_path, monkeypatch):
    processed, text, _ = tree
    c = runner.Context(processed_dir=processed, results_dir=tmp_path, text_root=text)
    seen = {}
    real = classic.grid_search

    def spy(kind, xtr, ytr, *a, sample_weight=None, **kw):
        seen.update(n=len(xtr), y=np.asarray(ytr), w=sample_weight)
        return real(kind, xtr, ytr, *a, sample_weight=sample_weight, **kw)
    monkeypatch.setattr(classic, "grid_search", spy)
    f0 = c.folds[0]
    s = runner.run_experiment("catboost_tfidf_mdrop", folds=[0], device="cpu", ctx=c, log=_quiet)[0]
    n = len(f0.train)
    assert seen["n"] == 4 * n  # every training row once per dropout condition
    np.testing.assert_array_equal(seen["y"], np.tile(c.mimic.y[f0.train], 4))
    assert sorted(set(np.round(seen["w"], 6))) == [0.15, 0.55] and seen["w"][:n].tolist() == [0.55] * n
    assert s["eicu"] is not None
    pipe = pd.read_pickle(c.ckpt_path("catboost_tfidf_mdrop", 0, 0, ".pkl"))["pipeline"]
    assert pipe.vec.vocabulary_ == textbase.fit_tfidf(c.mimic.df.text.iloc[f0.train]).vocabulary_  # full-text fit
    r = runner.run_experiment("catboost_tfidf_mdrop__no_text", folds=[0], device="cpu", ctx=c, log=_quiet)[0]
    assert r["threshold"] == s["threshold"]
    # a dropout model cannot be refitted from the standard recipe: its removal runs need the saved model
    c.ckpt_path("catboost_tfidf_mdrop", 0, 0, ".pkl").unlink()
    with pytest.raises(FileNotFoundError):
        runner.run_experiment("catboost_tfidf_mdrop__no_clinical", folds=[0], device="cpu", ctx=c, log=_quiet)


def test_report_e6_tables(tree, tmp_path):
    processed, text, _ = tree
    c = runner.Context(processed_dir=processed, results_dir=tmp_path, text_root=text)
    for n in ("catboost", "strokeformer", "crossattn", "crossattn_mdrop", "crossattn__no_text",
              "crossattn_mdrop__no_text", "crossattn__no_radiology", "catboost_tfidf", "catboost_tfidf__no_text",
              "catboost_tfidf_mdrop", "catboost_tfidf_mdrop__no_text"):
        runner.run_experiment(n, device="cpu", ctx=c, log=_quiet)
    out = report.write_report(tmp_path, n_boot=30, log=_quiet, with_cohort=False, main_method="crossattn")
    t5b = out.split("## Table 5b")[1].split("\n## ")[0]
    assert "| Cross-attention fusion (paper) | modality dropout |" in t5b and "| CatBoost | tabular only |" in t5b
    assert "Cross-attention fusion (paper): dropout − standard | Both removed |" in t5b
    assert "dropout, no text − CatBoost" in t5b
    assert "| CatBoost, tabular + TF-IDF SVD | standard |" in t5b
    assert "| CatBoost, tabular + TF-IDF SVD | modality dropout |" in t5b
    assert "CatBoost, tabular + TF-IDF SVD: dropout − standard | Both removed |" in t5b
    assert ("Cross-attention fusion (paper), dropout − CatBoost, tabular + TF-IDF SVD, modality dropout | Both removed |"
            in t5b)
    assert "Cross-attention fusion (paper), dropout − CatBoost, tabular + TF-IDF SVD | Both removed |" in t5b
    t6 = out.split("## Table 6")[1].split("\n## ")[0]
    for n in ("CatBoost", "Strokeformer", "Cross-attention fusion (paper), modality dropout",
              "CatBoost, tabular + TF-IDF SVD"):
        assert f"| {n} |" in t6
    assert "| **Cross-attention fusion (paper)** |" in t6
    # second threshold for rows without text: F1-optimal on the run's validation rows with no text
    preds = report.load_predictions(tmp_path)
    thr = report.no_text_thresholds(preds, "crossattn_mdrop")
    v = preds["crossattn_mdrop__no_text"]["pred"]
    v = v[(v.split == "val") & (v.fold == 2) & (v.seed == 0)]
    assert thr[(0, 2)] == pytest.approx(best_f1_threshold(v.y.to_numpy(), v.prob.to_numpy()))
    assert report.no_text_thresholds(preds, "catboost") is None  # tabular only: its one threshold
    op = t6.split("### Operating point")[1].split("\n### ")[0]
    assert "| Cross-attention fusion (paper), modality dropout |" in op and "| CatBoost |" in op
    cmp6 = t6.split("### Comparisons on eICU")[1]
    assert "| Cross-attention fusion (paper), modality dropout − CatBoost |" in cmp6
    assert "| Cross-attention fusion (paper), modality dropout − CatBoost, tabular + TF-IDF SVD |" in cmp6
    assert "| Cross-attention fusion (paper), modality dropout − Cross-attention fusion (paper) |" in cmp6
    assert ("| Cross-attention fusion (paper), modality dropout − CatBoost, tabular + TF-IDF SVD, modality dropout |"
            in cmp6)
    js = json.loads((tmp_path / "tables" / "summary.json").read_text())
    auc, lo, hi = js["eicu"]["catboost"]["ensemble_auc_ci"]
    assert lo <= auc <= hi
    assert (tmp_path / "figures" / "robustness.png").exists()  # AUC by test-time text, standard vs dropout


# Temporal split (E7) -----------------------------------------------------------------------------
def test_temporal_split_runs_and_reports(tree, tmp_path, monkeypatch):
    processed, text, _ = tree
    c = runner.Context(processed_dir=processed, results_dir=tmp_path / "temporal" / "R", text_root=text, split="temporal")
    assert len(c.folds) == 1 and not c.with_eicu
    assert set(c.mimic.df.anchor_year_group.iloc[c.folds[0].test]) == {"2017 - 2019"}
    for n in ("catboost", "strokeformer", f"text_{MAIN_ENCODER}", "crossattn", runner.GROUPS["late"][1]):
        s = runner.run_experiment(n, device="cpu", ctx=c, log=_quiet, split="temporal")
        assert len(s) == 1 and s[0]["eicu"] is None
    with pytest.raises(ValueError):  # a cross-validation context is not the temporal split
        runner.run_experiment("lr", device="cpu", ctx=c, log=_quiet)
    preds = report.load_predictions(c.results, 1)
    assert {"catboost", "crossattn"} <= set(preds) and report.load_predictions(c.results) == {}
    out = report.write_report(c.results, n_boot=30, log=_quiet, with_cohort=False, main_method="crossattn",
                              split="temporal")
    assert "temporal validation" in out and "Table 6" not in out and "Not run in this setting" in out
    # side-by-side summary: R cross-validation folder empty here, so only the temporal columns are filled
    monkeypatch.setattr(report, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(report, "results_dir_for",
                        lambda st, split="cv": tmp_path / ("temporal/" + st if split == "temporal" else "cv_" + st))
    text = report.write_temporal(log=_quiet)
    assert "| CatBoost | - |" in text and "Against the main method" in text
    assert (tmp_path / "tables" / "temporal.md").exists()
