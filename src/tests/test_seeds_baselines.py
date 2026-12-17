"""Seeds (E3), the classical text baselines (E1) and the seed-aware report."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from stroke_exp import report, runner, textbase
from stroke_exp.metrics import delong_test
from test_pipeline import FAST, SMALL_GRIDS, TEXT, _quiet, ctx  # noqa: F401  (shared fixture)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    from stroke_exp import classic
    monkeypatch.setattr(runner, "SETTINGS", FAST)
    monkeypatch.setattr(classic, "GRIDS", SMALL_GRIDS)
    monkeypatch.setattr(classic, "N_JOBS", 2)
    monkeypatch.setattr(textbase, "TFIDF", {**textbase.TFIDF, "min_df": 2})
    monkeypatch.setattr(textbase, "SVD_DIM", 8)
    monkeypatch.setattr(textbase, "GRIDS", {"tfidf_lr": {"C": [1.0, 4.0]},
                                            "tfidf_tab_lr": {"C": [1.0], "tab_weight": [0.1, 1.0]}})


# Seeds ---------------------------------------------------------------------------------------------
def test_seed_paths_and_random_seed(ctx):
    f0 = ctx.folds[0]
    assert runner.seed_dir(0) == "" and runner.seed_dir(2) == "seed2"
    assert ctx.pred_path("x", 1, 0) == ctx.results / "predictions" / "x" / "fold1.pkl"
    assert ctx.pred_path("x", 1, 2) == ctx.results / "predictions" / "x" / "seed2" / "fold1.pkl"
    assert runner.run_seed(f0, 0) == runner.SEED + f0.k  # seed 0 keeps the original random seed
    assert runner.run_seed(f0, 1) != runner.run_seed(f0, 0)
    with pytest.raises(ValueError):
        runner.seed_dir(-1)


def test_seed_run_is_separate_and_different(ctx):
    s0 = runner.run_experiment("strokeformer", folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
    s1 = runner.run_experiment("strokeformer", folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=1)[0]
    assert s0.get("seed", 0) == 0 and s1["seed"] == 1
    p0 = pd.read_pickle(ctx.pred_path("strokeformer", 0, 0))
    p1 = pd.read_pickle(ctx.pred_path("strokeformer", 0, 1))
    assert (p0.row.to_numpy() == p1.row.to_numpy()).all()
    assert not np.allclose(p0.prob, p1.prob)  # another initialisation and data order
    assert (ctx.results / "checkpoints" / "strokeformer" / "seed1" / "fold0.pt").exists()
    # resume is per seed
    before = ctx.pred_path("strokeformer", 0, 1).stat().st_mtime
    runner.run_experiment("strokeformer", folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=1)
    assert ctx.pred_path("strokeformer", 0, 1).stat().st_mtime == before


def test_seed_runs_are_reproducible(ctx, tmp_path):
    c = runner.Context(processed_dir=ctx.processed_dir, results_dir=tmp_path, text_root=ctx.text_root)
    runner.run_experiment("strokeformer", folds=[0], device="cpu", ctx=c, log=_quiet, seed=1)
    runner.run_experiment("strokeformer", folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=1)
    a = pd.read_pickle(c.pred_path("strokeformer", 0, 1)).prob.to_numpy()
    b = pd.read_pickle(ctx.pred_path("strokeformer", 0, 1)).prob.to_numpy()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


def test_deterministic_families_refuse_other_seeds(ctx):
    for name in ("lr", "tfidf_lr", "flag_radiology"):
        with pytest.raises(ValueError):
            runner.run_experiment(name, folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=1)


def test_late_fusion_seed_uses_matching_members(ctx):
    late_cb = runner.GROUPS["late"][1]
    for n in ("catboost",):
        runner.run_experiment(n, folds=[0], device="cpu", ctx=ctx, log=_quiet)
    runner.run_experiment(TEXT, folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=1)
    s = runner.run_experiment(late_cb, folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=1)[0]
    assert s["member_seeds"] == [0, 1]
    w = s["weight_tabular"]
    a = pd.read_pickle(ctx.pred_path("catboost", 0, 0)).set_index(["split", "row"]).prob
    b = pd.read_pickle(ctx.pred_path(TEXT, 0, 1)).set_index(["split", "row"]).prob
    out = pd.read_pickle(ctx.pred_path(late_cb, 0, 1)).set_index(["split", "row"]).prob
    pd.testing.assert_series_equal(out.sort_index(), (w * a + (1 - w) * b).sort_index(), check_names=False)
    with pytest.raises(FileNotFoundError):  # seed 2 of the text member does not exist
        runner.run_experiment(late_cb, folds=[0], device="cpu", ctx=ctx, log=_quiet, seed=2)


# E1 baselines --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["tfidf_lr", "tfidf_tab_lr", "catboost_tfidf", "catboost_flags", "flag_radiology"])
def test_classical_text_baselines(ctx, name):
    s = runner.run_experiment(name, folds=[0], device="cpu", ctx=ctx, log=_quiet)[0]
    pred = pd.read_pickle(ctx.pred_path(name, 0))
    f0 = ctx.folds[0]
    assert set(pred.split) == {"val", "test", "eicu"} and pred.prob.notna().all()
    assert (pred.split == "test").sum() == len(f0.test)
    if name == "flag_radiology":
        t = pred[pred.split == "test"].sort_values("row")
        np.testing.assert_array_equal(t.prob.to_numpy(), ctx.mimic.df.has_radiology.to_numpy()[t.row.to_numpy()])
    else:
        assert s["test"]["auc"] > 0.8, s["test"]  # the synthetic text and flags carry the label
        assert s["params"] is not None and len(s["grid"]) >= 1


def test_tfidf_is_fitted_on_training_rows_only(ctx, monkeypatch, tmp_path):
    seen = {}
    real = textbase.fit_tfidf

    def spy(texts, min_df=None):
        seen["index"] = texts.index.to_numpy()
        return real(texts, min_df)
    monkeypatch.setattr(textbase, "fit_tfidf", spy)
    c = runner.Context(processed_dir=ctx.processed_dir, results_dir=tmp_path, text_root=ctx.text_root)
    runner.run_experiment("tfidf_lr", folds=[1], device="cpu", ctx=c, log=_quiet)
    np.testing.assert_array_equal(np.sort(seen["index"]), np.sort(c.mimic.df.index[c.folds[1].train]))


def test_tfidf_tab_weight_scales_only_the_tabular_block(ctx):
    prep, A = runner._tab_arrays(ctx, ctx.folds[0])
    frames = runner._split_frames(ctx, ctx.folds[0])
    vec = textbase.fit_tfidf(frames["train"]["text"])
    n_text = len(vec.vocabulary_)
    seen = []
    real = textbase.search_lr

    def spy(kind, X, y, seed, log=print, make=None):
        for w in (0.1, 1.0):
            D = make({"C": 1.0, "tab_weight": w})["train"]
            seen.append((D[:, :n_text].toarray(), D[:, n_text:].toarray()))
        return real(kind, X, y, seed, log, make)
    import stroke_exp.textbase as tb
    orig = tb.search_lr
    tb.search_lr = spy
    try:
        texts = {s: f["text"] for s, f in frames.items()}
        flags = {s: f[textbase.FLAGS].to_numpy(dtype=np.float32) for s, f in frames.items()}
        y = {"train": ctx.mimic.y[ctx.folds[0].train], "val": ctx.mimic.y[ctx.folds[0].val]}
        textbase.run("tfidf_tab_lr", texts, flags, prep, A, y, 0, _quiet)
    finally:
        tb.search_lr = orig
    (t1, tab1), (t2, tab2) = seen
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_allclose(tab2, 10 * tab1, rtol=1e-5, atol=1e-6)


# Seed-aware report ---------------------------------------------------------------------------------
def _write_runs(results, name, seed, n=300, quality=1.0, rng=None):
    rng = rng or np.random.default_rng(seed)
    y = (np.arange(n) % 4 == 0).astype(int)
    groups = np.arange(n) // 2
    d = results / "predictions" / name / runner.seed_dir(seed)
    d.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        test = np.arange(n)[np.arange(n) % 5 == k]
        val = np.arange(n)[np.arange(n) % 5 == (k + 1) % 5]
        frames = []
        for split, rows in (("val", val), ("test", test)):
            prob = 1 / (1 + np.exp(-(quality * (2 * y[rows] - 1) + rng.normal(0, 1, len(rows)))))
            frames.append(pd.DataFrame({"split": split, "row": rows, "hadm_id": rows, "subject_id": groups[rows],
                                        "y": y[rows], "prob": prob}))
        pd.concat(frames).to_pickle(d / f"fold{k}.pkl")
        (d / f"fold{k}.json").write_text(json.dumps({"fold": k, "threshold": 0.5, "seed": seed}))


def test_report_combines_seeds(tmp_path):
    rng = np.random.default_rng(0)
    for seed in (0, 1, 2):
        _write_runs(tmp_path, "strokeformer", seed, quality=1.5, rng=rng)
    _write_runs(tmp_path, "catboost", 0, quality=1.0, rng=rng)
    # an unfinished seed is ignored
    (tmp_path / "predictions" / "catboost" / "seed1").mkdir()
    preds = report.load_predictions(tmp_path)
    assert preds["strokeformer"]["seeds"] == [0, 1, 2] and preds["catboost"]["seeds"] == [0]
    fm = report.fold_metrics(preds["strokeformer"], "test")
    assert len(fm) == 15 and set(fm.seed) == {0, 1, 2}
    summ = report.summarize(preds, n_boot=200)
    pooled = report.pooled_test(preds["strokeformer"])
    per_seed = [roc_auc_score(f.y, f.prob) for f in pooled.values()]
    auc, lo, hi = summ["mimic"]["strokeformer"]["pooled_auc"]
    assert auc == pytest.approx(np.mean(per_seed)) and lo < auc < hi
    assert summ["mimic"]["strokeformer"]["seeds"] == [0, 1, 2]
    t = report.compare(summ, "strokeformer", ["catboost"])["catboost"]
    cb = pooled_cb = report.pooled_test(preds["catboost"])[0]
    ps = [delong_test(f.y.to_numpy(), f.prob.to_numpy(), cb.prob.to_numpy())["p"] for f in pooled.values()]
    assert t["n_pairs"] == 3 and t["p"] == pytest.approx(max(ps))
    assert t["diff"] == pytest.approx(auc - roc_auc_score(pooled_cb.y, pooled_cb.prob))
    assert t["ci"][0] <= t["diff"] <= t["ci"][1]
    from sklearn.metrics import average_precision_score
    ap = np.mean([average_precision_score(f.y, f.prob) for f in pooled.values()])
    assert summ["mimic"]["strokeformer"]["pooled_auprc"][0] == pytest.approx(ap)
    assert t["diff_auprc"] == pytest.approx(ap - average_precision_score(pooled_cb.y, pooled_cb.prob))
    assert t["ci_auprc"][0] <= t["diff_auprc"] <= t["ci_auprc"][1]
    # selection averages validation AUC over all runs
    _, table = report.select(preds, ["strokeformer", "catboost"])
    vm = report.fold_metrics(preds["strokeformer"], "val")
    assert table.set_index("name").loc["strokeformer", "val_auc"] == pytest.approx(vm.auc.mean())


def test_seed_pairs():
    assert report.seed_pairs([0, 1, 2], [0]) == [(0, 0), (1, 0), (2, 0)]
    assert report.seed_pairs([0], [0, 1]) == [(0, 0), (0, 1)]
    assert report.seed_pairs([0, 1, 2], [0, 1, 2]) == [(0, 0), (1, 1), (2, 2)]
    assert report.seed_pairs([0, 2], [0, 1, 2]) == [(0, 0), (2, 2)]
    with pytest.raises(ValueError):
        report.seed_pairs([1, 2], [3, 4])


def test_pooling_recalibrates_each_run_on_its_validation_rows(tmp_path):
    rng = np.random.default_rng(3)
    _write_runs(tmp_path, "mmtrans", 0, quality=1.5, rng=rng)
    d = tmp_path / "predictions" / "mmtrans"
    shift = {0: 0.0, 1: 3.0, 2: -2.0, 3: 0.0, 4: 4.0}  # each fold on its own score scale
    for k, sh in shift.items():
        f = pd.read_pickle(d / f"fold{k}.pkl")
        f["prob"] = 1 / (1 + np.exp(-(np.log(f.prob / (1 - f.prob)) + sh)))
        f.to_pickle(d / f"fold{k}.pkl")
    entry = report.load_predictions(tmp_path)["mmtrans"]
    rec = report.recalibrated_test(entry)
    for k, g in rec.groupby("fold"):  # no fold's ranking changes
        assert roc_auc_score(g.y, g.prob) == pytest.approx(roc_auc_score(g.y, g.prob_raw))
    pooled = report.pooled_test(entry)[0]
    assert roc_auc_score(pooled.y, pooled.prob) > roc_auc_score(pooled.y, pooled.prob_raw) + 0.02
    # the map uses validation rows only: changing test labels does not move it
    p = entry["pred"].copy()
    p.loc[p.split == "test", "y"] = 1 - p.loc[p.split == "test", "y"]
    rec2 = report.recalibrated_test({**entry, "pred": p})
    np.testing.assert_allclose(rec2.sort_values(["fold", "row"]).prob, rec.sort_values(["fold", "row"]).prob)
