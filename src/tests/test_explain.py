"""Step 7 explanations (E10-E13, specs/03 "Step 7 protocol"): two-player modality Shapley values, tabular
SHAP of MM-Trans against CatBoost TreeSHAP, Integrated Gradients with a deletion test, and the error analysis."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from stroke_exp import classic, explain, report, runner, textbase
from stroke_exp.config import MAIN_ENCODER, FusionArch, SETTINGS
from stroke_exp.metrics import logit_clipped
from stroke_exp.models import FUSION_MODELS
from stroke_exp.train import collate
from synth import make_processed, make_stores

CARDS = [6, 2, 2, 2]
N_NUM, H = 5, 16
FUS = FusionArch(d_model=16, n_heads=2, head_hidden=16)
FAST = replace(SETTINGS, train=replace(SETTINGS.train, max_epochs=2, patience=2, batch_size=32, num_workers=0,
                                       lr=1e-3))


def _quiet(*_):
    pass


def _model(seed=0):
    torch.manual_seed(seed)
    return FUSION_MODELS["mmtrans"](N_NUM, CARDS, H, FUS).eval()


def _row(L=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, N_NUM, generator=g), torch.tensor([[1, 0, 1, 1]]), torch.randn(L, H, generator=g))


def _logit(m, xn, xc, tokens, mask=None):
    b = {"x_num": xn, "x_cat": xc, "tokens": tokens[None],
         "mask": torch.ones(1, len(tokens), dtype=torch.bool) if mask is None else mask[None]}
    with torch.no_grad():
        return float(m(b)[0])


# E10 ------------------------------------------------------------------------------------------------
def test_modality_shapley_is_the_two_player_shapley_value():
    # clinical first: +3 then radiology +1; radiology first: +2 then clinical +2
    phi_c, phi_r = explain.modality_shapley(np.array([3.0]), np.array([2.0]), np.array([1.0]), np.array([-1.0]))
    assert phi_c[0] == pytest.approx(2.5) and phi_r[0] == pytest.approx(1.5)
    assert phi_c[0] + phi_r[0] == pytest.approx(3.0 - (-1.0))  # efficiency: v(full) - v(no text)


# E11 ------------------------------------------------------------------------------------------------
def test_tabular_wrapper_reproduces_mmtrans_with_the_text_fixed():
    m = _model()
    xn, xc, tokens = _row()
    w = explain.MMTransTabular(m, CARDS).eval()
    w.set_text(tokens)
    xs = torch.cat([xn, xn + 0.5, xn - 1.0])
    oh = torch.tensor(explain.one_hot(np.repeat(xc.numpy(), 3, 0), CARDS))
    out = w(xs, oh)
    assert out.shape == (3, 1)
    for i in range(3):
        assert float(out[i, 0]) == pytest.approx(_logit(m, xs[i:i + 1], xc, tokens), abs=1e-5)


# E12 ------------------------------------------------------------------------------------------------
def test_integrated_gradients_is_exact_for_a_linear_function():
    w = torch.randn(5, 3)
    x, base = torch.randn(5, 3), torch.randn(5, 3)
    attr = explain.integrated_gradients(lambda p: (p * w).sum((1, 2)), x, base, steps=4)
    torch.testing.assert_close(attr, ((x - base) * w).sum(-1))


def test_integrated_gradients_are_complete_on_mmtrans():
    m = _model()
    xn, xc, tokens = _row()
    f = explain.text_function(m, xn, xc)
    base = torch.zeros_like(tokens)
    attr = explain.integrated_gradients(f, tokens, base, steps=64)
    with torch.no_grad():
        gap = float(f(tokens[None])[0] - f(base[None])[0])
    assert float(attr.sum()) == pytest.approx(gap, rel=0.02, abs=1e-3)


def test_masking_a_token_equals_removing_it():
    m = _model()
    xn, xc, tokens = _row()
    keep = torch.ones(len(tokens), dtype=torch.bool)
    keep[[2, 5]] = False
    masked = explain.masked_logits(m, xn, xc, tokens, keep[None])
    assert float(masked[0]) == pytest.approx(_logit(m, xn, xc, tokens[keep]), abs=1e-5)


def test_attention_rollout_reproduces_the_model_and_is_a_distribution():
    m = _model()
    xn, xc, tokens = _row()
    logit, roll = explain.attention_rollout(m, xn, xc, tokens)
    assert logit == pytest.approx(_logit(m, xn, xc, tokens), abs=1e-5)
    assert roll.shape == (len(tokens),) and (roll >= 0).all()
    assert float(roll.sum()) <= 1 + 1e-6  # the fusion [CLS] also attends itself and the tabular tokens


def test_deletion_candidates_and_orders():
    cand = explain.candidates(10, sep=4)
    assert cand.tolist() == [1, 2, 3, 5, 6, 7, 8]  # not [CLS] (0) nor either [SEP] (4, 9)
    score = np.arange(10, dtype=float)
    masks = explain.deletion_masks(np.argsort(-score[cand], kind="stable"), cand, 10, (1, 3, 20))
    assert masks.shape == (3, 10)
    assert np.flatnonzero(~masks[0]).tolist() == [8]
    assert np.flatnonzero(~masks[1]).tolist() == [6, 7, 8]
    assert np.flatnonzero(~masks[2]).tolist() == cand.tolist()  # k above the candidates deletes them all


# E13 ------------------------------------------------------------------------------------------------
def test_case_types():
    df = pd.DataFrame({
        "y":                [1, 1, 0, 1, 0, 0],
        "flag_mmtrans":     [1, 0, 0, 0, 1, 1],
        "flag_strokeformer": [0, 0, 0, 1, 0, 0],
        "flag_catboost":    [0, 0, 0, 0, 0, 0],
        f"flag_text_{MAIN_ENCODER}": [1, 0, 1, 0, 1, 0],
        "flag_catboost_tfidf": [1, 0, 0, 0, 0, 0],
        "recal_mmtrans":    [0.9, 0.1, 0.1, 0.2, 0.7, 0.3]}).astype({"recal_mmtrans": float})
    t = explain.case_types(df, confident=0.5)
    assert t["caught_only_by_fusion"].tolist() == [True, False, False, False, False, False]
    assert t["text_false_alarm_suppressed"].tolist() == [False, False, True, False, False, False]
    assert t["missed_by_all"].tolist() == [False, True, False, False, False, False]
    assert t["confident_false_positive"].tolist() == [False, False, False, False, True, False]


# End to end on the synthetic cohort ---------------------------------------------------------------------
TRAINED = ["mmtrans", "mmtrans_mdrop", *[f"mmtrans_mdrop__{c}" for c in ("no_radiology", "no_clinical", "no_text")],
           "catboost", "strokeformer", f"text_{MAIN_ENCODER}", "catboost_tfidf", "catboost_tfidf_mdrop",
           *[f"catboost_tfidf_mdrop__{c}" for c in ("no_radiology", "no_clinical", "no_text")]]


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    root = tmp_path_factory.mktemp("explain")
    processed = make_processed(root / "processed")
    make_stores(processed, root / "text", encoders=(MAIN_ENCODER,))
    c = runner.Context(processed_dir=processed, results_dir=root / "results", text_root=root / "text")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner, "SETTINGS", FAST)
        mp.setattr(classic, "GRIDS", {"catboost": {"depth": [4], "learning_rate": [0.1], "l2_leaf_reg": [3]}})
        mp.setattr(classic, "N_JOBS", 2)
        mp.setattr(textbase, "TFIDF", {**textbase.TFIDF, "min_df": 2})
        mp.setattr(textbase, "SVD_DIM", 8)
        for n in TRAINED:
            runner.run_experiment(n, device="cpu", ctx=c, log=_quiet)
    return c


def test_modality_report(ctx):
    vals = explain.run_modality(ctx=ctx, log=_quiet)
    assert set(vals) == {"mmtrans_mdrop", "catboost_tfidf_mdrop"}  # cross-attention not trained here
    df = ctx.mimic.df
    for name, v in vals.items():
        assert len(v) == len(df)  # every row is a test row of one fold
        np.testing.assert_allclose(v.phi_clinical + v.phi_radiology, v.v_full - v.v_none, atol=1e-9)
        no_rad = df.has_radiology.to_numpy()[v.row] == 0
        # without a report the radiology stream is the placeholder in every coalition
        tol = 1e-9 if name.startswith("catboost") else 0.05
        assert np.abs(v.phi_radiology[no_rad]).max() <= tol
    # the full-text logit is the seed average of the saved predictions
    p = report.load_predictions(ctx.results)["catboost_tfidf_mdrop"]["pred"]
    p = p[p.split == "test"].set_index("row").prob
    v = vals["catboost_tfidf_mdrop"].set_index("row")
    np.testing.assert_allclose(v.v_full, logit_clipped(p.loc[v.index]))
    assert (ctx.results / "tables" / "modality_shapley.md").exists()
    assert (ctx.results / "figures" / "modality_shapley.png").exists()
    assert (ctx.results / "analysis" / "modality_shapley.csv").exists()


def test_tabular_shap_report(ctx):
    out = explain.run_tabular(device="cpu", log=_quiet, ctx=ctx, n_rows=12, n_background=8, n_samples=8)
    names = ctx.mimic.numeric + ctx.mimic.categorical
    assert out["mmtrans"].shape == (12, len(names))
    assert out["catboost"].shape == (12, len(names))
    assert out["catboost_tfidf"].shape == (12, len(names) + 1)  # tabular features + summed text columns
    md = (ctx.results / "tables" / "tabular_shap.md").read_text()
    assert "Spearman" in md and "text (TF-IDF SVD columns)" in md
    assert (ctx.results / "figures" / "tabular_shap.png").exists()


def test_text_attribution_report(ctx):
    out = explain.run_text(device="cpu", log=_quiet, ctx=ctx, max_rows=25, steps=16, k_list=(1, 3), draws=2,
                           min_rows=1, n_boot=50)
    rows = out["rows"]
    assert len(rows) == 25
    # the full-text logits are the saved test predictions of the fold-0 model
    p = report.load_predictions(ctx.results)["mmtrans"]["pred"]
    p = p[(p.split == "test") & (p.fold == 0) & (p.seed == 0)].set_index("row").prob
    np.testing.assert_allclose(1 / (1 + np.exp(-rows.z_full.to_numpy())), p.loc[rows.row].to_numpy(), atol=1e-4)
    assert {"ig", "attention", "random"} <= set(out["deletion"].strategy)
    md = (ctx.results / "tables" / "text_attribution.md").read_text()
    assert "Completeness" in md and "Comprehensiveness" in md
    assert (ctx.results / "figures" / "deletion.png").exists()


def test_cases_report(ctx):
    out = explain.run_cases(device="cpu", log=_quiet, ctx=ctx, n_background=8, n_samples=8, steps=8)
    assert set(out["types"]) == {"caught_only_by_fusion", "text_false_alarm_suppressed", "missed_by_all",
                                 "confident_false_positive"}
    md = (ctx.results / "tables" / "error_analysis.md").read_text()
    assert "missed by all" in md.lower()
    cases = ctx.results / "analysis" / "cases.md"
    assert cases.exists() and "PhysioNet" in cases.read_text()
    assert not (ctx.results / "tables" / "cases.md").exists()  # patient-level text stays out of the tables
