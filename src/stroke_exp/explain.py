"""Step 7 explanations (E10-E13; specs/03, "Step 7 protocol").

run_modality  E10: two-player Shapley values of the text streams {clinical, radiology}, with the tabular
              input always present, from the saved E6 predictions of the dropout-trained models (CPU).
run_tabular   E11: SHAP of the tabular inputs of MM-Trans, each patient's text held fixed (GradientExplainer),
              and TreeSHAP of CatBoost and of CatBoost + TF-IDF SVD on the same fold-0 test rows.
run_text      E12: Integrated Gradients on the frozen token states of MM-Trans, attention rollout from its
              fusion [CLS], and the deletion test; stream shares and word summaries.
run_cases     E13: error analysis over the pooled test rows, and one case per type. The cases hold patient
              text, so they go to results/analysis/ (git-ignored), never to the tables.
Values are in logit units. Per-row outputs go to results/analysis/ (git-ignored).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from . import report
from .config import (CASE_CONFIDENT_FP, CI_LEVEL, DELETION_K, DELETION_RANDOM_DRAWS, EXPLAIN_FOLD, IG_STEPS, N_BOOTSTRAP,
                     SEED, SHAP_BACKGROUND, SHAP_ROWS, SHAP_SAMPLES, WORD_MIN_ROWS)
from .metrics import logit_clipped
from .runner import EXPERIMENTS, Context, _classic_design, _load_nn, _tab_arrays, text_pipeline
from .train import retry_oom

MAIN = "mmtrans"  # the main method (specs/03): E11-E13 explain its seed-0 fold-0 model
MODALITY_MODELS = ["mmtrans_mdrop", "crossattn_mdrop", "catboost_tfidf_mdrop"]  # E10: dropout-trained models
# E10 coalitions: value column -> suffix of the experiment holding its predictions
COALITIONS = {"v_full": "", "v_clinical": "__no_radiology", "v_radiology": "__no_clinical", "v_none": "__no_text"}
CASE_MODELS = [MAIN, "strokeformer", "catboost", report.TEXT_MAIN, "catboost_tfidf"]  # E13
TYPE_LABELS = {
    "caught_only_by_fusion": "Strokes caught by MM-Trans and missed by both tabular models",
    "text_false_alarm_suppressed": "Text-only false alarms that MM-Trans does not raise",
    "missed_by_all": "Strokes missed by all five models",
    "confident_false_positive": "MM-Trans false positives, recalibrated probability >= {confident}",
}
STOP_WORDS = {"[sep]", "[cls]", "[mask]", "clinical", "radiology", ":"}  # template words and markers
TABLE_NAMES = {"mmtrans": "MM-Trans", "catboost": "CatBoost", "catboost_tfidf": "CatBoost + TF-IDF SVD"}


def _out(ctx: Context, sub: str) -> Path:
    p = Path(ctx.results) / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    return float(np.nanquantile(samples, lo)), float(np.nanquantile(samples, hi))


def cluster_bootstrap_means(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int = SEED) -> np.ndarray:
    """[n_boot, m] means of the m columns of `values` over patient-level bootstrap resamples."""
    v = np.asarray(values, dtype=float).reshape(len(values), -1)
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    sums = np.zeros((G, v.shape[1]))
    np.add.at(sums, inv, v)
    counts = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, v.shape[1]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        out[b] = (w @ sums) / (w @ counts)
    return out


# E10: modality Shapley values ---------------------------------------------------------------------------
def modality_shapley(v_full, v_clin, v_rad, v_none):
    """Shapley values of the two text streams. v_*: logits with both streams, clinical only, radiology only
    and neither; the tabular input is present in all four. They sum to v_full - v_none."""
    phi_c = 0.5 * ((v_clin - v_none) + (v_full - v_rad))
    phi_r = 0.5 * ((v_rad - v_none) + (v_full - v_clin))
    return phi_c, phi_r


def modality_values(preds: dict, name: str) -> pd.DataFrame | None:
    """One row per test row: the four coalition logits, averaged over the seeds all four have, and the
    Shapley values. None when a coalition has not run."""
    entries = {col: preds.get(name + suffix) for col, suffix in COALITIONS.items()}
    if any(e is None for e in entries.values()):
        return None
    seeds = sorted(set.intersection(*(set(e["seeds"]) for e in entries.values())))
    out = None
    for col, e in entries.items():
        p = e["pred"]
        p = p[(p.split == "test") & p.seed.isin(seeds)]
        v = p.assign(v=logit_clipped(p.prob.to_numpy())).groupby("row").agg(
            y=("y", "first"), subject_id=("subject_id", "first"), **{col: ("v", "mean")})
        out = v if out is None else out.join(v[[col]], how="inner")
    out = out.reset_index()
    out["phi_clinical"], out["phi_radiology"] = modality_shapley(out.v_full, out.v_clinical, out.v_radiology,
                                                                 out.v_none)
    out["seeds"] = len(seeds)
    return out


def _availability(df: pd.DataFrame) -> pd.Series:
    rad, clin = df.has_radiology.to_numpy() == 1, df.has_clinical.to_numpy() == 1
    return pd.Series(np.select([rad & clin, clin & ~rad, ~clin], ["both streams", "no radiology report",
                                                                  "no clinical text"], "other"), index=df.index)


def run_modality(device: str | None = None, log=print, ctx: Context | None = None) -> dict:
    """E10 for every dropout-trained model whose four coalitions have run."""
    ctx = ctx or Context.get()
    preds = report.load_predictions(ctx.results)
    cohort = ctx.mimic.df
    vals = {}
    for name in MODALITY_MODELS:
        v = modality_values(preds, name)
        if v is None:
            log(f"  E10: {name} skipped (not all four coalitions have run)")
            continue
        c = cohort.iloc[v.row.to_numpy()]
        v["availability"] = _availability(c).to_numpy()
        v["subtype"] = c.stroke_subtype.to_numpy()
        vals[name] = v
    if not vals:
        raise FileNotFoundError("E10 needs a dropout-trained model and its three removal experiments")
    md = ["# Modality attribution (E10)\n",
          "Two-player Shapley values of the text streams, the tabular input always present (specs/03, Step 7 "
          "protocol). v(S) is the model's logit with the streams in S; the four coalitions are the E6 predictions "
          "(full text, radiology removed, clinical removed, both removed) of the dropout-trained models, all test "
          "rows of the 5 folds, averaged over seeds. φ_clinical + φ_radiology = v(full) − v(no text); v(no text) "
          "is the prediction from the tabular input alone. Units: logit.\n",
          "## Mean values by class and text availability\n",
          "| Model | Class | Text | n | v(no text) | v(full) | φ clinical | φ radiology | share of \\|φ\\| on radiology |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in vals.items():
        for y, cls in ((1, "stroke"), (0, "non-stroke")):
            for av in ("all", "both streams", "no radiology report", "no clinical text"):
                s = v[(v.y == y) & ((v.availability == av) if av != "all" else True)]
                if not len(s):
                    continue
                share = s.phi_radiology.abs().mean() / max(s.phi_clinical.abs().mean() + s.phi_radiology.abs().mean(),
                                                           1e-12)
                md.append(f"| {EXPERIMENTS[name].display} | {cls} | {av} | {len(s):,} | {s.v_none.mean():+.3f} | "
                          f"{s.v_full.mean():+.3f} | {s.phi_clinical.mean():+.3f} | {s.phi_radiology.mean():+.3f} | "
                          f"{share:.3f} |")
    md += ["", "## Strokes by subtype\n", "| Model | Subtype | n | v(no text) | φ clinical | φ radiology |",
           "|---|---|---:|---:|---:|---:|"]
    for name, v in vals.items():
        for st in sorted(set(v.subtype[v.y == 1])):
            s = v[(v.y == 1) & (v.subtype == st)]
            md.append(f"| {EXPERIMENTS[name].display} | {st} | {len(s):,} | {s.v_none.mean():+.3f} | "
                      f"{s.phi_clinical.mean():+.3f} | {s.phi_radiology.mean():+.3f} |")
    md += ["", "## Check: an absent stream adds nothing\n",
           "A row without a radiology report has the same input with and without the radiology stream, so its "
           "φ radiology is 0 up to the encoder's batch arithmetic; likewise φ clinical without clinical text.\n",
           "| Model | max \\|φ radiology\\|, no report | max \\|φ clinical\\|, no clinical text |", "|---|---:|---:|"]
    for name, v in vals.items():
        a = v.phi_radiology[v.availability == "no radiology report"].abs()
        b = v.phi_clinical[v.availability == "no clinical text"].abs()
        md.append(f"| {EXPERIMENTS[name].display} | {a.max() if len(a) else float('nan'):.2e} | "
                  f"{b.max() if len(b) else float('nan'):.2e} |")
    (_out(ctx, "tables") / "modality_shapley.md").write_text("\n".join(md) + "\n")
    pd.concat([v.assign(model=n) for n, v in vals.items()]).to_csv(_out(ctx, "analysis") / "modality_shapley.csv",
                                                                   index=False)
    _modality_figure(vals, _out(ctx, "figures") / "modality_shapley.png")
    log(f"E10 written ({', '.join(vals)})")
    return vals


def _modality_figure(vals: dict, path: Path) -> None:
    plt = _plt()
    groups = [(1, "both streams"), (1, "no radiology report"), (0, "both streams"), (0, "no radiology report")]
    fig, axes = plt.subplots(1, len(vals), figsize=(4.2 * len(vals), 3.8), sharey=True, squeeze=False)
    for ax, (name, v) in zip(axes[0], vals.items()):
        x = np.arange(len(groups))
        for j, (col, label) in enumerate((("phi_clinical", "clinical"), ("phi_radiology", "radiology"))):
            m, e = [], []
            for y, av in groups:
                s = v.loc[(v.y == y) & (v.availability == av), col]
                m.append(s.mean() if len(s) else np.nan)
                e.append(1.96 * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0)
            ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=e, capsize=2, label=label)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x, [f"{'stroke' if y else 'non-stroke'}\n{av}" for y, av in groups], fontsize=7)
        ax.set_title(EXPERIMENTS[name].display, fontsize=9)
    axes[0][0].set_ylabel("Mean Shapley value (logit)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# E11: tabular SHAP ---------------------------------------------------------------------------------------
def one_hot(x_cat: np.ndarray, cards: list[int]) -> np.ndarray:
    return np.concatenate([np.eye(c, dtype=np.float32)[x_cat[:, j]] for j, c in enumerate(cards)], axis=1)


def _fold_cat(sv: np.ndarray, cards: list[int]) -> np.ndarray:
    out, off = [], 0
    for c in cards:
        out.append(sv[:, off:off + c].sum(1))
        off += c
    return np.stack(out, 1)


def _squeeze(sv) -> np.ndarray:
    a = np.asarray(sv)
    return a.reshape(a.shape[0], -1) if a.ndim > 2 else a


class MMTransTabular(nn.Module):
    """MM-Trans as a function of its tabular inputs (numeric, one-hot categorical), one patient's text held
    fixed: the projected text tokens are computed once and broadcast over the batch."""

    def __init__(self, model, cards: list[int]):
        super().__init__()
        self.m = model
        self.cards = cards
        self.h_text = None
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def set_text(self, tokens: torch.Tensor) -> None:
        h, _ = self.m.text(tokens[None])
        self.h_text = h + self.m.modality[1]

    def forward(self, x_num: torch.Tensor, x_oh: torch.Tensor) -> torch.Tensor:
        enc = self.m.encoder
        _, tab_tokens = enc.from_feature_tokens(enc.feature_tokens_onehot(x_num, x_oh, self.cards))
        t = self.m.tok_proj(tab_tokens) + self.m.modality[0]
        b = len(t)
        x = torch.cat([self.m.cls.expand(b, -1, -1), t, self.h_text.expand(b, -1, -1)], dim=1)
        x = self.m.joint(x)  # one patient's own tokens, all real: no padding mask
        return self.m.head(self.m.norm(x[:, 0]))


def _tokens(store, row: int, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(store.get(int(row)), dtype=np.float32)).to(device)


def _model_logit(model, xn: np.ndarray, xc: np.ndarray, tokens: torch.Tensor, device) -> float:
    with torch.no_grad():
        b = {"x_num": torch.tensor(xn, device=device), "x_cat": torch.tensor(xc, device=device).long(),
             "tokens": tokens[None], "mask": torch.ones(1, len(tokens), dtype=torch.bool, device=device)}
        return float(model(b)[0])


def mmtrans_tabular_shap(model, cards, store, rows, xn, xc, bg, n_samples: int, device, log=print) -> np.ndarray:
    """[n, F] SHAP values (logit) of MM-Trans for the store rows `rows` with tabular inputs (xn, xc); each
    row's own text fixed. bg: (numeric, one-hot) background tensors. Checks the wrapper first."""
    import shap

    wrap = MMTransTabular(model, cards).to(device).eval()
    oh = one_hot(xc, cards)
    for i in range(min(5, len(rows))):
        tok = _tokens(store, rows[i], device)
        wrap.set_text(tok)
        with torch.no_grad():
            mine = float(wrap(torch.tensor(xn[i:i + 1], device=device), torch.tensor(oh[i:i + 1], device=device))[0, 0])
        ref = _model_logit(model, xn[i:i + 1], xc[i:i + 1], tok, device)
        if abs(mine - ref) > 1e-3 * max(1.0, abs(ref)):
            raise AssertionError(f"SHAP wrapper logit {mine} != model logit {ref}")
    expl = shap.GradientExplainer(wrap, list(bg), batch_size=16)
    n_num = xn.shape[1]
    sv = np.zeros((len(rows), n_num + len(cards)))
    for i, r in enumerate(rows):
        wrap.set_text(_tokens(store, r, device))
        torch.manual_seed(SEED + i)
        s = retry_oom(lambda: expl.shap_values(
            [torch.tensor(xn[i:i + 1], device=device), torch.tensor(oh[i:i + 1], device=device)],
            nsamples=n_samples, rseed=SEED + i), log)
        sv[i, :n_num] = _squeeze(s[0])[0]
        sv[i, n_num:] = _fold_cat(_squeeze(s[1]), cards)[0]
        if (i + 1) % 200 == 0:
            log(f"  E11: MM-Trans SHAP {i + 1}/{len(rows)}")
    return sv


def _tree_shap(model, X: pd.DataFrame, cat_idx: list[int]) -> np.ndarray:
    """CatBoost TreeSHAP [n, columns] (logit); checked against the model's raw scores."""
    from catboost import Pool

    pool = Pool(X, cat_features=cat_idx)
    s = model.get_feature_importance(pool, type="ShapValues")
    raw = model.predict(pool, prediction_type="RawFormulaVal")
    gap = float(np.max(np.abs(s.sum(1) - raw)))
    if gap > 1e-4:
        raise AssertionError(f"TreeSHAP values do not add up to the raw score (gap {gap:.2e})")
    return s[:, :-1]


def _shap_setup(ctx: Context, fold, prep, A, n_background: int):
    """Background tensors: n_background training rows (numeric, one-hot), drawn with the explanation seed."""
    rng = np.random.default_rng(SEED + 1)
    bgp = np.sort(rng.choice(len(fold.train), size=min(n_background, len(fold.train)), replace=False))
    return A["train"][0][bgp], one_hot(A["train"][1][bgp], prep.cardinalities)


def run_tabular(device: str = "cuda", log=print, ctx: Context | None = None, n_rows: int = SHAP_ROWS,
                n_background: int = SHAP_BACKGROUND, n_samples: int = SHAP_SAMPLES) -> dict:
    """E11 on n_rows fold-0 test rows: MM-Trans (GradientExplainer), CatBoost and CatBoost + TF-IDF SVD
    (TreeSHAP; its SVD columns summed into one text value)."""
    ctx = ctx or Context.get()
    fold = ctx.folds[EXPLAIN_FOLD]
    prep, A = _tab_arrays(ctx, fold, eicu=False)
    cards, names = prep.cardinalities, prep.numeric + prep.categorical
    F, n_num = len(names), len(prep.numeric)
    cat_idx = list(range(n_num, F))
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(fold.test), size=min(n_rows, len(fold.test)), replace=False))
    rows = fold.test[pick]
    xn, xc = A["test"][0][pick], A["test"][1][pick]
    bn, boh = _shap_setup(ctx, fold, prep, A, n_background)
    exp = EXPERIMENTS[MAIN]
    store = ctx.store(exp.encoder, exp.variant, ctx.mimic)
    model = _load_nn(ctx, exp, fold, 0, prep, store.hidden, device)
    bg = (torch.tensor(bn, device=device), torch.tensor(boh, device=device))
    out = {"mmtrans": mmtrans_tabular_shap(model, cards, store, rows, xn, xc, bg, n_samples, device, log)}
    cb = pd.read_pickle(ctx.ckpt_path("catboost", fold.k, 0, ".pkl"))["model"]
    out["catboost"] = _tree_shap(cb, _classic_design(prep, xn, xc, "catboost"), cat_idx)
    pipe = text_pipeline(ctx, EXPERIMENTS["catboost_tfidf"], fold, log)
    s = _tree_shap(pipe.model, pipe.design(ctx.mimic.df.iloc[rows]["text"], xn, xc), cat_idx)
    out["catboost_tfidf"] = np.concatenate([s[:, :F], s[:, F:].sum(1, keepdims=True)], axis=1)

    imp = pd.DataFrame({k: np.abs(v[:, :F]).mean(0) for k, v in out.items()}, index=names)
    imp = imp.sort_values("mmtrans", ascending=False)
    ranks = imp.rank(ascending=False)
    top = {k: set(imp[k].sort_values(ascending=False).index[:10]) for k in imp}
    md = ["# Tabular attribution (E11)\n",
          f"{len(rows)} fold-{fold.k} test rows (seed {SEED}). MM-Trans (seed 0): SHAP GradientExplainer on the "
          f"tabular inputs, each row's own text held fixed, {len(bn)} training rows as background, {n_samples} "
          "samples per row; categorical features are one-hot and their values summed per feature. CatBoost and "
          "CatBoost + TF-IDF SVD (seed 0): exact TreeSHAP; the SVD columns of the latter are summed into one text "
          "value. Units: logit.\n",
          "## Agreement of the feature rankings (mean |SHAP| over the 31 features)\n",
          "| Pair | Spearman ρ | p | top-10 overlap |", "|---|---:|---:|---:|"]
    for a, b in (("mmtrans", "catboost"), ("mmtrans", "catboost_tfidf"), ("catboost", "catboost_tfidf")):
        r = spearmanr(imp[a], imp[b])
        md.append(f"| {TABLE_NAMES[a]} vs {TABLE_NAMES[b]} | {r.statistic:+.3f} | {r.pvalue:.1e} | "
                  f"{len(top[a] & top[b])}/10 |")
    md += ["", "## Mean |SHAP| per feature (rank in brackets)\n",
           "| Feature | " + " | ".join(TABLE_NAMES[k] for k in imp) + " |", "|---|" + "---:|" * len(imp.columns)]
    for f in imp.index:
        md.append(f"| {f} | " + " | ".join(f"{imp.loc[f, k]:.4f} ({int(ranks.loc[f, k])})" for k in imp) + " |")
    text = np.abs(out["catboost_tfidf"][:, F]).mean()
    md += [f"| text (TF-IDF SVD columns) | - | - | {text:.4f} |", "",
           f"CatBoost + TF-IDF SVD: share of mean |SHAP| on the text columns "
           f"{text / (text + imp['catboost_tfidf'].sum()):.3f}.\n",
           "## Direction for MM-Trans (Spearman ρ between feature value and its SHAP value)\n",
           "| Feature | ρ |", "|---|---:|"]
    raw = ctx.mimic.df.iloc[rows]
    for f in imp.index[:10]:
        j = names.index(f)
        x = raw[f].astype(float).to_numpy() if f in prep.numeric else xc[:, j - n_num].astype(float)
        md.append(f"| {f} | {spearmanr(x, out['mmtrans'][:, j], nan_policy='omit').statistic:+.2f} |")
    (_out(ctx, "tables") / "tabular_shap.md").write_text("\n".join(md) + "\n")
    np.savez_compressed(_out(ctx, "analysis") / "tabular_shap.npz", rows=rows, names=np.array(names), **out)
    _tabular_figure(imp, _out(ctx, "figures") / "tabular_shap.png")
    log("E11 written")
    return {**out, "rows": rows}


def _tabular_figure(imp: pd.DataFrame, path: Path, n: int = 15) -> None:
    plt = _plt()
    share = imp / imp.sum()
    top = share.index[:n][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * n + 1.4))
    y = np.arange(len(top))
    for j, k in enumerate(share.columns):
        ax.barh(y + (j - 1) * 0.27, share.loc[top, k], 0.27, label=TABLE_NAMES[k])
    ax.set_yticks(y, top, fontsize=7)
    ax.set_xlabel("Share of mean |SHAP| over the 31 tabular features")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# E12: text attribution -----------------------------------------------------------------------------------
def integrated_gradients(f, x: torch.Tensor, baseline: torch.Tensor, steps: int) -> torch.Tensor:
    """Integrated Gradients of f (a batch of inputs -> one score each) at x against baseline, midpoint rule;
    summed over the last dimension, so one value per token."""
    alphas = (torch.arange(steps, dtype=x.dtype, device=x.device) + 0.5) / steps
    path = (baseline[None] + alphas.view((steps,) + (1,) * x.dim()) * (x - baseline)[None]).requires_grad_(True)
    grad, = torch.autograd.grad(f(path).sum(), path)
    return ((x - baseline) * grad.mean(0)).sum(-1)


def text_function(model, x_num: torch.Tensor, x_cat: torch.Tensor):
    """MM-Trans logit as a function of a batch of token-state sequences [B, L, H], one patient's tabular input fixed."""
    def f(tokens: torch.Tensor) -> torch.Tensor:
        b = len(tokens)
        return model({"x_num": x_num.expand(b, -1), "x_cat": x_cat.expand(b, -1), "tokens": tokens,
                      "mask": torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)})
    return f


@torch.no_grad()
def masked_logits(model, x_num, x_cat, tokens: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Logits of one patient with the tokens where keep[j] is False masked out of attention (deletion)."""
    m = len(keep)
    return model({"x_num": x_num.expand(m, -1), "x_cat": x_cat.expand(m, -1),
                  "tokens": tokens[None].expand(m, -1, -1), "mask": keep})


@torch.no_grad()
def attention_rollout(model, x_num, x_cat, tokens: torch.Tensor) -> tuple[float, np.ndarray]:
    """(logit, rollout weight of the fusion [CLS] on each text token) for one patient (Abnar and Zuidema
    2020): heads averaged, identity added, rows normalised, layers multiplied. The forward pass is the
    model's own, so the logit must equal the model's."""
    if model.joint.norm is not None or not all(layer.norm_first for layer in model.joint.layers):
        raise ValueError("rollout expects pre-norm joint layers and no final norm")
    _, tab_tokens = model.encoder(x_num, x_cat)
    t = model.tok_proj(tab_tokens) + model.modality[0]
    h, _ = model.text(tokens[None])
    x = torch.cat([model.cls.expand(1, -1, -1), t, h + model.modality[1]], dim=1)
    n = x.shape[1]
    eye = torch.eye(n, device=x.device)
    roll = eye
    for layer in model.joint.layers:
        z = layer.norm1(x)
        _, w = layer.self_attn(z, z, z, need_weights=True, average_attn_weights=True)
        a = 0.5 * w[0] + 0.5 * eye
        roll = (a / a.sum(-1, keepdim=True)) @ roll
        x = layer(x)
    logit = float(model.head(model.norm(x[:, 0]))[0, 0])
    return logit, roll[0, n - len(tokens):].cpu().numpy()


def candidates(L: int, sep: int) -> np.ndarray:
    """Token positions that may be deleted: all but [CLS] (0) and the two [SEP] (sep, L - 1)."""
    return np.array([j for j in range(1, L - 1) if j != sep], dtype=np.int64)


def deletion_masks(order: np.ndarray, cand: np.ndarray, L: int, k_list) -> np.ndarray:
    """[len(k_list), L] keep-masks deleting the first k candidates of `order` (indices into cand)."""
    out = np.ones((len(k_list), L), dtype=bool)
    for i, k in enumerate(k_list):
        out[i, cand[order[:k]]] = False
    return out


class _TextExplainer:
    """The fold-0, seed-0 MM-Trans with its inputs, for per-row Integrated Gradients and rollout."""

    def __init__(self, ctx: Context, device):
        self.ctx, self.device = ctx, device
        self.fold = ctx.folds[EXPLAIN_FOLD]
        exp = EXPERIMENTS[MAIN]
        self.prep, self.A = _tab_arrays(ctx, self.fold, eicu=False)
        self.xn, self.xc = self.A["test"]
        self.store = ctx.store(exp.encoder, exp.variant, ctx.mimic)
        self.model = _load_nn(ctx, exp, self.fold, 0, self.prep, self.store.hidden, device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.threshold = json.loads(ctx.pred_path(MAIN, self.fold.k).with_suffix(".json").read_text())["threshold"]
        self.mu = torch.from_numpy(self.store.mu).to(device)
        self.pos = {int(r): i for i, r in enumerate(self.fold.test)}
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.store.meta["hf_id"])

    def inputs(self, row: int):
        i = self.pos[int(row)]
        xn = torch.tensor(self.xn[i:i + 1], device=self.device)
        xc = torch.tensor(self.xc[i:i + 1], device=self.device).long()
        return xn, xc, _tokens(self.store, row, self.device)

    def ig(self, row: int, steps: int):
        xn, xc, tok = self.inputs(row)
        base = self.mu.expand_as(tok)
        f = text_function(self.model, xn, xc)
        ig = retry_oom(lambda: integrated_gradients(f, tok, base, steps).detach())
        with torch.no_grad():
            z = f(torch.stack([tok, base]))
        return xn, xc, tok, ig.cpu().numpy(), float(z[0]), float(z[1])

    def words(self, row: int, weights: np.ndarray):
        from .analysis import _words
        tokens = self.tok.convert_ids_to_tokens(self.store.get_ids(int(row)).tolist())
        return _words(tokens, weights, 1, len(tokens) - 1)

    def sep(self, row: int) -> int:
        return int(self.store.sep_pos[self.store.row_seq[int(row)]])


def run_text(device: str = "cuda", log=print, ctx: Context | None = None, max_rows: int | None = None,
             steps: int = IG_STEPS, k_list=DELETION_K, draws: int = DELETION_RANDOM_DRAWS,
             min_rows: int = WORD_MIN_ROWS, n_boot: int = N_BOOTSTRAP) -> dict:
    """E12 on the fold-0 test rows (the first max_rows when given)."""
    ctx = ctx or Context.get()
    te = _TextExplainer(ctx, device)
    rows = te.fold.test if max_rows is None else te.fold.test[:max_rows]
    cohort = ctx.mimic.df
    rec, dele = [], []
    word_sum = {1: Counter(), 0: Counter()}
    word_rows = {1: Counter(), 0: Counter()}
    strategies = ["ig", "attention"] + [f"random{d}" for d in range(draws)]
    for n_done, r in enumerate(rows):
        r = int(r)
        xn, xc, tok, ig, z_full, z_base = te.ig(r, steps)
        z_roll, roll = attention_rollout(te.model, xn, xc, tok)
        L, sep = len(tok), te.sep(r)
        d = 1 if 1 / (1 + np.exp(-z_full)) >= te.threshold else -1
        cand = candidates(L, sep)
        rng = np.random.default_rng(SEED + r)
        orders = [np.argsort(-(d * ig)[cand], kind="stable"), np.argsort(-roll[cand], kind="stable")] + \
                 [rng.permutation(len(cand)) for _ in range(draws)]
        masks = np.concatenate([deletion_masks(o, cand, L, k_list) for o in orders])
        z_del = retry_oom(lambda: masked_logits(te.model, xn, xc, tok, torch.from_numpy(masks).to(device)))
        z_del = z_del.cpu().numpy().reshape(len(strategies), len(k_list))
        y = int(ctx.mimic.y[r])
        a_clin, a_rad = np.abs(ig[1:sep]).sum(), np.abs(ig[sep + 1:L - 1]).sum()
        rec.append({"row": r, "y": y, "subject_id": ctx.mimic.groups[r], "z_full": z_full, "z_base": z_base,
                    "z_rollout": z_roll, "ig_sum": float(ig.sum()), "decision": d,
                    "share_radiology": a_rad / max(a_clin + a_rad, 1e-12), "has_radiology": int(cohort.has_radiology.iat[r]),
                    "has_clinical": int(cohort.has_clinical.iat[r]), "n_candidates": len(cand)})
        for si, s in enumerate(strategies):
            for ki, k in enumerate(k_list):
                dele.append((r, s, k, z_del[si, ki]))
        words, ww = te.words(r, ig)
        for w in set(x.lower() for x in words if x):
            word_rows[y][w] += 1
        for w, v in zip(words, ww):
            if w:
                word_sum[y][w.lower()] += float(v)
        if (n_done + 1) % 1000 == 0:
            log(f"  E12: {n_done + 1}/{len(rows)} rows")
    rec = pd.DataFrame(rec)
    dele = pd.DataFrame(dele, columns=["row", "strategy", "k", "z_del"])
    summary, diffs = _deletion_summary(rec, dele, k_list, draws, n_boot)
    _text_report(ctx, rec, summary, diffs, word_sum, word_rows, min_rows, steps, k_list, draws)
    rec.to_csv(_out(ctx, "analysis") / "text_attribution_rows.csv", index=False)
    dele.to_csv(_out(ctx, "analysis") / "text_attribution_deletion.csv", index=False)
    _deletion_figure(summary, rec, _out(ctx, "figures") / "deletion.png")
    log("E12 written")
    return {"rows": rec, "deletion": summary, "differences": diffs}


def _deletion_summary(rec: pd.DataFrame, dele: pd.DataFrame, k_list, draws: int, n_boot: int):
    """Comprehensiveness (mean of d * (z_full - z_deleted), patient-level bootstrap CI) and test AUC after
    deletion, per strategy and k; random deletion averaged over its draws."""
    z = dele.pivot_table(index="row", columns=["strategy", "k"], values="z_del").reindex(rec.row)
    zf, d, y, g = rec.z_full.to_numpy(), rec.decision.to_numpy(), rec.y.to_numpy(), rec.subject_id.to_numpy()
    auc_full = roc_auc_score(y, zf) if 0 < y.sum() < len(y) else np.nan
    comp = {}
    rows = []
    for k in k_list:
        comp[("ig", k)] = d * (zf - z[("ig", k)].to_numpy())
        comp[("attention", k)] = d * (zf - z[("attention", k)].to_numpy())
        comp[("random", k)] = np.mean([d * (zf - z[(f"random{j}", k)].to_numpy()) for j in range(draws)], axis=0)
        for s in ("ig", "attention", "random"):
            cols = [s] if s != "random" else [f"random{j}" for j in range(draws)]
            aucs = [roc_auc_score(y, z[(c, k)].to_numpy()) if 0 < y.sum() < len(y) else np.nan for c in cols]
            rows.append({"strategy": s, "k": k, "comprehensiveness": float(comp[(s, k)].mean()),
                         "auc": float(np.mean(aucs)), "auc_full": auc_full})
    keys = list(comp)
    boot = cluster_bootstrap_means(np.column_stack([comp[key] for key in keys]), g, n_boot)
    for row in rows:
        row["ci"] = _ci(boot[:, keys.index((row["strategy"], row["k"]))])
    diffs = []
    for a, b in (("ig", "random"), ("attention", "random"), ("ig", "attention")):
        for k in k_list:
            ia, ib = keys.index((a, k)), keys.index((b, k))
            diffs.append({"pair": f"{a} − {b}", "k": k, "diff": float(comp[(a, k)].mean() - comp[(b, k)].mean()),
                          "ci": _ci(boot[:, ia] - boot[:, ib])})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def _text_report(ctx, rec, summary, diffs, word_sum, word_rows, min_rows, steps, k_list, draws) -> None:
    gap = (rec.ig_sum - (rec.z_full - rec.z_base)).abs()
    rel = gap / (rec.z_full - rec.z_base).abs().clip(lower=1e-6)
    roll_gap = (rec.z_rollout - rec.z_full).abs().max()
    md = ["# Text attribution and deletion test (E12)\n",
          f"MM-Trans (seed 0), {len(rec):,} fold-{EXPLAIN_FOLD} test rows. Integrated Gradients on the frozen token "
          f"states, tabular input fixed, baseline = the store's mean token state at every position, {steps} midpoint "
          "steps; a token's value is the sum over dimensions. Attention: rollout from the fusion [CLS] through the "
          "joint layers. Deletion: the top k candidate tokens (all text tokens but [CLS] and [SEP]) are masked out "
          "of attention; IG ranks tokens toward the model's own decision at its validation threshold (no label "
          f"used); random deletion is averaged over {draws} draws. Units: logit.\n",
          "## Completeness of Integrated Gradients\n",
          f"|Σ IG − (z(x) − z(baseline))|: median {gap.median():.4f}, 95th percentile {gap.quantile(0.95):.4f}; "
          f"relative to |z(x) − z(baseline)|: median {rel.median():.4f}, 95th percentile {rel.quantile(0.95):.4f}. "
          f"Rollout forward pass vs model logit: max gap {roll_gap:.1e}.\n",
          "## Comprehensiveness and AUC after deletion\n",
          "Comprehensiveness: mean over rows of d · (z_full − z_deleted), d = +1 when the model predicts stroke, "
          "−1 otherwise; 95% CI from patient-level bootstrap. Higher means the deleted tokens carried more of the "
          "decision.\n",
          "| Strategy | k | Comprehensiveness (95% CI) | Test AUC after deletion | ΔAUC vs full text |",
          "|---|---:|---|---:|---:|"]
    for r in summary.itertuples():
        md.append(f"| {r.strategy} | {r.k} | {r.comprehensiveness:+.3f} ({r.ci[0]:+.3f} to {r.ci[1]:+.3f}) | "
                  f"{r.auc:.4f} | {r.auc - r.auc_full:+.4f} |")
    md += ["", "| Difference | k | Δ comprehensiveness (95% CI) |", "|---|---:|---|"]
    for r in diffs.itertuples():
        md.append(f"| {r.pair} | {r.k} | {r.diff:+.3f} ({r.ci[0]:+.3f} to {r.ci[1]:+.3f}) |")
    faithful = all(r.ci[0] > 0 for r in diffs.itertuples() if r.pair == "ig − random")
    md += ["", f"Integrated Gradients {'is' if faithful else 'is not'} faithful by the protocol's criterion "
           "(comprehensiveness CI above random deletion at every k).\n",
           "## Share of |IG| on the radiology tokens\n",
           "| Class | Text | n | mean share |", "|---|---|---:|---:|"]
    av = np.select([(rec.has_radiology == 1) & (rec.has_clinical == 1), (rec.has_radiology == 0) & (rec.has_clinical == 1),
                    rec.has_clinical == 0], ["both streams", "no radiology report", "no clinical text"], "other")
    for y, cls in ((1, "stroke"), (0, "non-stroke")):
        for a in ("both streams", "no radiology report", "no clinical text"):
            s = rec[(rec.y == y) & (av == a)]
            if len(s):
                md.append(f"| {cls} | {a} | {len(s):,} | {s.share_radiology.mean():.3f} |")
    for y, cls, sign in ((1, "stroke", 1), (0, "non-stroke", -1)):
        n_cls = int((rec.y == y).sum())
        cand = [(w, v) for w, v in word_sum[y].items() if word_rows[y][w] >= min_rows and w not in STOP_WORDS
                and any(ch.isalnum() for ch in w)]
        top = sorted(cand, key=lambda wv: -sign * wv[1])[:20]
        md += ["", f"## Words {'toward' if sign > 0 else 'against'} stroke in {cls} rows\n",
               f"Total IG of the word over the {cls} rows divided by their number ({n_cls:,}); words in at least "
               f"{min_rows} rows.\n", "| Word | IG per row | rows with the word | mean IG where present |",
               "|---|---:|---:|---:|"]
        md += [f"| {w} | {v / max(n_cls, 1):+.4f} | {word_rows[y][w]:,} | {v / word_rows[y][w]:+.4f} |" for w, v in top]
    (_out(ctx, "tables") / "text_attribution.md").write_text("\n".join(md) + "\n")


def _deletion_figure(summary: pd.DataFrame, rec: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    labels = {"ig": "Integrated Gradients", "attention": "Attention rollout", "random": "Random"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for s, label in labels.items():
        q = summary[summary.strategy == s].sort_values("k")
        lo = np.array([c[0] for c in q.ci])
        hi = np.array([c[1] for c in q.ci])
        axes[0].errorbar(q.k, q.comprehensiveness, yerr=[q.comprehensiveness - lo, hi - q.comprehensiveness],
                         marker="o", ms=4, capsize=3, label=label)
        axes[1].plot(q.k, q.auc, marker="o", ms=4, label=label)
    axes[1].axhline(summary.auc_full.iloc[0], color="k", ls="--", lw=0.8, label="Full text")
    axes[0].set(xlabel="Tokens deleted per row (k)", ylabel="Comprehensiveness (logit)")
    axes[1].set(xlabel="Tokens deleted per row (k)", ylabel="Test AUC after deletion")
    for ax in axes:
        ax.set_xticks(sorted(summary.k.unique()))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# E13: error analysis and cases ---------------------------------------------------------------------------
def case_types(df: pd.DataFrame, confident: float = CASE_CONFIDENT_FP) -> dict[str, pd.Series]:
    """Boolean masks of the four case types over a frame with y, flag_<model> for CASE_MODELS and
    recal_mmtrans (MM-Trans recalibrated probability)."""
    f = {m: df[f"flag_{m}"].astype(bool) for m in CASE_MODELS}
    pos, neg = df.y == 1, df.y == 0
    anyf = np.logical_or.reduce([f[m] for m in CASE_MODELS])
    return {"caught_only_by_fusion": pos & f[MAIN] & ~f["strokeformer"] & ~f["catboost"],
            "text_false_alarm_suppressed": neg & f[report.TEXT_MAIN] & ~f[MAIN],
            "missed_by_all": pos & ~anyf,
            "confident_false_positive": neg & f[MAIN] & (df.recal_mmtrans >= confident)}


def _case_frame(preds: dict) -> pd.DataFrame:
    """Pooled test rows (seed 0): probability, flag and logit margin over the threshold of every case model,
    and the recalibrated MM-Trans probability."""
    out = None
    for m in CASE_MODELS:
        e = preds[m]
        p = e["pred"][e["pred"].seed == 0]
        thr = {s["fold"]: s["threshold"] for s in e["summaries"] if s.get("seed", 0) == 0}
        t = p[p.split == "test"].set_index("row")
        th = t.fold.map(thr).to_numpy()
        cols = pd.DataFrame({f"p_{m}": t.prob, f"flag_{m}": t.prob.to_numpy() >= th,
                             f"margin_{m}": logit_clipped(t.prob.to_numpy()) - logit_clipped(th)}, index=t.index)
        if out is None:
            out = t[["y", "fold", "subject_id"]].join(cols)
        else:
            out = out.join(cols, how="inner")
        if m == MAIN:
            rec = report.recalibrated_test({"pred": p}).set_index("row").prob
            out = out.join(rec.rename("recal_mmtrans"))
    return out


def run_cases(device: str = "cuda", log=print, ctx: Context | None = None, n_background: int = SHAP_BACKGROUND,
              n_samples: int = SHAP_SAMPLES, steps: int = IG_STEPS, confident: float = CASE_CONFIDENT_FP) -> dict:
    """E13: counts and characteristics of the four case types (table), and one fold-0 case per type with its
    explanations (results/analysis/cases.md: patient text, git-ignored)."""
    ctx = ctx or Context.get()
    preds = report.load_predictions(ctx.results)
    missing = [m for m in CASE_MODELS if m not in preds]
    if missing:
        raise FileNotFoundError(f"E13 needs {', '.join(missing)}")
    df = _case_frame(preds)
    types = case_types(df, confident)
    cohort = ctx.mimic.df
    labels = {k: v.format(confident=confident) for k, v in TYPE_LABELS.items()}
    md = ["# Error analysis (E13)\n",
          f"Pooled test rows of the 5 folds, seed 0, each model at its own validation threshold. Models: "
          f"{', '.join(EXPERIMENTS[m].display for m in CASE_MODELS)}. Recalibrated probability: Platt on the run's "
          "validation rows.\n",
          "| Group | n | radiology report % | clinical text % | age, median (IQR) | ischemic / ICH / SAH % | "
          "stroke code primary % |", "|---|---:|---:|---:|---|---|---:|"]
    groups = {"All strokes": df.y == 1, "All non-strokes": df.y == 0, **{labels[k]: v for k, v in types.items()}}
    for label, mask in groups.items():
        c = cohort.iloc[df.index[mask.to_numpy()].to_numpy()]
        if not len(c):
            md.append(f"| {label} | 0 | - | - | - | - | - |")
            continue
        q = c.age.quantile([0.25, 0.5, 0.75]).to_numpy()
        s = c[c.stroke == 1]
        sub = " / ".join(f"{100 * (s.stroke_subtype == t).mean():.0f}" for t in ("ischemic", "ich", "sah")) if len(s) else "-"
        prim = f"{100 * s.stroke_primary.mean():.0f}" if len(s) else "-"
        md.append(f"| {label} | {len(c):,} | {100 * c.has_radiology.mean():.1f} | {100 * c.has_clinical.mean():.1f} | "
                  f"{q[1]:.0f} ({q[0]:.0f}-{q[2]:.0f}) | {sub} | {prim} |")
    (_out(ctx, "tables") / "error_analysis.md").write_text("\n".join(md) + "\n")
    _write_cases(ctx, df, types, labels, preds, device, log, n_background, n_samples, steps)
    log("E13 written")
    return {"types": {k: int(v.sum()) for k, v in types.items()}, "table": df}


def _pick_cases(df: pd.DataFrame, types: dict, fold: int) -> dict:
    """One fold-0 row per type, the one with the largest margin of its kind."""
    margin = {
        "caught_only_by_fusion": df[f"margin_{MAIN}"] - df[["margin_strokeformer", "margin_catboost"]].max(axis=1),
        "text_false_alarm_suppressed": df[f"margin_{report.TEXT_MAIN}"] - df[f"margin_{MAIN}"],
        "missed_by_all": -df[[f"margin_{m}" for m in CASE_MODELS]].max(axis=1),
        "confident_false_positive": df.recal_mmtrans,
    }
    out = {}
    for k, mask in types.items():
        sel = mask & (df.fold == fold)
        if sel.any():
            out[k] = int(margin[k][sel].idxmax())
    return out


def _write_cases(ctx, df, types, labels, preds, device, log, n_background, n_samples, steps) -> None:
    te = _TextExplainer(ctx, device)
    picks = _pick_cases(df, types, te.fold.k)
    mod = modality_values(preds, "mmtrans_mdrop")
    mod = mod.set_index("row") if mod is not None else None
    names = te.prep.numeric + te.prep.categorical
    bn, boh = _shap_setup(ctx, te.fold, te.prep, te.A, n_background)
    bg = (torch.tensor(bn, device=device), torch.tensor(boh, device=device))
    cohort = ctx.mimic.df
    md = ["# Cases (E13)\n",
          "**Patient-level content under the PhysioNet data use agreement. Do not commit or share. Each case needs "
          "the user's approval before any public use; the excerpts must be checked for identifiers first.**\n"]
    for k, r in picks.items():
        i = te.pos[r]
        sv = mmtrans_tabular_shap(te.model, te.prep.cardinalities, te.store, np.array([r]), te.xn[i:i + 1],
                                  te.xc[i:i + 1], bg, n_samples, device, log)[0]
        _, _, _, ig, z_full, _ = te.ig(r, steps)
        d = 1 if 1 / (1 + np.exp(-z_full)) >= te.threshold else -1
        words, ww = te.words(r, ig)
        keep = [j for j, w in enumerate(words) if w and w.lower() not in STOP_WORDS and any(ch.isalnum() for ch in w)]
        top_w = sorted(keep, key=lambda j: -abs(ww[j]))[:8]
        ids = te.store.get_ids(r)
        cand = candidates(len(ids), te.sep(r))
        j0 = int(cand[np.argmax((d * ig)[cand])]) if len(cand) else 1
        excerpt = te.tok.decode(ids[max(1, j0 - 12):j0 + 13].tolist()).replace("\n", " ")[:200]
        c = cohort.iloc[r]
        probs = ", ".join(f"{EXPERIMENTS[m].display} {df.loc[r, f'p_{m}']:.3f}"
                          f"{' (flag)' if df.loc[r, f'flag_{m}'] else ''}" for m in CASE_MODELS)
        top_tab = np.argsort(-np.abs(sv))[:5]
        md += [f"## {labels[k]}\n",
               f"Cohort row {r}, fold {te.fold.k}; stroke = {int(c.stroke)} ({c.stroke_subtype}), age {c.age:.0f}, "
               f"radiology report {'present' if c.has_radiology else 'absent'}, clinical text "
               f"{'present' if c.has_clinical else 'absent'}.\n",
               f"Probabilities: {probs}; MM-Trans recalibrated {df.loc[r, 'recal_mmtrans']:.3f}.\n"]
        if mod is not None and r in mod.index:
            m = mod.loc[r]
            md.append(f"Modality Shapley values (dropout MM-Trans, mean over {int(m.seeds)} seeds): v(no text) "
                      f"{m.v_none:+.2f}, φ clinical {m.phi_clinical:+.2f}, φ radiology {m.phi_radiology:+.2f}.\n")
        md += ["Top tabular SHAP (MM-Trans): " + ", ".join(f"{names[j]} = {c[names[j]]} ({sv[j]:+.2f})" for j in top_tab)
               + "\n", "Top words by |IG|: " + ", ".join(f"'{words[j]}' {ww[j]:+.2f}" for j in top_w) + "\n",
               f"Excerpt around the token with the most IG toward the decision: \"{excerpt}\"\n"]
    if not picks:
        md.append("No case of any type in this fold.\n")
    (_out(ctx, "analysis") / "cases.md").write_text("\n".join(md) + "\n")
