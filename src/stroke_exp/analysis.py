"""Analyses of paper sections 6.2-6.3 on the trained models.

run_subgroups  informative missingness: stroke rate and model performance by text availability,
               recall by stroke subtype, and the fusion model evaluated with text streams removed
               at test time (placeholder instead of the stream).
run_shap       SHAP GradientExplainer on the tabular inputs of the cross-attention model (text of
               each patient held fixed), on the Strokeformer baseline, and CatBoost tree SHAP.
run_attention  cross-attention weights: attention mass per text segment, most attended words,
               and two case studies (paper Fig. 3) with the attention shift when one tabular
               feature is set to its training median.
All analyses use fold 0 models on fold 0 test rows unless stated otherwise.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MAIN_ENCODER, SEED
from .metrics import binary_metrics
from .runner import EXPERIMENTS, Context, _tab_arrays, build_nn
from .train import RowDataset, predict, retry_oom

FOLD = 0


def _out(ctx: "Context", sub: str) -> Path:
    p = Path(ctx.results) / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_model(ctx: Context, name: str, fold, prep, d_text):
    m = build_nn(EXPERIMENTS[name], prep, d_text)
    m.load_state_dict(torch.load(ctx.results / "checkpoints" / name / f"fold{fold.k}.pt", map_location="cpu"))
    return m.eval()


def _fold_preds(ctx: Context, name: str, k: int) -> tuple[pd.DataFrame, float]:
    p = ctx.pred_path(name, k)
    return pd.read_pickle(p), json.loads(p.with_suffix(".json").read_text())["threshold"]


# Subgroups and modality removal ----------------------------------------------------------------
SUBGROUP_MODELS = ["catboost", "strokeformer", f"text_{MAIN_ENCODER}", "concat", "medfuse", "mmtrans", "crossattn"]


def run_subgroups(device: str = "cuda", log=print, ctx: Context | None = None) -> str:
    ctx = ctx or Context.get()
    df = ctx.mimic.df
    lines = ["# Informative missingness and subgroups\n", "## Stroke rate by text availability (MIMIC-IV cohort)\n",
             "| Radiology report | Clinical text | Admissions | Stroke | Stroke % |", "|---|---|---:|---:|---:|"]
    for r in (1, 0):
        for c in (1, 0):
            s = df[(df.has_radiology == r) & (df.has_clinical == c)]
            if len(s):
                lines.append(f"| {'yes' if r else 'no'} | {'yes' if c else 'no'} | {len(s):,} | {int(s.stroke.sum()):,} | "
                             f"{100 * s.stroke.mean():.2f} |")
    lines += ["", "## Pooled test performance by subgroup (all 5 folds, each fold's own threshold)\n",
              "| Subgroup | n | stroke % | " + " | ".join(EXPERIMENTS[m].display for m in SUBGROUP_MODELS) + " |",
              "|---|---:|---:|" + "---:|" * len(SUBGROUP_MODELS)]
    preds = {}
    for m in SUBGROUP_MODELS:
        frames = []
        for f in ctx.folds:
            if not ctx.pred_path(m, f.k).exists():
                break
            p, thr = _fold_preds(ctx, m, f.k)
            p = p[p.split == "test"].copy()
            p["pred"] = p.prob >= thr
            frames.append(p)
        if len(frames) == len(ctx.folds):
            preds[m] = pd.concat(frames).set_index("row").sort_index()
    models = [m for m in SUBGROUP_MODELS if m in preds]
    groups = {
        "all": np.ones(len(df), bool),
        "radiology report present": df.has_radiology.to_numpy() == 1,
        "radiology report absent": df.has_radiology.to_numpy() == 0,
        "clinical text absent": df.has_clinical.to_numpy() == 0,
    }
    for gname, gmask in groups.items():
        rows = np.where(gmask)[0]
        y = df.stroke.to_numpy()[rows]
        cells = []
        for m in SUBGROUP_MODELS:
            if m not in preds or y.min() == y.max():
                cells.append("-")
                continue
            p = preds[m].loc[rows]
            mm = binary_metrics(y, p.prob.to_numpy(), 0.5)
            pr = p.pred.to_numpy()
            rec = (pr & (y == 1)).sum() / max(1, (y == 1).sum())
            prec = (pr & (y == 1)).sum() / max(1, pr.sum())
            cells.append(f"AUC {mm['auc']:.3f} / R {rec:.3f} / P {prec:.3f}")
        lines.append(f"| {gname} | {len(rows):,} | {100 * y.mean():.2f} | " + " | ".join(cells) + " |")
    lines += ["", "AUC / recall / precision; recall and precision at each fold's validation-selected threshold.", "",
              "## Recall by stroke subtype and by code position (pooled test)\n",
              "| Subgroup | n | " + " | ".join(EXPERIMENTS[m].display for m in models) + " |", "|---|---:|" + "---:|" * len(models)]
    pos = df[df.stroke == 1]
    for label, sel in [(f"subtype {s}", pos.stroke_subtype == s) for s in sorted(pos.stroke_subtype.unique())] + \
                      [("stroke code first", pos.stroke_primary == 1), ("stroke code secondary", pos.stroke_primary == 0)]:
        rows = pos.index[sel.to_numpy()].to_numpy()
        lines.append(f"| {label} | {len(rows):,} | " + " | ".join(f"{preds[m].loc[rows].pred.mean():.3f}" for m in models) + " |")
    # modality removal at test time
    lines += ["", "## Cross-attention model with text streams removed at test time (5 folds, mean ± sd)\n",
              "The trained model is evaluated on the same test rows with a stream replaced by its placeholder. "
              "'both removed' is the input every eICU row has.\n",
              "| Test-time text | AUC | AUPRC | F1 | Recall | Precision |", "|---|---|---|---|---|---|"]
    res = _modality_removal(ctx, device, log)
    for cond, rows in res.items():
        dfm = pd.DataFrame(rows)
        lines.append(f"| {cond} | " + " | ".join(f"{dfm[m].mean():.4f} ± {dfm[m].std(ddof=1):.4f}"
                                                for m in ("auc", "auprc", "f1", "recall", "precision")) + " |")
    text = "\n".join(lines) + "\n"
    (_out(ctx, "tables") / "subgroups.md").write_text(text)
    log("subgroups written")
    return text


def _modality_removal(ctx: Context, device, log) -> dict:
    """Evaluate the trained cross-attention models with the radiology stream, the clinical stream,
    or both replaced by placeholders (stores of the 'clinical' and 'radiology' variants, and the
    eICU store for both-removed)."""
    name = "crossattn"
    conds = {"full text": ("both", "mimic"), "radiology removed": ("clinical", "mimic"),
             "clinical removed": ("radiology", "mimic"), "both removed": ("both", "eicu")}
    out = defaultdict(list)
    for fold in ctx.folds:
        if not (ctx.results / "checkpoints" / name / f"fold{fold.k}.pt").exists():
            continue
        prep, A = _tab_arrays(ctx, fold)
        thr = json.loads(ctx.pred_path(name, fold.k).with_suffix(".json").read_text())["threshold"]
        y = ctx.mimic.y[fold.test]
        for cond, (variant, cohort) in conds.items():
            store = ctx.store(MAIN_ENCODER, variant, ctx.mimic if cohort == "mimic" else ctx.eicu)
            model = _load_model(ctx, name, fold, prep, store.hidden).to(device)
            rows = fold.test if cohort == "mimic" else np.zeros(len(fold.test), dtype=np.int64)
            p = predict(model, RowDataset(*A["test"], y, store, rows), device)
            out[cond].append(binary_metrics(y, p, thr))
        log(f"  modality removal fold {fold.k} done")
    return out


# SHAP ------------------------------------------------------------------------------------------
class _OneHotTabular(nn.Module):
    """Strokeformer encoder fed with one-hot categoricals (differentiable inputs for SHAP)."""

    def __init__(self, encoder, cards):
        super().__init__()
        self.encoder = encoder
        self.cards = cards

    def pooled(self, x_num, x_oh):
        tokens = self.encoder.feature_tokens_onehot(x_num, x_oh, self.cards)
        return self.encoder.from_feature_tokens(tokens)[0]


class _CrossAttnShap(nn.Module):
    """Cross-attention model as a function of the tabular inputs, with one patient's text fixed.
    The text keys and values are projected once per patient and broadcast over the batch (the
    nn.MultiheadAttention computation written out), so a batch of perturbed tabular inputs costs
    no copy of the text."""

    def __init__(self, model, cards):
        super().__init__()
        self.m = model
        self.tab = _OneHotTabular(model.encoder, cards)
        mha = model.cross.attn
        assert mha._qkv_same_embed_dim and mha.in_proj_bias is not None and mha.batch_first
        self.d, self.h = mha.embed_dim, mha.num_heads
        self.ctx = None
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def set_text(self, tokens: torch.Tensor):
        h, pool = self.m.text(tokens[None])
        mha, d, H = self.m.cross.attn, self.d, self.h
        W, bias = mha.in_proj_weight, mha.in_proj_bias
        k = F.linear(h[0], W[d:2 * d], bias[d:2 * d]).view(-1, H, d // H).transpose(0, 1)  # [H, L, dh]
        v = F.linear(h[0], W[2 * d:], bias[2 * d:]).view(-1, H, d // H).transpose(0, 1)
        self.ctx = (k, v, pool)

    def forward(self, x_num, x_oh):
        k, v, pool = self.ctx
        mha, d, H = self.m.cross.attn, self.d, self.h
        b = len(x_num)
        h_tab = self.m.project_tab(self.tab.pooled(x_num, x_oh))
        q = F.linear(h_tab, mha.in_proj_weight[:d], mha.in_proj_bias[:d]).view(b, H, 1, d // H)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d // H), dim=-1)  # [b, H, 1, L]
        a = mha.out_proj((att @ v).reshape(b, d))
        z = torch.cat([self.m.norm(h_tab + a), pool.expand(b, -1)], dim=1)
        return self.m.head(z)


class _TabShap(nn.Module):
    def __init__(self, model, cards):
        super().__init__()
        self.m = model
        self.tab = _OneHotTabular(model.encoder, cards)

    def forward(self, x_num, x_oh):
        return self.m.head(self.tab.pooled(x_num, x_oh))


def _one_hot(x_cat: np.ndarray, cards: list[int]) -> np.ndarray:
    return np.concatenate([np.eye(c, dtype=np.float32)[x_cat[:, j]] for j, c in enumerate(cards)], axis=1)


def _fold_cat(sv_oh: np.ndarray, cards: list[int]) -> np.ndarray:
    out, off = [], 0
    for c in cards:
        out.append(sv_oh[:, off:off + c].sum(1))
        off += c
    return np.stack(out, 1)


def _squeeze(sv):
    a = np.asarray(sv)
    return a.reshape(a.shape[0], -1) if a.ndim > 2 else a


def run_shap(device: str = "cuda", log=print, n_explain: int = 1000, n_background: int = 200,
             nsamples: int = 200, ctx: Context | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    ctx = ctx or Context.get()
    fold = ctx.folds[FOLD]
    prep, A = _tab_arrays(ctx, fold)
    cards = prep.cardinalities
    names = prep.numeric + prep.categorical
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(fold.test), size=min(n_explain, len(fold.test)), replace=False))
    bgp = rng.choice(len(fold.train), size=min(n_background, len(fold.train)), replace=False)
    xn, xc = A["test"][0][pick], A["test"][1][pick]
    bg = [torch.tensor(A["train"][0][bgp], device=device), torch.tensor(_one_hot(A["train"][1][bgp], cards), device=device)]
    raw = ctx.mimic.df.iloc[fold.test[pick]][names].copy()
    raw_vals = np.column_stack([raw[c].astype(float).to_numpy() for c in prep.numeric] + [xc[:, j] for j in range(len(cards))])
    results = {}

    # cross-attention model, each patient's own text fixed
    store = ctx.store(MAIN_ENCODER, "both", ctx.mimic)
    model = _load_model(ctx, "crossattn", fold, prep, store.hidden).to(device)
    wrap = _CrossAttnShap(model, cards).to(device).eval()
    oh = _one_hot(xc, cards)
    # the explainer calls the model once at construction: give it a text context first; and check
    # the wrapper reproduces the model's own logits on a few patients
    for i in range(min(5, len(pick))):
        tok = torch.tensor(np.asarray(store.get(int(fold.test[pick[i]])), dtype=np.float32), device=device)
        wrap.set_text(tok)
        with torch.no_grad():
            mine = wrap(torch.tensor(xn[i:i + 1], device=device), torch.tensor(oh[i:i + 1], device=device)).item()
            ref = model({"x_num": torch.tensor(xn[i:i + 1], device=device),
                         "x_cat": torch.tensor(xc[i:i + 1], device=device).long(), "tokens": tok[None],
                         "mask": torch.ones(1, len(tok), dtype=torch.bool, device=device)}).item()
        if abs(mine - ref) > 1e-3 * max(1.0, abs(ref)):
            raise AssertionError(f"SHAP wrapper logit {mine} != model logit {ref}")
    expl = shap.GradientExplainer(wrap, bg, batch_size=16)
    sv = np.zeros((len(pick), len(names)))
    for i, r in enumerate(fold.test[pick]):
        wrap.set_text(torch.tensor(np.asarray(store.get(int(r)), dtype=np.float32), device=device))
        torch.manual_seed(SEED + i)
        s = retry_oom(lambda: expl.shap_values(
            [torch.tensor(xn[i:i + 1], device=device), torch.tensor(oh[i:i + 1], device=device)],
            nsamples=nsamples, rseed=SEED + i), log)
        sv[i, :len(prep.numeric)] = _squeeze(s[0])[0]
        sv[i, len(prep.numeric):] = _fold_cat(_squeeze(s[1]), cards)[0]
        if (i + 1) % 200 == 0:
            log(f"  SHAP cross-attention {i + 1}/{len(pick)}")
    results["crossattn"] = sv

    # Strokeformer baseline (tabular only)
    sf = _load_model(ctx, "strokeformer", fold, prep, None).to(device)
    wrap2 = _TabShap(sf, cards).to(device).eval()
    s = shap.GradientExplainer(wrap2, bg).shap_values([torch.tensor(xn, device=device), torch.tensor(oh, device=device)],
                                                      nsamples=nsamples, rseed=SEED)
    results["strokeformer"] = np.concatenate([_squeeze(s[0]), _fold_cat(_squeeze(s[1]), cards)], axis=1)

    # CatBoost (exact tree SHAP)
    from catboost import Pool
    cb = pd.read_pickle(ctx.results / "checkpoints" / "catboost" / f"fold{fold.k}.pkl")["model"]
    X = pd.DataFrame(xn, columns=prep.numeric)
    for j, c in enumerate(prep.categorical):
        X[c] = xc[:, j]
    cs = cb.get_feature_importance(Pool(X, cat_features=list(range(len(prep.numeric), len(names)))), type="ShapValues")
    results["catboost"] = cs[:, :-1]

    figs = _out(ctx, "figures")
    rows = []
    for key, sv in results.items():
        shap.summary_plot(sv, raw_vals, feature_names=names, max_display=15, show=False, plot_size=(8, 6))
        plt.title(f"SHAP, {EXPERIMENTS[key].display} (fold {FOLD} test, n={len(pick)})", fontsize=10)
        plt.tight_layout()
        plt.savefig(figs / f"shap_{key}.png", dpi=150)
        plt.close("all")
        imp = np.abs(sv).mean(0)
        for n_, v in zip(names, imp):
            rows.append({"model": key, "feature": n_, "mean_abs_shap": float(v)})
    imp = pd.DataFrame(rows).pivot(index="feature", columns="model", values="mean_abs_shap")
    imp = imp.sort_values("crossattn", ascending=False)
    # grouped as in the paper's figure
    groups = {"GCS": [c for c in names if c.startswith("gcs_")], "Age": ["age"], "Systolic BP": ["sbp_max", "sbp_mean"],
              "Diastolic BP": ["dbp_max", "dbp_mean"], "Heart rate": ["hr_max", "hr_mean", "hr_min"],
              "Glucose": ["glucose_max", "glucose_min", "glucose_mean"], "SpO2": ["spo2_min", "spo2_mean"]}
    grouped = {k: {m: float(np.abs(results[m][:, [names.index(c) for c in cols]].sum(1)).mean()) for m in results}
               for k, cols in groups.items()}
    md = ["# SHAP feature attribution (fold 0 test sample)\n",
          f"{len(pick)} test rows; GradientExplainer with {n_background} training rows as background and "
          f"{nsamples} samples per row. For the cross-attention model each row's own text is held fixed, so the "
          "values attribute the logit to the tabular inputs given the text. Units: logit.\n",
          "## Mean |SHAP| per feature\n", imp.round(4).to_markdown(), "",
          "## Mean over rows of |sum of the group's SHAP values| per clinical group\n",
          pd.DataFrame(grouped).T.round(4).to_markdown(), "",
          "## Direction (Spearman correlation between feature value and its SHAP value, cross-attention model)\n",
          "| Feature | rho |", "|---|---:|"]
    from scipy.stats import spearmanr
    for c in imp.index[:12]:
        j = names.index(c)
        rho = spearmanr(raw_vals[:, j], results["crossattn"][:, j], nan_policy="omit").statistic
        md.append(f"| {c} | {rho:+.2f} |")
    (_out(ctx, "tables") / "shap.md").write_text("\n".join(md) + "\n")
    np.savez_compressed(_out(ctx, "analysis") / "shap_values.npz", names=np.array(names), rows=fold.test[pick],
                        raw=raw_vals, **results)
    log("SHAP written")
    return results


# Attention -------------------------------------------------------------------------------------
def _words(tokens: list[str], weights: np.ndarray, start: int, stop: int):
    """Merge sub-word tokens into words; a word's weight is the sum of its pieces. Handles byte-level
    BPE ('Ġ' marks a new word) and WordPiece ('##' marks a continuation)."""
    bpe = any(t.startswith("Ġ") for t in tokens)
    words, w = [], []
    for i in range(start, stop):
        t = tokens[i]
        piece = t[1:] if t.startswith("Ġ") else (t[2:] if t.startswith("##") else t)
        if bpe:
            new = (t.startswith("Ġ") or not words or not piece or not piece[0].isalnum()
                   or not words[-1] or not words[-1][-1].isalnum())
        else:
            new = not t.startswith("##") or not words
        if new:
            words.append(piece)
            w.append(weights[i])
        else:
            words[-1] += piece
            w[-1] += weights[i]
    return words, np.asarray(w)


def _segments(store, row: int) -> tuple[int, int]:
    """(first [SEP] position, length): clinical tokens are 1..sep-1, radiology sep+1..len-2."""
    return int(store.sep_pos[store.row_seq[row]]), store.seq_len(row)


@torch.no_grad()
def _attention_rows(model, store, rows, A_split, device, batch=48):
    out = []
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]
        toks = [np.asarray(store.get(int(i)), dtype=np.float32) for i in r]
        L = max(map(len, toks))
        t = torch.zeros(len(r), L, store.hidden)
        m = torch.zeros(len(r), L, dtype=torch.bool)
        for j, x in enumerate(toks):
            t[j, :len(x)] = torch.from_numpy(x)
            m[j, :len(x)] = True
        b = {"x_num": torch.tensor(A_split[0][s:s + batch], device=device),
             "x_cat": torch.tensor(A_split[1][s:s + batch], device=device), "tokens": t.to(device), "mask": m.to(device)}
        logit, w = model(b, return_attention=True)
        for j in range(len(r)):
            out.append((float(torch.sigmoid(logit[j])), w[j, :, :len(toks[j])].cpu().numpy()))
    return out


def run_attention(device: str = "cuda", log=print, n_top: int = 30, ctx: Context | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer

    ctx = ctx or Context.get()
    fold = ctx.folds[FOLD]
    prep, A = _tab_arrays(ctx, fold)
    store = ctx.store(MAIN_ENCODER, "both", ctx.mimic)
    tok = AutoTokenizer.from_pretrained(store.meta["hf_id"])
    model = _load_model(ctx, "crossattn", fold, prep, store.hidden).to(device)
    rows = fold.test
    att = _attention_rows(model, store, rows, A["test"], device)
    y = ctx.mimic.y[rows]
    df = ctx.mimic.df
    pred, thr = _fold_preds(ctx, "crossattn", fold.k)
    sf, sf_thr = _fold_preds(ctx, "strokeformer", fold.k)
    p_ca = pred[pred.split == "test"].set_index("row").prob
    p_sf = sf[sf.split == "test"].set_index("row").prob

    # segment mass and word statistics
    seg = []
    word_mass = {1: Counter(), 0: Counter()}
    word_count = {1: Counter(), 0: Counter()}
    for (prob, w), r, yy in zip(att, rows, y):
        wm = w.mean(0)
        sep, L = _segments(store, int(r))
        seg.append({"row": r, "y": yy, "has_rad": df.has_radiology.iat[r], "has_clin": df.has_clinical.iat[r],
                    "cls": wm[0], "clinical": wm[1:sep].sum(), "radiology": wm[sep + 1:L - 1].sum(),
                    "sep": wm[sep] + wm[L - 1], "max_token": wm.max(), "entropy": float(-(wm * np.log(wm + 1e-12)).sum())})
        ids = store.get_ids(int(r))
        tokens = tok.convert_ids_to_tokens(ids.tolist())
        words, ww = _words(tokens, wm, 1, L - 1)
        for word, v in zip(words, ww):
            if word and word not in ("[SEP]", "[MASK]", "clinical", "radiology", ":"):
                word_mass[int(yy)][word.lower()] += v
                word_count[int(yy)][word.lower()] += 1
    seg = pd.DataFrame(seg)
    md = ["# Cross-attention analysis (fold 0 test rows)\n",
          "Attention of the tabular query over the text tokens, averaged over heads.\n",
          "## Attention mass per text segment\n",
          "| Group | n | [CLS] | clinical tokens | radiology tokens | [SEP] tokens | entropy |", "|---|---:|---:|---:|---:|---:|---:|"]
    for label, sel in [("stroke, radiology present", (seg.y == 1) & (seg.has_rad == 1)),
                       ("stroke, radiology absent", (seg.y == 1) & (seg.has_rad == 0)),
                       ("non-stroke, radiology present", (seg.y == 0) & (seg.has_rad == 1)),
                       ("non-stroke, radiology absent", (seg.y == 0) & (seg.has_rad == 0))]:
        s = seg[sel]
        md.append(f"| {label} | {len(s):,} | {s.cls.mean():.3f} | {s.clinical.mean():.3f} | {s.radiology.mean():.3f} | "
                  f"{s.sep.mean():.3f} | {s.entropy.mean():.2f} |")
    md += ["", "Radiology tokens of rows without a report are the placeholder 'radiology: no radiology report'.", ""]
    for yy, label in ((1, "stroke"), (0, "non-stroke")):
        n_rows = int((y == yy).sum())
        top = sorted(word_mass[yy].items(), key=lambda kv: -kv[1])[:n_top]
        md += [f"## Words with the most attention, {label} rows (total attention / rows)\n", "| Word | attention per row | rows with word |",
               "|---|---:|---:|"]
        md += [f"| {w} | {v / n_rows:.4f} | {word_count[yy][w]:,} |" for w, v in top]
        md.append("")

    # case studies: tabular model wrong, fusion right
    cases = {}
    d = pd.DataFrame({"row": rows, "y": y, "p_ca": p_ca.loc[rows].to_numpy(), "p_sf": p_sf.loc[rows].to_numpy(),
                      "sbp": df.sbp_max.to_numpy()[rows], "hr": df.hr_max.to_numpy()[rows],
                      "gcs_v": df.gcs_verbal_min.to_numpy()[rows]})
    c1 = d[(d.y == 1) & (d.p_sf < sf_thr) & (d.p_ca >= thr) & (d.sbp >= 160)]
    c2 = d[(d.y == 0) & (d.p_sf >= sf_thr) & (d.p_ca < thr)]
    if len(c1):
        cases["case1_missed_by_tabular"] = c1.loc[(c1.p_ca - c1.p_sf).idxmax()]
    if len(c2):
        cases["case2_false_alarm_suppressed"] = c2.loc[(c2.p_sf - c2.p_ca).idxmax()]
    md += ["## Case studies\n", f"Cases where the Strokeformer baseline (threshold {sf_thr:.3f}) is wrong and the "
           f"cross-attention model (threshold {thr:.3f}) is right; the largest probability change is shown. "
           f"Counts in fold 0 test: stroke missed by Strokeformer but caught (SBP >= 160): {len(c1)}; "
           f"false alarms of Strokeformer suppressed: {len(c2)}.\n"]
    feats = ["age", "sbp_max", "hr_max", "glucose_max", "gcs_verbal_min", "gcs_motor_min"]
    figs = _out(ctx, "figures")
    for key, c in cases.items():
        r = int(c.row)
        j = int(np.where(rows == r)[0][0])
        prob, w = att[j]
        sep, L = _segments(store, r)
        tokens = tok.convert_ids_to_tokens(store.get_ids(r).tolist())
        wm = w.mean(0)
        words, ww = _words(tokens, wm, 1, L - 1)
        top = np.argsort(-ww)[:12]
        top = np.sort(top)
        # attention shift when one feature is set to its training median (standardised value of the median)
        base_num, base_cat = A["test"][0][j:j + 1], A["test"][1][j:j + 1]
        shifts = []
        for f_ in feats:
            xn = base_num.copy()
            k = prep.numeric.index(f_)
            xn[0, k] = (prep.medians_[f_] - prep.means_[f_]) / prep.stds_[f_]
            _, w2 = _attention_rows(model, store, np.array([r]), (xn, base_cat), device)[0]
            _, ww2 = _words(tokens, w2.mean(0), 1, L - 1)
            shifts.append(ww[top] - ww2[top])
        raw = df.iloc[r]
        md += [f"### {key.replace('_', ' ')}\n",
               f"hadm_id {raw.hadm_id}, stroke={int(raw.stroke)} ({raw.stroke_subtype}), age {raw.age:.0f}, SBP max "
               f"{raw.sbp_max:.0f}, HR max {raw.hr_max:.0f}, GCS verbal min {raw.gcs_verbal_min}, radiology report "
               f"{'present' if raw.has_radiology else 'absent'}. Strokeformer p={c.p_sf:.3f}, cross-attention p={c.p_ca:.3f}.\n",
               "Most attended words (attention averaged over heads, in text order): " +
               ", ".join(f"'{words[i]}' {ww[i]:.3f}" for i in top) + "\n",
               f"Attention on clinical tokens {wm[1:sep].sum():.3f}, radiology tokens {wm[sep + 1:L - 1].sum():.3f}.\n"]
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), gridspec_kw={"height_ratios": [w.shape[0] + 1, len(feats)]})
        heads = np.vstack([np.array([_words(tokens, w[h], 1, L - 1)[1][top] for h in range(w.shape[0])]), ww[top][None]])
        im = axes[0].imshow(heads, cmap="Blues", aspect="auto")
        axes[0].set_yticks(range(heads.shape[0]), [f"head {h + 1}" for h in range(w.shape[0])] + ["mean"])
        axes[0].set_xticks(range(len(top)), [words[i][:18] for i in top], rotation=40, ha="right", fontsize=8)
        fig.colorbar(im, ax=axes[0], label="attention")
        sh = np.array(shifts)
        lim = np.abs(sh).max() or 1
        im2 = axes[1].imshow(sh, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        axes[1].set_yticks(range(len(feats)), [f"{f_} ({raw[f_]:.0f})" for f_ in feats])
        axes[1].set_xticks(range(len(top)), [words[i][:18] for i in top], rotation=40, ha="right", fontsize=8)
        fig.colorbar(im2, ax=axes[1], label="attention(actual) - attention(feature at median)")
        axes[0].set_title(f"{key.replace('_', ' ')}: stroke={int(raw.stroke)}, p tabular {c.p_sf:.2f} -> p fusion {c.p_ca:.2f}",
                          fontsize=10)
        fig.tight_layout()
        fig.savefig(figs / f"attention_{key}.png", dpi=150)
        plt.close(fig)
        txt = tok.decode(store.get_ids(r)[1:L - 1].tolist())
        md += ["<details><summary>model input text</summary>\n", "```", txt[:4000], "```", "</details>\n"]
    (_out(ctx, "tables") / "attention.md").write_text("\n".join(md) + "\n")
    seg.to_csv(_out(ctx, "analysis") / "attention_segments.csv", index=False)
    log("attention analysis written")
    return {"segments": seg, "cases": cases}
