"""Supplement material (specs/03, "Supplement material"). CPU only, from the built cohorts and saved runs.

run_predictors  characteristics and every predictor, MIMIC-IV vs eICU, with standardised mean differences
run_flow        flow diagram of both cohorts and the analysis sets
run_sets        participants and events in every analysis set (CV folds, temporal split, eICU)
run_sites       eICU heterogeneity across hospitals: per-hospital AUC, random-effects pooling
run_hyper       configuration, selected hyperparameters, best epochs and training time
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from . import classic, report, textbase
from .config import (CI_LEVEL, ENCODERS, LATE_WEIGHTS, MAIN_ENCODER, MODALITY_DROPOUT, SEED, SELECTION_TIE, SETTINGS,
                     SITE_MIN_CLASS, SMD_SHIFT)
from .data import load_temporal_split
from .metrics import delong_auc_variance
from .runner import EXPERIMENTS, SINGLE_SEED_FAMILIES, Context

SITE_MODELS = ["catboost", "strokeformer", "mmtrans_mdrop", "catboost_tfidf_mdrop"]
SITE_PAIR = ("mmtrans_mdrop", "catboost")  # paired per-hospital view: A - B


def _out(ctx: Context, sub: str) -> Path:
    p = Path(ctx.results) / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# Statistics ---------------------------------------------------------------------------------------------
def smd(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference of a against b (pooled SD of the two groups)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


def smd_proportion(p_a: float, p_b: float) -> float:
    sd = np.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / 2)
    return float((p_a - p_b) / sd) if sd > 0 else 0.0


def random_effects(est: np.ndarray, var: np.ndarray) -> dict:
    """DerSimonian-Laird random-effects pooling: estimate, SE, CI, prediction interval (t, k - 2 df), tau², I²."""
    est, var = np.asarray(est, dtype=float), np.asarray(var, dtype=float)
    k = len(est)
    w = 1 / var
    fixed = np.sum(w * est) / np.sum(w)
    q = float(np.sum(w * (est - fixed) ** 2))
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (var + tau2)
    mu = float(np.sum(ws * est) / np.sum(ws))
    se = float(np.sqrt(1 / np.sum(ws)))
    z = stats.norm.ppf(1 - (1 - CI_LEVEL) / 2)
    half = stats.t.ppf(1 - (1 - CI_LEVEL) / 2, k - 2) * np.sqrt(tau2 + se ** 2) if k >= 3 else np.nan
    return {"estimate": mu, "se": se, "ci": (mu - z * se, mu + z * se), "pi": (mu - half, mu + half),
            "tau2": tau2, "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0, "q": q, "k": k}


# Predictors ---------------------------------------------------------------------------------------------
def _levels(s: pd.Series) -> pd.Series:
    """Categorical values as strings; integer-valued numbers without a decimal point; missing kept as NaN."""
    out = s.astype(object).where(s.notna())
    if pd.api.types.is_numeric_dtype(s):
        out = s.map(lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else (str(v) if pd.notna(v) else np.nan))
    return out


def _iqr(x: pd.Series, digits: int = 1) -> str:
    q = x.dropna().quantile([0.25, 0.5, 0.75]).to_numpy()
    return f"{q[1]:.{digits}f} [{q[0]:.{digits}f}, {q[2]:.{digits}f}]" if len(x.dropna()) else "-"


def _characteristics(df: pd.DataFrame) -> dict:
    pos = df[df.stroke == 1]
    out = {"Admissions": f"{len(df):,}", "Patients": f"{df.subject_id.nunique():,}",
           "Hospitals": f"{df.hospitalid.nunique():,}" if "hospitalid" in df else "1",
           "Stroke, n (%)": f"{int(df.stroke.sum()):,} ({100 * df.stroke.mean():.2f})"}
    for t in ("ischemic", "ich", "sah", "unspecified"):
        out[f"Stroke subtype {t}, % of strokes"] = f"{100 * (pos.stroke_subtype == t).mean():.1f}" if len(pos) else "-"
    out["Stroke code in first position, % of strokes"] = f"{100 * pos.stroke_primary.mean():.1f}" if len(pos) else "-"
    out["Age, median [IQR]"] = _iqr(df.age, 0)
    out["Female, %"] = f"{100 * (df.gender == 'F').mean():.1f}"
    if "first_careunit" in df:
        out["Neuro ICU, %"] = f"{100 * df.first_careunit.astype(str).str.contains('Neuro').mean():.1f}"
    out["Clinical text, %"] = f"{100 * df.has_clinical.mean():.1f}"
    out["Neuro-imaging report, %"] = f"{100 * df.has_radiology.mean():.1f}"
    if "anchor_year_group" in df:
        out["Years"] = ", ".join(sorted(df.anchor_year_group.dropna().astype(str).unique()))
    return out


def run_predictors(device: str | None = None, log=print, ctx: Context | None = None) -> pd.DataFrame:
    """Characteristics and predictors of MIMIC-IV and eICU (raw values), with SMD eICU vs MIMIC-IV."""
    ctx = ctx or Context.get()
    m, e = ctx.mimic.df, ctx.eicu.df
    cm, ce = _characteristics(m), _characteristics(e)
    md = ["# Cohorts and predictors: MIMIC-IV (development) vs eICU (external)\n",
          "Raw values as built (before per-fold preprocessing). SMD: standardised mean difference, eICU minus "
          f"MIMIC-IV, over the pooled SD; |SMD| > {SMD_SHIFT} is marked as a shift. eICU has no free text.\n",
          "## Characteristics\n", "| Characteristic | MIMIC-IV | eICU |", "|---|---|---|"]
    md += [f"| {k} | {cm.get(k, '-')} | {ce.get(k, '-')} |" for k in dict.fromkeys(list(cm) + list(ce))]
    rows = []
    md += ["", "## Numeric predictors\n",
           "| Feature | MIMIC-IV median [IQR] | MIMIC-IV missing % | eICU median [IQR] | eICU missing % | SMD | shift |",
           "|---|---|---:|---|---:|---:|---|"]
    for f in ctx.mimic.numeric:
        a, b = e[f].astype(float), m[f].astype(float)
        d = smd(a.dropna(), b.dropna()) if a.notna().sum() > 1 and b.notna().sum() > 1 else np.nan
        rows.append({"feature": f, "level": "", "mimic": b.median(), "eicu": a.median(), "smd": d,
                     "missing_mimic": b.isna().mean(), "missing_eicu": a.isna().mean()})
        md.append(f"| {f} | {_iqr(b)} | {100 * b.isna().mean():.1f} | {_iqr(a)} | {100 * a.isna().mean():.1f} | "
                  f"{d:+.2f} | {'yes' if abs(d) > SMD_SHIFT else ''} |")
    md += ["", "## Categorical predictors (% of admissions; missing as its own level)\n",
           "| Feature | Level | MIMIC-IV % | eICU % | SMD | shift |", "|---|---|---:|---:|---:|---|"]
    for f in ctx.mimic.categorical:
        lm, le = _levels(m[f]), _levels(e[f])
        levels = sorted(set(lm.dropna()) | set(le.dropna()))
        if lm.isna().any() or le.isna().any():
            levels.append("missing")
        for lv in levels:
            pm = float(lm.isna().mean()) if lv == "missing" else float((lm == lv).mean())
            pe = float(le.isna().mean()) if lv == "missing" else float((le == lv).mean())
            d = smd_proportion(pe, pm)
            rows.append({"feature": f, "level": lv, "mimic": pm, "eicu": pe, "smd": d})
            md.append(f"| {f} | {lv} | {100 * pm:.1f} | {100 * pe:.1f} | {d:+.2f} | {'yes' if abs(d) > SMD_SHIFT else ''} |")
    t = pd.DataFrame(rows)
    shifted = t[t.smd.abs() > SMD_SHIFT]
    md += ["", f"{shifted.feature.nunique()} of {len(ctx.mimic.numeric) + len(ctx.mimic.categorical)} predictors have "
           f"at least one |SMD| > {SMD_SHIFT}: {', '.join(dict.fromkeys(shifted.feature))}.\n"]
    (_out(ctx, "tables") / "predictors.md").write_text("\n".join(md) + "\n")
    log("predictors written")
    return t


# Flow and analysis sets ---------------------------------------------------------------------------------
def _flow(processed_dir: Path, name: str) -> list[dict]:
    return json.loads((Path(processed_dir) / name / "build_report.json").read_text())["stats"]["flow"]


def _set_row(analysis: str, part: str, df: pd.DataFrame) -> dict:
    return {"analysis": analysis, "part": part, "n": len(df), "patients": df.subject_id.nunique(),
            "stroke": int(df.stroke.sum()), "stroke_pct": 100 * df.stroke.mean() if len(df) else np.nan}


def analysis_sets(ctx: Context) -> pd.DataFrame:
    df = ctx.mimic.df
    rows = []
    for f in ctx.folds:
        for part in ("train", "val", "test"):
            rows.append(_set_row(f"CV fold {f.k}", part, df.iloc[getattr(f, part)]))
    try:
        t = load_temporal_split(ctx.mimic, ctx.processed_dir)
        for part in ("train", "val", "test"):
            rows.append(_set_row("Temporal split", part, df.iloc[getattr(t, part)]))
    except FileNotFoundError:
        pass
    rows.append(_set_row("eICU external", "test", ctx.eicu.df))
    return pd.DataFrame(rows)


def run_sets(device: str | None = None, log=print, ctx: Context | None = None) -> pd.DataFrame:
    ctx = ctx or Context.get()
    sets = analysis_sets(ctx)
    md = ["# Participants and events per analysis set\n",
          "CV: 5 folds grouped by patient, each with an inner validation split; temporal split: train and validation "
          "from the earlier anchor-year groups, test from the last (E7); eICU: the whole cohort as an external test "
          "set (no text).\n",
          "| Analysis | Part | Admissions | Patients | Strokes | Stroke % |", "|---|---|---:|---:|---:|---:|"]
    md += [f"| {r.analysis} | {r.part} | {r.n:,} | {r.patients:,} | {r.stroke:,} | {r.stroke_pct:.2f} |"
           for r in sets.itertuples()]
    (_out(ctx, "tables") / "analysis_sets.md").write_text("\n".join(md) + "\n")
    log("analysis sets written")
    return sets


def run_flow(device: str | None = None, log=print, ctx: Context | None = None) -> None:
    """Flow diagram: each cohort's build steps with the exclusions, the final cohort and its analysis sets."""
    ctx = ctx or Context.get()
    plt = _plt()
    sets = analysis_sets(ctx)
    cols = [("MIMIC-IV 3.1 + MIMIC-IV-Note 2.2 (development)", _flow(ctx.processed_dir, ctx.mimic.name), ctx.mimic.df),
            ("eICU-CRD 2.0 (external)", _flow(ctx.processed_dir, ctx.eicu.name), ctx.eicu.df)]
    n_steps = max(len(flow) for _, flow, _ in cols)
    fig, ax = plt.subplots(figsize=(12, 2.4 + 1.1 * n_steps))
    ax.set_axis_off()
    y_min = 1.0
    box = dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=0.8)
    xbox = dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="grey", lw=0.6)
    for j, (title, flow, df) in enumerate(cols):
        x = 0.22 + 0.5 * j
        ax.text(x, 0.97, title, ha="center", va="center", fontsize=10, fontweight="bold")
        y = 0.89
        prev = None
        for step in flow:
            if prev is not None:
                ax.annotate("", (x, y + 0.03), (x, y + 0.085), arrowprops=dict(arrowstyle="->", lw=0.8))
                if prev - step["n"] > 0:
                    ax.text(x + 0.05, y + 0.058, f"excluded {prev - step['n']:,}", ha="left", va="center",
                            fontsize=7.5, bbox=xbox)
            ax.text(x, y, f"{step['step']}\nn = {step['n']:,}", ha="center", va="center", fontsize=8, bbox=box,
                    wrap=True)
            prev, y = step["n"], y - 0.115
        ax.annotate("", (x, y + 0.03), (x, y + 0.085), arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.text(x, y, f"Cohort: {len(df):,} admissions, {df.subject_id.nunique():,} patients\n"
                      f"stroke {int(df.stroke.sum()):,} ({100 * df.stroke.mean():.1f}%)", ha="center", va="center",
                fontsize=8.5, fontweight="bold", bbox=box)
        y -= 0.13
        ax.annotate("", (x, y + 0.04), (x, y + 0.09), arrowprops=dict(arrowstyle="->", lw=0.8))
        if j == 0:
            cv = sets[sets.analysis.str.startswith("CV") & (sets.part == "test")]
            lines = [f"5-fold CV grouped by patient: test folds {cv.n.min():,}-{cv.n.max():,} admissions; "
                     "inner validation split per fold"]
            tt = sets[sets.analysis == "Temporal split"].set_index("part")
            if len(tt):
                lines.append(f"Temporal split: train {tt.loc['train', 'n']:,} + validation {tt.loc['val', 'n']:,}; "
                             f"test {tt.loc['test', 'n']:,} (last years)")
        else:
            lines = ["External test of every model trained on MIMIC-IV,", "no free text (both streams are placeholders)"]
        ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=8, bbox=box)
        y_min = min(y_min, y)
    ax.set_xlim(0, 1)
    ax.set_ylim(y_min - 0.06, 1)
    fig.tight_layout()
    fig.savefig(_out(ctx, "figures") / "flow.png", dpi=200)
    plt.close(fig)
    log("flow diagram written")


# eICU hospitals -----------------------------------------------------------------------------------------
def run_sites(device: str | None = None, log=print, ctx: Context | None = None, min_class: int = SITE_MIN_CLASS) -> dict:
    """Per-hospital AUC on eICU (averaged probability over each model's runs) and its random-effects pooling."""
    ctx = ctx or Context.get()
    preds = report.load_predictions(ctx.results)
    hosp = ctx.eicu.df.hospitalid.to_numpy()
    y_all = ctx.eicu.y
    counts = pd.DataFrame({"h": hosp, "y": y_all}).groupby("h").y.agg(["size", "sum"])
    keep = counts[(counts["sum"] >= min_class) & (counts["size"] - counts["sum"] >= min_class)].index
    per, pooled, overall = [], {}, {}
    for m in SITE_MODELS:
        if m not in preds or not report.has_eicu(preds[m]):
            log(f"  sites: {m} has no eICU predictions, skipped")
            continue
        ens = report.eicu_ensemble(preds[m])
        ens["hospital"] = hosp[ens.row.to_numpy()]
        overall[m] = roc_auc_score(ens.y, ens.prob)
        for h, g in ens[ens.hospital.isin(keep)].groupby("hospital"):
            auc, var = delong_auc_variance(g.y.to_numpy(), g.prob.to_numpy())
            per.append({"model": m, "hospital": h, "n": len(g), "stroke": int(g.y.sum()), "auc": auc, "var": var})
    per = pd.DataFrame(per)
    for m, g in per.groupby("model", sort=False):
        a = g.auc.clip(1e-4, 1 - 1e-4).to_numpy()
        lv = np.maximum(g["var"].to_numpy(), 1e-8) / (a * (1 - a)) ** 2
        r = random_effects(logit(a), lv)
        pooled[m] = {**r, "auc": float(expit(r["estimate"])), "auc_ci": tuple(expit(r["ci"])),
                     "auc_pi": tuple(expit(r["pi"])), "median": float(g.auc.median()),
                     "iqr": tuple(g.auc.quantile([0.25, 0.75]))}
    covered = np.isin(hosp, keep)
    md = ["# eICU: heterogeneity across hospitals\n",
          f"Hospitals in the eICU cohort: {len(counts):,}. Included (at least {min_class} strokes and {min_class} "
          f"non-strokes): {len(keep):,}, covering {covered.sum():,} admissions ({100 * covered.mean():.1f}%) and "
          f"{int(y_all[covered].sum()):,} strokes ({100 * y_all[covered].sum() / max(y_all.sum(), 1):.1f}%). Each model: "
          "averaged probability over its runs (as in Table 6). Per hospital: AUC with its DeLong variance; pooled by "
          "DerSimonian-Laird random effects on logit(AUC); 95% prediction interval with t on k − 2 df.\n",
          "| Model | AUC, whole eICU | Pooled hospital AUC (95% CI) | 95% prediction interval | I² | τ² (logit) | "
          "Hospital AUC, median [IQR] |", "|---|---:|---|---|---:|---:|---|"]
    for m, r in pooled.items():
        md.append(f"| {EXPERIMENTS[m].display} | {overall[m]:.4f} | {r['auc']:.4f} ({r['auc_ci'][0]:.4f}-"
                  f"{r['auc_ci'][1]:.4f}) | {r['auc_pi'][0]:.3f}-{r['auc_pi'][1]:.3f} | {100 * r['i2']:.0f}% | "
                  f"{r['tau2']:.3f} | {r['median']:.3f} [{r['iqr'][0]:.3f}, {r['iqr'][1]:.3f}] |")
    a, b = SITE_PAIR
    if a in pooled and b in pooled:
        d = (per[per.model == a].set_index("hospital").auc - per[per.model == b].set_index("hospital").auc).dropna()
        md += ["", f"Per hospital, AUC({EXPERIMENTS[a].display}) − AUC({EXPERIMENTS[b].display}): median "
               f"{d.median():+.4f} [IQR {d.quantile(0.25):+.4f}, {d.quantile(0.75):+.4f}]; above 0 in "
               f"{(d > 0).sum()} of {len(d)} hospitals ({100 * (d > 0).mean():.0f}%).\n"]
    (_out(ctx, "tables") / "eicu_sites.md").write_text("\n".join(md) + "\n")
    per.to_csv(_out(ctx, "analysis") / "eicu_sites.csv", index=False)
    _sites_figure(per, pooled, _out(ctx, "figures") / "eicu_sites.png")
    log(f"eICU sites written ({len(keep)} hospitals)")
    return {"pooled": pooled, "per_site": per, "overall": overall}


def _sites_figure(per: pd.DataFrame, pooled: dict, path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    rng = np.random.default_rng(SEED)
    for i, (m, r) in enumerate(pooled.items()):
        a = per[per.model == m].auc.to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(a)), a, s=8, alpha=0.5)
        ax.errorbar([i + 0.3], [r["auc"]], yerr=[[r["auc"] - r["auc_pi"][0]], [r["auc_pi"][1] - r["auc"]]], fmt="none",
                    ecolor="grey", lw=1, capsize=3)
        ax.errorbar([i + 0.3], [r["auc"]], yerr=[[r["auc"] - r["auc_ci"][0]], [r["auc_ci"][1] - r["auc"]]], fmt="D",
                    color="k", ms=4, lw=1.6, capsize=0)
    ax.set_xticks(range(len(pooled)), [EXPERIMENTS[m].display.replace(", ", ",\n") for m in pooled], fontsize=7)
    ax.set_ylabel("AUC per hospital (eICU)")
    ax.set_title("Points: hospitals. Diamond: pooled (95% CI, black; prediction interval, grey)", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Hyperparameters and compute ----------------------------------------------------------------------------
def _summaries(results: Path, name: str) -> list[dict]:
    base = Path(results) / "predictions" / name
    out = []
    for d in [base] + sorted(p for p in base.glob("seed*") if p.is_dir()):
        for f in sorted(d.glob("fold*.json")):
            js = json.loads(f.read_text())
            js.setdefault("seed", 0 if d == base else int(d.name[4:]))
            out.append(js)
    return out


def _kv(d: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in d.items())


def run_hyper(device: str | None = None, log=print, ctx: Context | None = None) -> str:
    ctx = ctx or Context.get()
    md = ["# Hyperparameters and compute\n", "## Configuration in force (`src/stroke_exp/config.py`)\n",
          f"- Seed: {SEED} (+ fold; seed s > 0 adds 1000 s). Selection tie on validation AUC: {SELECTION_TIE}.",
          f"- FT-Transformer baseline: {_kv(asdict(SETTINGS.tabular))}.",
          f"- Fusion models: {_kv(asdict(SETTINGS.fusion))}.",
          f"- Neural training: {_kv(asdict(SETTINGS.train))}.",
          f"- Modality dropout (E6): {_kv(MODALITY_DROPOUT)}.",
          f"- Late fusion weights searched: {LATE_WEIGHTS[0]}-{LATE_WEIGHTS[-1]} in steps of "
          f"{LATE_WEIGHTS[1] - LATE_WEIGHTS[0]:.2f}.",
          f"- Text encoders (frozen): " + "; ".join(f"{e.name} ({e.hf_id}, max {e.max_len} tokens)" for e in ENCODERS.values())
          + f". Fusion encoder: {ENCODERS[MAIN_ENCODER].name}.",
          f"- TF-IDF: {_kv({k: v for k, v in textbase.TFIDF.items() if k != 'dtype'})}; SVD dimensions: {textbase.SVD_DIM}.",
          "", "### Grids of the classical models\n", "| Model | Grid |", "|---|---|"]
    md += [f"| {k} | {_kv(v)} |" for k, v in {**classic.GRIDS, **textbase.GRIDS}.items()]
    md += ["", "## Selected grid point per fold (classical models, chosen on validation AUC)\n",
           "| Experiment | Fold | Selected |", "|---|---:|---|"]
    epochs, times = [], []
    for name, e in EXPERIMENTS.items():
        summ = _summaries(ctx.results, name)
        if not summ:
            continue
        if e.family in SINGLE_SEED_FAMILIES and e.family != "rule":
            for s in summ:
                if "params" in s:
                    md.append(f"| {name} | {s['fold']} | {_kv(s['params'])} |")
        be = [s["best_epoch"] for s in summ if "best_epoch" in s]
        if be:
            epochs.append((name, len(be), np.mean(be), min(be), max(be)))
        sec = [s["seconds"] for s in summ if "seconds" in s]
        if sec:
            times.append((name, e.family, len(sec), sum(sec)))
    md += ["", "## Best epoch per run (neural models, highest validation AUC)\n",
           "| Experiment | Runs | Mean best epoch | Range |", "|---|---:|---:|---|"]
    md += [f"| {n} | {k} | {m:.1f} | {lo}-{hi} |" for n, k, m, lo, hi in epochs]
    md += ["", "## Training time\n",
           "Sum of the runs' wall-clock seconds (training, selection and prediction). Neural models ran on shared "
           "A30 GPUs next to other users' jobs, so times are upper bounds; classical models ran on the CPU.\n",
           "| Experiment | Family | Runs | Total hours | Minutes per run |", "|---|---|---:|---:|---:|"]
    md += [f"| {n} | {f} | {k} | {s / 3600:.1f} | {s / 60 / k:.1f} |" for n, f, k, s in times]
    gpu = sum(s for _, f, _, s in times if f.endswith("_nn") or f == "tabnet")
    md += ["", f"Total: {sum(s for *_, s in times) / 3600:.0f} hours, of which neural (GPU) {gpu / 3600:.0f} hours.\n"]
    text = "\n".join(md) + "\n"
    (_out(ctx, "tables") / "hyperparameters.md").write_text(text)
    log("hyperparameters written")
    return text
