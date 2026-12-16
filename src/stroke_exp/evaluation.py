"""Clinical evaluation from saved predictions (experiments E4 and E8, specs/03). CPU only.

E4, calibration and clinical utility:
  - Platt recalibration per run: a logistic regression of the validation labels on the logit of the
    validation probabilities, applied to that run's test probabilities. Weighted BCE moves the
    probabilities of the neural models, so recalibration is part of the protocol.
  - Calibration of the pooled test predictions (each seed's out-of-fold predictions, averaged over
    seeds): Brier score, ECE (10 equal-width bins), calibration intercept (calibration-in-the-large,
    slope fixed at 1) and slope, before and after recalibration.
  - Operating points chosen on validation rows and applied to test rows: sensitivity at 90% and 95%
    specificity, specificity, PPV and alerts per 100 admissions at 90% sensitivity.
  - Decision curves: net benefit of the recalibrated pooled predictions for thresholds 1-50%.
E8, subgroups: AUC of the recalibrated pooled predictions with a patient-level bootstrap CI, sensitivity and PPV at each run's validation
F1 threshold, and calibration-in-the-large of the recalibrated probabilities, by age, sex, race,
ICU type, text availability and year group; recall by stroke subtype and code position.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import report
from .config import CI_LEVEL, RESULTS_DIR, SEED
from .metrics import EPS, Platt, bootstrap_auc
from .metrics import logit_clipped as _logit
from .runner import EXPERIMENTS, GROUPS

DCA_THRESHOLDS = np.round(np.arange(0.01, 0.501, 0.01), 2)
CAL_BINS_PLOT = 20


# Calibration ---------------------------------------------------------------------------------------
def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of the logistic regression of y on logit(p); 1 is ideal."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], np.asarray(y).astype(int))
    return float(lr.coef_[0, 0])


def calibration_intercept(y: np.ndarray, p: np.ndarray) -> float:
    """Calibration-in-the-large: the a with mean(sigmoid(a + logit(p))) = mean(y); 0 is ideal."""
    z, target = _logit(p), float(np.mean(y))
    return float(brentq(lambda a: expit(a + z).mean() - target, -30, 30))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p),
            "intercept": calibration_intercept(y, p), "slope": calibration_slope(y, p)}


# Operating points and decision curves --------------------------------------------------------------
def threshold_for_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Lowest threshold t (positive when p >= t) whose specificity on (y, p) reaches `target`."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    cand = np.unique(p)
    neg = np.sort(p[y == 0])
    spec = np.searchsorted(neg, cand, side="left") / len(neg)  # share of negatives below t
    ok = cand[spec >= target]
    return float(ok.min()) if len(ok) else float(np.nextafter(cand.max(), np.inf))


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold t whose sensitivity on (y, p) reaches `target`."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    cand = np.unique(p)
    pos = np.sort(p[y == 1])
    sens = 1 - np.searchsorted(pos, cand, side="left") / len(pos)  # share of positives at or above t
    ok = cand[sens >= target]
    return float(ok.max())


def rates(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(p) >= t
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    return {"sensitivity": tp / (tp + fn) if tp + fn else np.nan, "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "ppv": tp / (tp + fp) if tp + fp else np.nan, "alerts_per_100": 100 * pred.mean()}


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds=DCA_THRESHOLDS) -> np.ndarray:
    y = np.asarray(y).astype(int)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def treat_all(y: np.ndarray, thresholds=DCA_THRESHOLDS) -> np.ndarray:
    prev = float(np.mean(y))
    return np.array([prev - (1 - prev) * t / (1 - t) for t in thresholds])


# Per-run processing -------------------------------------------------------------------------------
def run_table(entry: dict) -> pd.DataFrame:
    """Test rows of every run with the raw probability, the recalibrated probability, and the F1
    threshold of the run; plus the operating points of the run (validation-chosen)."""
    p = entry["pred"]
    parts, ops = [], []
    for s in entry["summaries"]:
        run = p[(p.seed == s["seed"]) & (p.fold == s["fold"])]
        val, test = run[run.split == "val"], run[run.split == "test"]
        yv, pv = val.y.to_numpy(), val.prob.to_numpy()
        cal = Platt().fit(pv, yv)
        t = test.assign(prob_recal=cal(test.prob.to_numpy()), threshold=s["threshold"])
        parts.append(t)
        yt, pt = t.y.to_numpy(), t.prob.to_numpy()
        row = {"seed": s["seed"], "fold": s["fold"]}
        for name, thr in (("spec90", threshold_for_specificity(yv, pv, 0.90)),
                          ("spec95", threshold_for_specificity(yv, pv, 0.95)),
                          ("sens90", threshold_for_sensitivity(yv, pv, 0.90))):
            for k, v in rates(yt, pt, thr).items():
                row[f"{name}_{k}"] = v
        ops.append(row)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(ops)


def calibration_summary(tests: pd.DataFrame) -> dict:
    """Seed-averaged calibration of the pooled test predictions, raw and recalibrated."""
    out = {}
    for col, tag in (("prob", "raw"), ("prob_recal", "recal")):
        per_seed = [calibration_metrics(g.y.to_numpy(), g[col].to_numpy()) for _, g in tests.groupby("seed")]
        for k in per_seed[0]:
            out[f"{k}_{tag}"] = float(np.mean([m[k] for m in per_seed]))
    return out


def dca_curves(tests: pd.DataFrame) -> np.ndarray:
    return np.mean([net_benefit(g.y.to_numpy(), g.prob_recal.to_numpy()) for _, g in tests.groupby("seed")], axis=0)


# Subgroups ----------------------------------------------------------------------------------------
def subgroups(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """{label: boolean mask over cohort rows}. Labels start with the grouping variable."""
    race = df.race.fillna("UNKNOWN").str.upper()
    out = {
        "Age < 65": df.age < 65, "Age 65-79": (df.age >= 65) & (df.age < 80), "Age ≥ 80": df.age >= 80,
        "Sex: female": df.gender == "F", "Sex: male": df.gender == "M",
        "Race: White": race == "WHITE", "Race: Black": race == "BLACK", "Race: Hispanic": race == "HISPANIC",
        "Race: Asian": race == "ASIAN", "Race: other/unknown": race.isin(["OTHER", "UNKNOWN"]),
    }
    if "first_careunit" in df:
        neuro = df.first_careunit.fillna("").str.contains("Neuro", case=False)
        out.update({"ICU: neuro": neuro, "ICU: other": ~neuro})
    out.update({"Radiology report present": df.has_radiology == 1, "Radiology report absent": df.has_radiology == 0,
                "Clinical text absent": df.has_clinical == 0})
    if "anchor_year_group" in df:
        for g in sorted(df.anchor_year_group.dropna().unique()):
            out[f"Years {g}"] = df.anchor_year_group == g
    return {k: np.asarray(v, dtype=bool) for k, v in out.items()}


def positive_subgroups(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Strokes only: recall by subtype and by position of the stroke code."""
    y = df.stroke.to_numpy() == 1
    out = {f"Subtype: {s}": y & (df.stroke_subtype == s).to_numpy() for s in ("ischemic", "ich", "sah")}
    out["Stroke code primary"] = y & (df.stroke_primary == 1).to_numpy()
    out["Stroke code secondary"] = y & (df.stroke_primary == 0).to_numpy()
    return out


def subgroup_metrics(tests: pd.DataFrame, masks: dict[str, np.ndarray], n_boot: int, seed: int = SEED) -> pd.DataFrame:
    """Per subgroup: n, stroke %, seed-averaged AUC with a patient-bootstrap CI, sensitivity and PPV
    at the runs' F1 thresholds, and calibration-in-the-large of the recalibrated probabilities."""
    rows = []
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    by_seed = {s: g.sort_values("row").reset_index(drop=True) for s, g in tests.groupby("seed")}
    for label, mask in masks.items():
        sel = {s: g[mask[g.row.to_numpy()]] for s, g in by_seed.items()}
        first = next(iter(sel.values()))
        y = first.y.to_numpy()
        row = {"subgroup": label, "n": len(first), "stroke_pct": 100 * y.mean() if len(y) else np.nan}
        if len(y) and 0 < y.sum() < len(y):
            # recalibrated scores: the folds of a seed are pooled, so they must share one scale (see report.py)
            boot = bootstrap_auc(y, {s: g.prob_recal.to_numpy() for s, g in sel.items()}, first.subject_id.to_numpy(),
                                 n_boot=n_boot, seed=seed, level=CI_LEVEL)
            samp = np.mean([boot["_samples"][s] for s in sel], axis=0)
            samp = samp[~np.isnan(samp)]
            row.update(auc=float(np.mean([boot[s][0] for s in sel])), auc_lo=float(np.quantile(samp, lo_q)),
                       auc_hi=float(np.quantile(samp, hi_q)))
        else:
            row.update(auc=np.nan, auc_lo=np.nan, auc_hi=np.nan)
        sens, ppv, citl = [], [], []
        for g in sel.values():
            pred = g.prob.to_numpy() >= g.threshold.to_numpy()
            yy = g.y.to_numpy() == 1
            sens.append(np.sum(pred & yy) / yy.sum() if yy.sum() else np.nan)
            ppv.append(np.sum(pred & yy) / pred.sum() if pred.sum() else np.nan)
            citl.append(g.prob_recal.mean() - yy.mean() if len(g) else np.nan)
        row.update(sensitivity=float(np.nanmean(sens)) if not np.all(np.isnan(sens)) else np.nan,
                   ppv=float(np.nanmean(ppv)) if not np.all(np.isnan(ppv)) else np.nan,
                   calibration_in_the_large=float(np.nanmean(citl)) if not np.all(np.isnan(citl)) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# Report -------------------------------------------------------------------------------------------
def _key_models(preds: dict, main_method: str | None = None) -> list[str]:
    chosen, _ = report.select(preds, report.FUSION_CANDIDATES)
    if main_method is not None and main_method in preds:
        chosen = main_method
    best_late, _ = report.select(preds, GROUPS["late"])
    best_cmm, _ = report.select(preds, report.CLASSIC_MULTIMODAL)
    best_tab, _ = report.select(preds, report.TABULAR)
    names = [best_tab, report.TEXT_MAIN, best_cmm, best_late, "crossattn", chosen]
    out = []
    for n in names:
        if n is not None and n in preds and n not in out:
            out.append(n)
    return out


def _f(v, d=3) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def _plots(results: Path, key: list[str], tests: dict, curves: dict, y_all: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(results) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for n in key:
        t = tests[n][tests[n].seed == tests[n].seed.min()]
        for ax, col in zip(axes, ("prob", "prob_recal")):
            q = pd.qcut(t[col].rank(method="first"), CAL_BINS_PLOT, labels=False)
            m = t.groupby(q).agg(p=(col, "mean"), y=("y", "mean"))
            ax.plot(m.p, m.y, marker="o", ms=3, label=EXPERIMENTS[n].display)
    for ax, title in zip(axes, ("Raw probabilities", "After Platt recalibration (validation)")):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel=f"Mean predicted probability ({CAL_BINS_PLOT} equal-size bins)", ylabel="Observed stroke rate", title=title,
               xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for n in key:
        ax.plot(DCA_THRESHOLDS, curves[n], label=EXPERIMENTS[n].display)
    ax.plot(DCA_THRESHOLDS, treat_all(y_all), "k:", label="Treat all")
    ax.axhline(0, color="k", lw=0.8, label="Treat none")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", ylim=(-0.01, float(np.mean(y_all)) * 1.05),
           title="Decision curves (recalibrated, pooled test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "decision_curve.png", dpi=200)
    plt.close(fig)


def _forest(results: Path, key: list[str], sub: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(sub[key[0]].subgroup)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(labels) + 1.5))
    off = np.linspace(-0.25, 0.25, len(key))
    for j, n in enumerate(key):
        d = sub[n].set_index("subgroup").loc[labels]
        yy = np.arange(len(labels)) + off[j]
        ax.errorbar(d.auc, yy, xerr=[d.auc - d.auc_lo, d.auc_hi - d.auc], fmt="o", ms=3, lw=0.8,
                    label=EXPERIMENTS[n].display)
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("AUC (95% CI)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(Path(results) / "figures" / "forest_auc.png", dpi=200)
    plt.close(fig)


def run_clinical(results: Path = RESULTS_DIR, n_boot: int = 500, log=print, cohort: pd.DataFrame | None = None,
                 names: list[str] | None = None, main_method: str | None = None) -> str:
    """E4 and E8 for the finished Table 2 models. Writes results/tables/{calibration,fairness}.md and
    the figures calibration.png, decision_curve.png and forest_auc.png."""
    from .data import load_cohort

    preds = report.load_predictions(results)
    df = cohort if cohort is not None else load_cohort("mimic_stroke").df
    names = [n for n in (names or report.TABLE2) if n in preds]
    log(f"clinical evaluation of {len(names)} models")
    tests, ops, cal, curves = {}, {}, {}, {}
    for n in names:
        tests[n], ops[n] = run_table(preds[n])
        cal[n] = calibration_summary(tests[n])
        curves[n] = dca_curves(tests[n])
    key = [n for n in _key_models(preds, main_method) if n in names]
    y_all = np.array([])
    if tests:
        t0 = next(iter(tests.values()))
        y_all = t0[t0.seed == t0.seed.min()].y.to_numpy()

    lines = ["# Calibration and clinical utility (E4)\n",
             "Pooled out-of-fold test predictions, averaged over seeds. Recalibration: Platt scaling fitted on each "
             "run's validation rows. ECE: 10 equal-width bins. Intercept: calibration-in-the-large (slope fixed at 1); "
             "slope: logistic recalibration slope. Ideal: intercept 0, slope 1.\n",
             "| Model | Brier raw | Brier recal | ECE raw | ECE recal | Intercept raw | Slope raw | Intercept recal | Slope recal |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        c = dict(cal[n])
        if EXPERIMENTS[n].family == "rule":  # a 0/1 score is not a probability: only the recalibrated one counts
            c.update({k: np.nan for k in c if k.endswith("_raw")})
        lines.append(f"| {EXPERIMENTS[n].display} | {_f(c['brier_raw'], 4)} | {_f(c['brier_recal'], 4)} | "
                     f"{_f(c['ece_raw'], 4)} | {_f(c['ece_recal'], 4)} | {_f(c['intercept_raw'], 2)} | "
                     f"{_f(c['slope_raw'], 2)} | {_f(c['intercept_recal'], 2)} | {_f(c['slope_recal'], 2)} |")
    lines += ["", "## Operating points (thresholds chosen on validation rows, applied to test rows; mean ± sd over runs)\n",
              "| Model | Sens @ 90% spec | Sens @ 95% spec | Spec @ 90% sens | PPV @ 90% sens | Alerts / 100 @ 90% sens |",
              "|---|---|---|---|---|---|"]
    for n in names:
        o = ops[n]
        cell = lambda c, d=3: f"{o[c].mean():.{d}f} ± {o[c].std(ddof=1):.{d}f}"
        lines.append(f"| {EXPERIMENTS[n].display} | {cell('spec90_sensitivity')} | {cell('spec95_sensitivity')} | "
                     f"{cell('sens90_specificity')} | {cell('sens90_ppv')} | {cell('sens90_alerts_per_100', 1)} |")
    lines += ["", "## Net benefit at selected thresholds (recalibrated, pooled test)\n",
              "| Model | 5% | 10% | 20% | 30% |", "|---|---|---|---|---|"]
    pick = [list(DCA_THRESHOLDS).index(t) for t in (0.05, 0.10, 0.20, 0.30)]
    if len(y_all):
        ta = treat_all(y_all)
        lines.append("| Treat all | " + " | ".join(_f(ta[i], 4) for i in pick) + " |")
    for n in names:
        lines.append(f"| {EXPERIMENTS[n].display} | " + " | ".join(_f(curves[n][i], 4) for i in pick) + " |")
    lines += ["", "Figures: `figures/calibration.png`, `figures/decision_curve.png`.", ""]
    calib_text = "\n".join(lines)

    masks = subgroups(df)
    pos_masks = positive_subgroups(df)
    sub = {n: subgroup_metrics(tests[n], masks, n_boot) for n in key}
    lines = ["# Subgroups and fairness (E8)\n",
             "Pooled out-of-fold test predictions; AUC averaged over seeds with a patient-level bootstrap 95% CI "
             f"({n_boot} resamples); sensitivity and PPV at each run's validation F1 threshold; CITL: mean "
             "recalibrated probability minus observed stroke rate.\n"]
    for n in key:
        lines += [f"## {EXPERIMENTS[n].display}\n",
                  "| Subgroup | n | Stroke % | AUC (95% CI) | Sensitivity | PPV | CITL |", "|---|---:|---:|---|---|---|---|"]
        for r in sub[n].itertuples():
            auc = "-" if np.isnan(r.auc) else f"{r.auc:.3f} ({r.auc_lo:.3f}-{r.auc_hi:.3f})"
            lines.append(f"| {r.subgroup} | {r.n:,} | {r.stroke_pct:.1f} | {auc} | {_f(r.sensitivity)} | "
                         f"{_f(r.ppv)} | {_f(r.calibration_in_the_large)} |")
        lines.append("")
    lines += ["## Recall of strokes by subtype and code position (at the runs' F1 thresholds)\n",
              "| Group | n | " + " | ".join(EXPERIMENTS[n].display for n in key) + " |",
              "|---|---:|" + "---|" * len(key)]
    for label, mask in pos_masks.items():
        cells = []
        for n in key:
            t = tests[n]
            r = []
            for _, g in t.groupby("seed"):
                g = g[mask[g.row.to_numpy()]]
                r.append(np.mean(g.prob.to_numpy() >= g.threshold.to_numpy()) if len(g) else np.nan)
            cells.append(_f(float(np.nanmean(r))))
        lines.append(f"| {label} | {int(mask.sum()):,} | " + " | ".join(cells) + " |")
    lines += ["", "Figure: `figures/forest_auc.png`.", ""]
    fair_text = "\n".join(lines)

    tables = Path(results) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "calibration.md").write_text(calib_text)
    (tables / "fairness.md").write_text(fair_text)
    if key:
        _plots(results, key, tests, curves, y_all)
        _forest(results, key, sub)
    log(f"written {tables / 'calibration.md'} and {tables / 'fairness.md'}")
    return calib_text + "\n" + fair_text
