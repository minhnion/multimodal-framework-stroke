"""Collect predictions into the result tables, select the main fusion method on validation, and
test the differences.

Numbers reported per model:
  - mean and standard deviation over the 5 test folds of AUC, AUPRC, F1, recall, precision,
    accuracy and specificity, at the threshold chosen on each fold's validation rows;
  - AUC of the pooled out-of-fold test predictions with a 95% CI from a patient-level bootstrap;
  - validation AUC (mean over folds), the quantity used for model selection.
Model selection (text encoder of the fusion models, main fusion method): highest mean validation
AUC; candidates within SELECTION_TIE of the best are tied and the tie goes to the higher mean
validation AUPRC. Test rows play no part in any choice.
Comparisons on the pooled test predictions: DeLong's test and a paired patient-level bootstrap CI
of the AUC difference.
eICU (Table 6) is reported only when PREDICT_EICU is on: each fold model predicts the whole cohort
at its own threshold; the table gives the mean over the 5 models, and the AUC of their averaged
probability.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CI_LEVEL, ENCODERS, MAIN_ENCODER, N_BOOTSTRAP, PREDICT_EICU, RESULTS_DIR, SEED, SELECTION_TIE
from .metrics import binary_metrics, bootstrap_auc, delong_test
from .runner import EXPERIMENTS, GROUPS

METRICS = ["auc", "auprc", "f1", "recall", "precision", "accuracy", "specificity"]
LABELS = {"auc": "AUC", "auprc": "AUPRC", "f1": "F1", "recall": "Recall", "precision": "Precision",
          "accuracy": "Accuracy", "specificity": "Specificity"}

TABULAR = GROUPS["classic"] + GROUPS["tabular_dl"]
TEXT_MAIN = f"text_{MAIN_ENCODER}"
FUSION_CANDIDATES = GROUPS["late"] + GROUPS["fusion"]
TABLE2 = TABULAR + [TEXT_MAIN] + FUSION_CANDIDATES
TABLE3 = [f"text_{k}" for k in ENCODERS]
TABLE6 = ["lr", "catboost", "strokeformer", TEXT_MAIN] + FUSION_CANDIDATES


def load_predictions(results: Path = RESULTS_DIR) -> dict[str, dict]:
    """{experiment: {"pred": DataFrame of all folds, "summaries": [fold json]}} for finished runs
    (all 5 folds present)."""
    out = {}
    for name in EXPERIMENTS:
        d = Path(results) / "predictions" / name
        files = sorted(d.glob("fold*.pkl"))
        if len(files) != 5:
            continue
        frames, summ = [], []
        for f in files:
            k = int(f.stem[4:])
            frames.append(pd.read_pickle(f).assign(fold=k))
            summ.append(json.loads(f.with_suffix(".json").read_text()))
        out[name] = {"pred": pd.concat(frames, ignore_index=True), "summaries": sorted(summ, key=lambda s: s["fold"])}
    return out


def fold_metrics(entry: dict, split: str) -> pd.DataFrame:
    rows = []
    for s in entry["summaries"]:
        p = entry["pred"]
        p = p[(p.fold == s["fold"]) & (p.split == split)]
        rows.append({"fold": s["fold"], **binary_metrics(p.y.to_numpy(), p.prob.to_numpy(), s["threshold"])})
    return pd.DataFrame(rows)


def pooled_test(entry: dict) -> pd.DataFrame:
    p = entry["pred"]
    return p[p.split == "test"].sort_values("row").reset_index(drop=True)


def has_eicu(entry: dict) -> bool:
    return bool((entry["pred"].split == "eicu").any())


def eicu_ensemble(entry: dict) -> pd.DataFrame:
    p = entry["pred"]
    p = p[p.split == "eicu"]
    return p.groupby("row").agg(y=("y", "first"), subject_id=("subject_id", "first"), prob=("prob", "mean")).reset_index()


def select(preds: dict, candidates: list[str], tie: float = SELECTION_TIE) -> tuple[str | None, pd.DataFrame]:
    """Validation-based choice among the finished candidates (see module docstring). Returns the
    chosen name and a table of the candidates' validation AUC / AUPRC."""
    rows = []
    for n in candidates:
        if n not in preds:
            continue
        fm = fold_metrics(preds[n], "val")
        rows.append({"name": n, "val_auc": fm.auc.mean(), "val_auc_sd": fm.auc.std(ddof=1),
                     "val_auprc": fm.auprc.mean()})
    table = pd.DataFrame(rows, columns=["name", "val_auc", "val_auc_sd", "val_auprc"])
    if table.empty:
        return None, table
    best = table.val_auc.max()
    tied = table[table.val_auc >= best - tie]
    chosen = tied.sort_values(["val_auprc", "val_auc"], ascending=False).name.iloc[0]
    table["tied_with_best"] = table.val_auc >= best - tie
    table["chosen"] = table.name == chosen
    return chosen, table.sort_values("val_auc", ascending=False).reset_index(drop=True)


def summarize(preds: dict, n_boot: int = N_BOOTSTRAP) -> dict:
    """Per-model numbers. The bootstrap resamples are shared by all models (paired differences)."""
    names = list(preds)
    summary = {"mimic": {}, "eicu": {}, "val": {}}
    pooled = {n: pooled_test(preds[n]) for n in names}
    ref = pooled[names[0]] if names else None
    for n in names:
        if not np.array_equal(pooled[n].row.to_numpy(), ref.row.to_numpy()):
            raise ValueError(f"{n}: test rows differ from {names[0]}")
    boot = {}
    if names:
        boot = bootstrap_auc(ref.y.to_numpy(), {n: pooled[n].prob.to_numpy() for n in names},
                             ref.subject_id.to_numpy(), n_boot=n_boot, seed=SEED, level=CI_LEVEL)
    for n in names:
        fm = fold_metrics(preds[n], "test")
        vm = fold_metrics(preds[n], "val")
        params = [s.get("n_params") for s in preds[n]["summaries"]]
        summary["mimic"][n] = {"mean": fm[METRICS].mean().to_dict(), "std": fm[METRICS].std(ddof=1).to_dict(),
                               "folds": fm.to_dict("records"), "pooled_auc": boot[n],
                               "n_params": params[0] if params[0] is not None and len(set(params)) == 1 else None}
        summary["val"][n] = {"auc": float(vm.auc.mean()), "auc_sd": float(vm.auc.std(ddof=1)),
                             "auprc": float(vm.auprc.mean())}
        if PREDICT_EICU and has_eicu(preds[n]):
            em = fold_metrics(preds[n], "eicu")
            ens = eicu_ensemble(preds[n])
            summary["eicu"][n] = {"mean": em[METRICS].mean().to_dict(), "std": em[METRICS].std(ddof=1).to_dict(),
                                  "ensemble_auc": float(binary_metrics(ens.y.to_numpy(), ens.prob.to_numpy(), 0.5)["auc"])}
    summary["_pooled"] = pooled
    summary["_boot"] = boot.get("_samples", {})
    return summary


def compare(summary: dict, ref: str, names: list[str]) -> dict:
    """Reference model against each of `names` on the pooled test predictions: DeLong p and the
    paired bootstrap CI of AUC(ref) - AUC(model)."""
    pooled, samples = summary["_pooled"], summary["_boot"]
    out = {}
    if ref not in pooled:
        return out
    y = pooled[ref].y.to_numpy()
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    for n in names:
        if n == ref or n not in pooled:
            continue
        d = delong_test(y, pooled[ref].prob.to_numpy(), pooled[n].prob.to_numpy())
        diff = samples[ref] - samples[n]
        d["ci"] = (float(np.nanquantile(diff, lo_q)), float(np.nanquantile(diff, hi_q)))
        out[n] = d
    return out


def _fmt(mean: float, std: float | None = None, digits: int = 4) -> str:
    if mean is None or np.isnan(mean):
        return "-"
    return f"{mean:.{digits}f}" + (f" ± {std:.{digits}f}" if std is not None and not np.isnan(std) else "")


def _p(p: float) -> str:
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def _params(n: int | None) -> str:
    if n is None:
        return "-"
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def main_table(summary: dict, names: list[str], metrics: list[str], ref: str | None = None,
               with_val: bool = True, with_params: bool = True) -> str:
    """Mean ± sd over test folds, pooled AUC with CI, validation AUC, trainable parameters, and
    the comparison with `ref` (DeLong p, bootstrap CI of AUC(ref) - AUC(row))."""
    tests = compare(summary, ref, names) if ref else {}
    ref_label = EXPERIMENTS[ref].display if ref else ""
    head = ["Modality", "Model"] + [LABELS[m] for m in metrics]
    head.insert(3, "Pooled AUC (95% CI)")
    if with_val:
        head.append("Val AUC")
    if with_params:
        head.append("Trainable params")
    if ref:
        head += [f"DeLong p vs {ref_label}", f"ΔAUC ({ref_label} − row), 95% CI"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in names:
        s = summary["mimic"].get(n)
        e = EXPERIMENTS[n]
        label = f"**{e.display}**" if n == ref else e.display
        if s is None:
            lines.append(f"| {e.modality} | {label} | " + " | ".join(["not run"] * (len(head) - 2)) + " |")
            continue
        cells = [e.modality, label] + [_fmt(s["mean"][m], s["std"][m]) for m in metrics]
        auc, lo, hi = s["pooled_auc"]
        cells.insert(3, f"{auc:.4f} ({lo:.4f}-{hi:.4f})")
        if with_val:
            v = summary["val"][n]
            cells.append(_fmt(v["auc"], v["auc_sd"]))
        if with_params:
            cells.append(_params(s["n_params"]))
        if ref:
            t = tests.get(n)
            cells += ["reference", "-"] if n == ref else (["-", "-"] if t is None else
                                                          [_p(t["p"]), f"{t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def selection_table(table: pd.DataFrame) -> str:
    lines = ["| Candidate | Val AUC (mean ± sd over folds) | Val AUPRC | Within tie of best | Chosen |",
             "|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {EXPERIMENTS[r.name].display} | {r.val_auc:.4f} ± {r.val_auc_sd:.4f} | {r.val_auprc:.4f} | "
                     f"{'yes' if r.tied_with_best else 'no'} | {'**yes**' if r.chosen else ''} |")
    return "\n".join(lines)


def key_comparisons(summary: dict, preds: dict, chosen: str) -> str:
    """The questions Table 2 answers, each as one pooled-test comparison."""
    best_tab, _ = select(preds, TABULAR)
    best_late, _ = select(preds, GROUPS["late"])
    best_joint, _ = select(preds, GROUPS["fusion"])
    pairs = [("Main method vs text only", chosen, TEXT_MAIN),
             ("Main method vs best tabular model (validation)", chosen, best_tab),
             ("Best joint fusion vs best late fusion (validation)", best_joint, best_late),
             ("Best late fusion vs text only", best_late, TEXT_MAIN)]
    lines = ["| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p |", "|---|---|---|---|---|---|---|"]
    for q, a, b in pairs:
        if a is None or b is None or a == b or a not in preds or b not in preds:
            continue
        t = compare(summary, a, [b])[b]
        lines.append(f"| {q} | {EXPERIMENTS[a].display} | {EXPERIMENTS[b].display} | {t['auc1']:.4f} | {t['auc2']:.4f} | "
                     f"{t['diff']:+.4f} ({t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}) | {_p(t['p'])} |")
    return "\n".join(lines)


def late_weights_table(preds: dict) -> str:
    lines = ["| Late fusion | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |",
             "|---|---|---|---|"]
    for n in GROUPS["late"]:
        if n not in preds:
            continue
        ss = preds[n]["summaries"]
        ws = [s["weight_tabular"] for s in ss]
        chosen = [s["val_auc_by_weight"][str(s["weight_tabular"])] for s in ss]
        plain = [s["val_auc_by_weight"]["0.5"] for s in ss]
        lines.append(f"| {EXPERIMENTS[n].display} | {', '.join(f'{w:.2f}' for w in ws)} | {np.mean(chosen):.4f} | "
                     f"{np.mean(plain):.4f} |")
    return "\n".join(lines)


def eicu_table(summary: dict, names: list[str], ref: str) -> str:
    head = ["Model", "AUC (mean ± sd of 5 fold models)", "AUC of averaged probability", "AUPRC", "F1", "Recall",
            "Precision", "Specificity", f"DeLong p vs {EXPERIMENTS[ref].display}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in names:
        s = summary["eicu"].get(n)
        if s is None:
            continue
        t = None
        if ref in summary["eicu"] and n != ref:
            a, b = summary["_eicu_ens"][ref], summary["_eicu_ens"][n]
            if np.std(a.prob) > 0 and np.std(b.prob) > 0:
                t = delong_test(a.y.to_numpy(), a.prob.to_numpy(), b.prob.to_numpy())
        cells = [EXPERIMENTS[n].display, _fmt(s["mean"]["auc"], s["std"]["auc"]), f"{s['ensemble_auc']:.4f}",
                 *[_fmt(s["mean"][m], s["std"][m]) for m in ("auprc", "f1", "recall", "precision", "specificity")],
                 "-" if t is None else _p(t["p"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cohort_table(results: Path = RESULTS_DIR) -> str:
    from .data import load_cohort

    rows = []
    for name, label in (("mimic_stroke", "MIMIC-IV (development, 5-fold CV)"), ("eicu_stroke", "eICU-CRD (external test)")):
        df = load_cohort(name).df
        n, pos = len(df), int(df.stroke.sum())
        rows.append((label, n, df.subject_id.nunique(), pos, 100 * pos / n,
                     100 * df.has_clinical.mean(), 100 * df.has_radiology.mean(),
                     100 * df[df.stroke == 1].has_radiology.mean(), 100 * df[df.stroke == 0].has_radiology.mean()))
    lines = ["| Cohort | Admissions | Patients | Stroke | Stroke % | Clinical text % | Radiology text % | "
             "Radiology % (stroke) | Radiology % (non-stroke) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]:,} | {r[2]:,} | {r[3]:,} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} | {r[8]:.2f} |")
    lines.append("")
    lines.append("Tabular features: 31 (23 numeric, 8 categorical).")
    return "\n".join(lines)


def write_report(results: Path = RESULTS_DIR, n_boot: int = N_BOOTSTRAP, log=print, with_cohort: bool = True) -> str:
    preds = load_predictions(results)
    log(f"report: {len(preds)} finished experiments: {', '.join(preds)}")
    summary = summarize(preds, n_boot)
    tables = Path(results) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    enc_chosen, enc_table = select(preds, TABLE3)
    chosen, sel_table = select(preds, FUSION_CANDIDATES)
    missing = [n for n in FUSION_CANDIDATES if n not in preds]
    short = ["auc", "auprc", "f1", "recall", "precision"]
    parts = ["# Results (MIMIC-IV)\n",
             "Test metrics: mean ± sd over the 5 test folds at the F1-optimal threshold of each fold's validation "
             f"rows. Pooled AUC: all out-of-fold test predictions together, 95% CI from {n_boot} patient-level "
             "bootstrap resamples. Val AUC: mean ± sd over folds on the validation rows, the only basis of model "
             f"selection (ties within {SELECTION_TIE} broken by validation AUPRC). Comparisons on the pooled test "
             "predictions: DeLong p and the paired bootstrap 95% CI of the AUC difference. Text encoders are "
             "frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen.\n"]
    if with_cohort:
        parts += ["## Table 1. Cohorts\n", cohort_table(results), ""]
    parts += ["## Table 3. Text encoders, text only\n",
              main_table(summary, TABLE3, short, ref=enc_chosen, with_params=False), ""]
    if enc_chosen is not None:
        parts += ["Encoder choice on validation:\n", selection_table(enc_table), ""]
        if enc_chosen != TEXT_MAIN:
            parts += [f"**Warning:** validation now selects {EXPERIMENTS[enc_chosen].display}, but the fusion "
                      f"models use {ENCODERS[MAIN_ENCODER].name} (config.MAIN_ENCODER).\n"]
    parts += ["## Model selection: main fusion method (validation only)\n"]
    if chosen is None:
        parts += ["No fusion candidate has finished.\n"]
    else:
        parts += [selection_table(sel_table), "",
                  f"Main method: **{EXPERIMENTS[chosen].display}**."
                  + (f" Not finished, so not compared: {', '.join(EXPERIMENTS[n].display for n in missing)}." if missing else ""),
                  "", "Late fusion weights (chosen per fold on validation AUC):\n", late_weights_table(preds), ""]
    parts += [f"## Table 2. Unimodal and multimodal models (text: {ENCODERS[MAIN_ENCODER].name})\n",
              main_table(summary, TABLE2, METRICS, ref=chosen), ""]
    if chosen is not None:
        parts += ["### Key comparisons (pooled test)\n", key_comparisons(summary, preds, chosen), ""]
    if PREDICT_EICU and chosen is not None:
        summary["_eicu_ens"] = {n: eicu_ensemble(preds[n]) for n in summary["eicu"]}
        parts += ["## Table 6. External validation on eICU (no free text: both streams are placeholders)\n",
                  "Thresholds are the MIMIC-IV validation F1 optima, applied unchanged.\n",
                  eicu_table(summary, TABLE6, chosen), ""]
    parts += ["## All finished models\n", main_table(summary, [n for n in EXPERIMENTS if n in preds], METRICS), ""]
    text = "\n".join(parts)
    (tables / "results.md").write_text(text)
    serial = {"mimic": summary["mimic"], "val": summary["val"], "eicu": summary["eicu"],
              "selection": {"encoder": enc_chosen, "main_method": chosen,
                            "candidates": sel_table.to_dict("records")},
              "comparisons_vs_main": compare(summary, chosen, TABLE2) if chosen else {}}
    serial = json.loads(json.dumps(serial, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (tables / "summary.json").write_text(json.dumps(serial, indent=2))
    log(f"report written to {tables / 'results.md'}")
    return text
