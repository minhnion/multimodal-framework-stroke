"""Collect predictions into the result tables, select the main fusion method on validation, and
test the differences.

A run is one (seed, fold) pair; models with random training have several seeds (runner.seed_dir).
Numbers reported per model:
  - mean and standard deviation over all runs (5 test folds x seeds) of AUC, AUPRC, F1, recall,
    precision, accuracy and specificity, at the threshold chosen on each run's validation rows;
  - pooled AUC: the AUC of each seed's out-of-fold test predictions, averaged over seeds, with a
    95% CI from a patient-level bootstrap of that seed average;
  - validation AUC (mean over runs), the quantity used for model selection.
Model selection (text encoder of the fusion models, main fusion method): highest mean validation
AUC; candidates within SELECTION_TIE of the best are tied and the tie goes to the higher mean
validation AUPRC. Test rows play no part in any choice.
Comparisons on the pooled test predictions: the AUC difference of the seed averages with its
paired patient-level bootstrap CI, and DeLong's test run once per seed pair (same seed; a model
with one seed is paired with every seed of the other), reporting the largest p.
eICU (Table 6): each run's model predicts the whole cohort at its own MIMIC threshold; the table gives
the mean over runs, and the AUC and AUPRC of the runs' averaged probability with patient-bootstrap CIs.
E6 (Table 5b): the fusion models trained with and without modality dropout, tested with text removed.
Step 5b: the classical text + tabular references tested the same way and on eICU; Table 6 adds the eICU
operating point at a second threshold for rows without text (F1-optimal on the run's validation rows
with both streams removed) and paired comparisons of the dropout models on eICU.
E7: the temporal split (one train/validation/test split, so "pooled" is that one test set), written by
write_report(split="temporal") and summarised next to cross-validation by write_temporal.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CI_LEVEL, ENCODERS, HORIZON_SETTINGS, MAIN_ENCODER, N_BOOTSTRAP, REMOVAL_CONDITIONS, RESULTS_DIR,
                     SEED, SELECTION_TIE, results_dir_for)
from sklearn.metrics import roc_auc_score

from .metrics import Platt, best_f1_threshold, binary_metrics, bootstrap_auc, delong_test
from .runner import CLASSIC_REMOVAL_BASES, EXPERIMENTS, FUSION_DISPLAY, GROUPS, REMOVAL_LABELS

METRICS = ["auc", "auprc", "f1", "recall", "precision", "accuracy", "specificity"]
LABELS = {"auc": "AUC", "auprc": "AUPRC", "f1": "F1", "recall": "Recall", "precision": "Precision",
          "accuracy": "Accuracy", "specificity": "Specificity"}

TABULAR = GROUPS["classic"] + GROUPS["tabular_dl"]
TEXT_MAIN = f"text_{MAIN_ENCODER}"
FUSION_CANDIDATES = GROUPS["late"] + GROUPS["fusion"]
SHORTCUTS = GROUPS["shortcut"]
CLASSIC_TEXT = ["tfidf_lr"]
CLASSIC_MULTIMODAL = ["tfidf_tab_lr", "catboost_tfidf"]
TABLE2 = TABULAR + SHORTCUTS + CLASSIC_TEXT + [TEXT_MAIN] + CLASSIC_MULTIMODAL + FUSION_CANDIDATES
ENCODER_CANDIDATES = [f"text_{k}" for k in ENCODERS]
TABLE3 = CLASSIC_TEXT + ENCODER_CANDIDATES
# Table 6 (E6): eICU has no text, so the text-only models are left out
TABLE6 = (["catboost", "lightgbm", "strokeformer"] + CLASSIC_REMOVAL_BASES
          + [n for m in FUSION_DISPLAY for n in (m, f"{m}_mdrop")])
CLASSIC_REF = "catboost_tfidf"  # the classical reference of story B (specs/03)
CLASSIC_REF_MDROP = "catboost_tfidf_mdrop"  # the same, trained with modality dropout
TABLE7 = ["mmtrans", "mmtrans_tabrand", "mmtrans_tabmlp", "concat", "concat_attnpool"]  # E9 (trimmed plan)
# E7: models run on the temporal split
TEMPORAL = ["catboost", "strokeformer", TEXT_MAIN, "tfidf_tab_lr", "catboost_tfidf"] + GROUPS["late"] + list(FUSION_DISPLAY)
ROBUST_CONDITIONS = ("full",) + tuple(REMOVAL_CONDITIONS)
CONDITION_LABELS = {"full": "Full text", **{c: l.capitalize() for c, l in REMOVAL_LABELS.items()}}
# Table 5 (E5): each text model with both streams, clinical only and radiology only
TABLE5 = [n for m in (TEXT_MAIN, "crossattn", "mmtrans") for n in (m, f"{m}_clinical", f"{m}_radiology")]
N_FOLDS = 5


def _read_seed(d: Path, seed: int, n_folds: int = N_FOLDS) -> tuple[list[pd.DataFrame], list[dict]] | None:
    files = sorted(d.glob("fold*.pkl"))
    if len(files) != n_folds:
        return None
    frames, summ = [], []
    for f in files:
        k = int(f.stem[4:])
        frames.append(pd.read_pickle(f).assign(fold=k, seed=seed))
        js = json.loads(f.with_suffix(".json").read_text())
        js["seed"] = seed  # summaries written before seeds existed have no seed field
        summ.append(js)
    return frames, summ


def load_predictions(results: Path = RESULTS_DIR, n_folds: int = N_FOLDS) -> dict[str, dict]:
    """{experiment: {"pred": DataFrame of all runs (columns fold, seed), "summaries": [run json],
    "seeds": [seeds]}} with every seed whose n_folds folds (1 for the temporal split) have all finished."""
    out = {}
    for name in EXPERIMENTS:
        base = Path(results) / "predictions" / name
        dirs = [(0, base)] + sorted((int(d.name[4:]), d) for d in base.glob("seed*") if d.name[4:].isdigit())
        frames, summ, seeds = [], [], []
        for seed, d in dirs:
            got = _read_seed(d, seed, n_folds)
            if got is None:
                continue
            frames += got[0]
            summ += got[1]
            seeds.append(seed)
        if seeds:
            out[name] = {"pred": pd.concat(frames, ignore_index=True), "seeds": seeds,
                         "summaries": sorted(summ, key=lambda s: (s["seed"], s["fold"]))}
    return out


def fold_metrics(entry: dict, split: str) -> pd.DataFrame:
    """One row per run (seed, fold), at the run's own validation threshold."""
    rows = []
    p = entry["pred"]
    seed_col = p.seed if "seed" in p else pd.Series(0, index=p.index)  # entries without seeds are seed 0
    for s in entry["summaries"]:
        q = p[(p.fold == s["fold"]) & (seed_col == s.get("seed", 0)) & (p.split == split)]
        rows.append({"seed": s.get("seed", 0), "fold": s["fold"],
                     **binary_metrics(q.y.to_numpy(), q.prob.to_numpy(), s["threshold"])})
    return pd.DataFrame(rows)


def recalibrated_test(entry: dict) -> pd.DataFrame:
    """Test rows of every run with `prob` replaced by its Platt recalibration, fitted on the same
    run's validation rows (the raw score is kept in `prob_raw`). Each fold's model puts its scores
    on its own scale; pooling the folds' out-of-fold scores without this step mixes those scales and
    lowers the pooled AUC of a model whose folds disagree, though no fold ranks worse. The map is
    increasing, so the AUC of every fold is unchanged, and it uses validation rows only."""
    p = entry["pred"]
    seed_col = p.seed if "seed" in p else pd.Series(0, index=p.index)
    parts = []
    for (seed, fold), run in p.assign(seed=seed_col).groupby(["seed", "fold"]):
        val, test = run[run.split == "val"], run[run.split == "test"]
        cal = Platt().fit(val.prob.to_numpy(), val.y.to_numpy())
        prob = cal(test.prob.to_numpy()) if cal.b > 0 else test.prob.to_numpy()  # never reverse a ranking
        parts.append(test.assign(prob_raw=test.prob, prob=prob))
    return pd.concat(parts, ignore_index=True)


def pooled_test(entry: dict) -> dict[int, pd.DataFrame]:
    """{seed: that seed's out-of-fold test predictions (recalibrated per run), sorted by row}."""
    p = recalibrated_test(entry)
    return {s: g.sort_values("row").reset_index(drop=True) for s, g in p.groupby("seed")}


def seed_pairs(seeds_a: list[int], seeds_b: list[int]) -> list[tuple[int, int]]:
    """Seed runs compared with each other: same seed when both have it; a model with one seed is
    paired with every seed of the other."""
    if len(seeds_b) == 1:
        return [(s, seeds_b[0]) for s in seeds_a]
    if len(seeds_a) == 1:
        return [(seeds_a[0], s) for s in seeds_b]
    common = [s for s in seeds_a if s in seeds_b]
    if not common:
        raise ValueError(f"no common seed between {seeds_a} and {seeds_b}")
    return [(s, s) for s in common]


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
    ref = next(iter(pooled[names[0]].values())) if names else None
    for n in names:
        for seed, frame in pooled[n].items():
            if not np.array_equal(frame.row.to_numpy(), ref.row.to_numpy()):
                raise ValueError(f"{n} seed {seed}: test rows differ from {names[0]}")
    samples, point, samples_ap, point_ap = {}, {}, {}, {}
    if names:
        boot = bootstrap_auc(ref.y.to_numpy(), {(n, sd): f.prob.to_numpy() for n in names for sd, f in pooled[n].items()},
                             ref.subject_id.to_numpy(), n_boot=n_boot, seed=SEED, level=CI_LEVEL, with_ap=True)
        lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
        for n in names:
            for store, pts, smp, pt in ((samples, point, "_samples", lambda k: boot[k][0]),
                                        (samples_ap, point_ap, "_samples_ap", lambda k: boot["_ap"][k][0])):
                store[n] = np.mean([boot[smp][(n, sd)] for sd in pooled[n]], axis=0)
                ok = store[n][~np.isnan(store[n])]
                pts[n] = (float(np.mean([pt((n, sd)) for sd in pooled[n]])),
                          float(np.quantile(ok, lo_q)), float(np.quantile(ok, hi_q)))
    for n in names:
        fm = fold_metrics(preds[n], "test")
        vm = fold_metrics(preds[n], "val")
        params = [s.get("n_params") for s in preds[n]["summaries"]]
        raw = float(np.mean([roc_auc_score(f.y, f.prob_raw) for f in pooled[n].values()]))
        summary["mimic"][n] = {"mean": fm[METRICS].mean().to_dict(), "std": fm[METRICS].std(ddof=1).to_dict(),
                               "folds": fm.to_dict("records"), "pooled_auc": point[n], "pooled_auc_raw": raw,
                               "pooled_auprc": point_ap[n],
                               "seeds": preds[n]["seeds"],
                               "n_params": params[0] if params[0] is not None and len(set(params)) == 1 else None}
        summary["val"][n] = {"auc": float(vm.auc.mean()), "auc_sd": float(vm.auc.std(ddof=1)),
                             "auprc": float(vm.auprc.mean())}
        if has_eicu(preds[n]):
            em = fold_metrics(preds[n], "eicu")
            ens = eicu_ensemble(preds[n])
            summary["eicu"][n] = {"mean": em[METRICS].mean().to_dict(), "std": em[METRICS].std(ddof=1).to_dict(),
                                  "runs": len(em),
                                  "ensemble_auc": float(binary_metrics(ens.y.to_numpy(), ens.prob.to_numpy(), 0.5)["auc"])}
    summary["_pooled"] = pooled
    summary["_boot"] = samples
    summary["_boot_ap"] = samples_ap
    return summary


def compare(summary: dict, ref: str, names: list[str]) -> dict:
    """Reference model against each of `names` on the pooled test predictions: AUC difference of
    the seed averages with its paired bootstrap CI, and the largest DeLong p over the seed pairs; the
    AUPRC difference with its paired bootstrap CI (same resamples; no DeLong analogue)."""
    pooled, samples = summary["_pooled"], summary["_boot"]
    samples_ap = summary.get("_boot_ap", {})
    out = {}
    if ref not in pooled:
        return out
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    for n in names:
        if n == ref or n not in pooled:
            continue
        tests = []
        for sa, sb in seed_pairs(sorted(pooled[ref]), sorted(pooled[n])):
            a, b = pooled[ref][sa], pooled[n][sb]
            tests.append(delong_test(a.y.to_numpy(), a.prob.to_numpy(), b.prob.to_numpy()))
        auc1 = summary["mimic"][ref]["pooled_auc"][0]
        auc2 = summary["mimic"][n]["pooled_auc"][0]
        diff = samples[ref] - samples[n]
        out[n] = {"auc1": auc1, "auc2": auc2, "diff": auc1 - auc2, "p": max(t["p"] for t in tests),
                  "p_per_pair": [t["p"] for t in tests], "n_pairs": len(tests),
                  "ci": (float(np.nanquantile(diff, lo_q)), float(np.nanquantile(diff, hi_q)))}
        if ref in samples_ap and n in samples_ap:
            ap1, ap2 = summary["mimic"][ref]["pooled_auprc"][0], summary["mimic"][n]["pooled_auprc"][0]
            d_ap = samples_ap[ref] - samples_ap[n]
            out[n].update({"auprc1": ap1, "auprc2": ap2, "diff_auprc": ap1 - ap2,
                           "ci_auprc": (float(np.nanquantile(d_ap, lo_q)), float(np.nanquantile(d_ap, hi_q)))})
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
    head = ["Modality", "Model", "Seeds"] + [LABELS[m] for m in metrics]
    head.insert(4, "Pooled AUC (95% CI)")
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
        cells = [e.modality, label, str(len(s["seeds"]))] + [_fmt(s["mean"][m], s["std"][m]) for m in metrics]
        auc, lo, hi = s["pooled_auc"]
        cells.insert(4, f"{auc:.4f} ({lo:.4f}-{hi:.4f})")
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
    lines = ["| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |",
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
    best_classic_mm, _ = select(preds, CLASSIC_MULTIMODAL)
    pairs = [("Main method vs text only", chosen, TEXT_MAIN),
             ("Main method vs best tabular model (validation)", chosen, best_tab),
             ("Main method vs best classical text + tabular model (validation)", chosen, best_classic_mm),
             ("Best joint fusion vs best late fusion (validation)", best_joint, best_late),
             ("Best late fusion vs text only", best_late, TEXT_MAIN),
             ("Deep text encoder vs TF-IDF (text only)", TEXT_MAIN, "tfidf_lr"),
             ("CatBoost with text-availability flags vs CatBoost", "catboost_flags", "catboost")]
    lines = ["| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | "
             "AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for q, a, b in pairs:
        if a is None or b is None or a == b or a not in preds or b not in preds:
            continue
        t = compare(summary, a, [b])[b]
        lines.append(f"| {q} | {EXPERIMENTS[a].display} | {EXPERIMENTS[b].display} | {t['auc1']:.4f} | {t['auc2']:.4f} | "
                     f"{t['diff']:+.4f} ({t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}) | {_p(t['p'])} | "
                     f"{t['auprc1']:.4f} | {t['auprc2']:.4f} | "
                     f"{t['diff_auprc']:+.4f} ({t['ci_auprc'][0]:+.4f} to {t['ci_auprc'][1]:+.4f}) |")
    return "\n".join(lines)


def stream_comparisons(summary: dict) -> str:
    """For each text model: both streams against each single stream (pooled test)."""
    lines = ["| Model | Both vs | AUC both | AUC single | ΔAUC (both − single), 95% CI | DeLong p | "
             "ΔAUPRC (both − single), 95% CI |", "|---|---|---|---|---|---|---|"]
    for m in (TEXT_MAIN, "crossattn", "mmtrans"):
        for v in ("clinical", "radiology"):
            n = f"{m}_{v}"
            t = compare(summary, m, [n]).get(n)
            if t is None:
                continue
            lines.append(f"| {EXPERIMENTS[m].display} | {v} only | {t['auc1']:.4f} | {t['auc2']:.4f} | "
                         f"{t['diff']:+.4f} ({t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}) | {_p(t['p'])} | "
                         f"{t['diff_auprc']:+.4f} ({t['ci_auprc'][0]:+.4f} to {t['ci_auprc'][1]:+.4f}) |")
    return "\n".join(lines)


def ablation_comparisons(summary: dict) -> str:
    """E9: the attention-pooled concatenation against the plain concatenation (pooled test)."""
    lines = ["| Comparison | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p | ΔAUPRC (A − B), 95% CI |",
             "|---|---|---|---|---|---|"]
    for a, b in (("concat_attnpool", "concat"),):
        t = compare(summary, a, [b]).get(b)
        if t is None:
            continue
        lines.append(f"| {EXPERIMENTS[a].display} − {EXPERIMENTS[b].display} | {t['auc1']:.4f} | {t['auc2']:.4f} | "
                     f"{t['diff']:+.4f} ({t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}) | {_p(t['p'])} | "
                     f"{t['diff_auprc']:+.4f} ({t['ci_auprc'][0]:+.4f} to {t['ci_auprc'][1]:+.4f}) |")
    return "\n".join(lines)


def late_weights_table(preds: dict) -> str:
    lines = ["| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |",
             "|---|---|---|---|---|"]
    for n in GROUPS["late"]:
        if n not in preds:
            continue
        for seed in preds[n]["seeds"]:
            ss = [s for s in preds[n]["summaries"] if s["seed"] == seed]
            ws = [s["weight_tabular"] for s in ss]
            chosen = [s["val_auc_by_weight"][str(s["weight_tabular"])] for s in ss]
            plain = [s["val_auc_by_weight"]["0.5"] for s in ss]
            lines.append(f"| {EXPERIMENTS[n].display} | {seed} | {', '.join(f'{w:.2f}' for w in ws)} | "
                         f"{np.mean(chosen):.4f} | {np.mean(plain):.4f} |")
    return "\n".join(lines)


def eicu_bootstrap(preds: dict, names: list[str], n_boot: int = N_BOOTSTRAP) -> dict:
    """Averaged-probability eICU predictions of each model with patient-bootstrap CIs of AUC and AUPRC,
    on resamples shared by all models (paired differences)."""
    ens = {n: eicu_ensemble(preds[n]) for n in names if n in preds and has_eicu(preds[n])}
    if not ens:
        return {}
    first = next(iter(ens.values()))
    for n, e in ens.items():
        if not np.array_equal(e.row.to_numpy(), first.row.to_numpy()):
            raise ValueError(f"{n}: eICU rows differ")
    boot = bootstrap_auc(first.y.to_numpy(), {n: e.prob.to_numpy() for n, e in ens.items()},
                         first.subject_id.to_numpy(), n_boot=n_boot, seed=SEED, level=CI_LEVEL, with_ap=True)
    return {"ens": ens, "boot": boot}


def eicu_table(summary: dict, names: list[str], ref: str, eb: dict) -> str:
    """eb: eicu_bootstrap of the same models."""
    ref_label = EXPERIMENTS[ref].display
    head = ["Model", "Runs", "AUC (mean ± sd over runs)", "AUC of averaged probability (95% CI)",
            "AUPRC of averaged probability (95% CI)", "F1", "Recall", "Precision", "Specificity",
            f"ΔAUC ({ref_label} − row), 95% CI", f"DeLong p vs {ref_label}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    boot = eb.get("boot", {})
    for n in names:
        s = summary["eicu"].get(n)
        if s is None or n not in boot:
            continue
        auc, a_lo, a_hi = boot[n]
        ap, p_lo, p_hi = boot["_ap"][n]
        diff, p = "-", "-"
        if ref in boot and n != ref:
            a, b = eb["ens"][ref], eb["ens"][n]
            d = boot["_samples"][ref] - boot["_samples"][n]
            diff = f"{boot[ref][0] - auc:+.4f} ({np.nanquantile(d, lo_q):+.4f} to {np.nanquantile(d, hi_q):+.4f})"
            if np.std(a.prob) > 0 and np.std(b.prob) > 0:
                p = _p(delong_test(a.y.to_numpy(), a.prob.to_numpy(), b.prob.to_numpy())["p"])
        label = f"**{EXPERIMENTS[n].display}**" if n == ref else EXPERIMENTS[n].display
        cells = [label, str(s["runs"]), _fmt(s["mean"]["auc"], s["std"]["auc"]), f"{auc:.4f} ({a_lo:.4f}-{a_hi:.4f})",
                 f"{ap:.4f} ({p_lo:.4f}-{p_hi:.4f})",
                 *[_fmt(s["mean"][m], s["std"][m]) for m in ("f1", "recall", "precision", "specificity")], diff, p]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def removal_name(base: str, condition: str) -> str:
    """Experiment of a trained model tested under a condition ('full' is the model itself)."""
    return base if condition == "full" else f"{base}__{condition}"


def robustness_table(summary: dict) -> str:
    """E6: pooled test AUC (95% CI) / pooled AUPRC of each fusion model, trained with and without
    modality dropout, under each test-time text condition; tabular-only models for reference."""
    head = ["Model", "Training"] + [CONDITION_LABELS[c] for c in ROBUST_CONDITIONS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def cell(n):
        m = summary["mimic"].get(n)
        if m is None:
            return "-"
        auc, lo, hi = m["pooled_auc"]
        return f"{auc:.4f} ({lo:.4f}-{hi:.4f}) / {m['pooled_auprc'][0]:.4f}"

    for m, display in FUSION_DISPLAY.items():
        for base, training in ((m, "standard"), (f"{m}_mdrop", "modality dropout")):
            lines.append(f"| {display} | {training} | " + " | ".join(cell(removal_name(base, c)) for c in ROBUST_CONDITIONS)
                         + " |")
    for base in CLASSIC_REMOVAL_BASES:
        if base in summary["mimic"]:
            e = EXPERIMENTS[base]
            training = "modality dropout" if e.dropout else "standard"
            lines.append(f"| {EXPERIMENTS[e.model].display} | {training} | "
                         + " | ".join(cell(removal_name(base, c)) for c in ROBUST_CONDITIONS) + " |")
    for n in ("catboost", "strokeformer"):
        if n in summary["mimic"]:
            lines.append(f"| {EXPERIMENTS[n].display} | tabular only | " + " | ".join([cell(n)] * len(ROBUST_CONDITIONS))
                         + " |")
    return "\n".join(lines)


def robustness_comparisons(summary: dict) -> str:
    """E6: dropout against standard training under each condition, and the dropout model with no text
    against the tabular-only models."""
    lines = ["| Comparison | Test-time text | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p | ΔAUPRC (A − B), 95% CI |",
             "|---|---|---|---|---|---|---|"]

    def row(label, cond, a, b):
        t = compare(summary, a, [b]).get(b)
        if t is None:
            return
        lines.append(f"| {label} | {CONDITION_LABELS[cond]} | {t['auc1']:.4f} | {t['auc2']:.4f} | "
                     f"{t['diff']:+.4f} ({t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}) | {_p(t['p'])} | "
                     f"{t['diff_auprc']:+.4f} ({t['ci_auprc'][0]:+.4f} to {t['ci_auprc'][1]:+.4f}) |")

    for m, display in FUSION_DISPLAY.items():
        for c in ROBUST_CONDITIONS:
            row(f"{display}: dropout − standard", c, removal_name(f"{m}_mdrop", c), removal_name(m, c))
        for tab in ("catboost", "strokeformer"):
            row(f"{display}, dropout, no text − {EXPERIMENTS[tab].display}", "no_text", removal_name(f"{m}_mdrop", "no_text"),
                tab)
        for ref in (CLASSIC_REF, CLASSIC_REF_MDROP):
            for c in ROBUST_CONDITIONS:
                row(f"{display}, dropout − {EXPERIMENTS[ref].display}", c, removal_name(f"{m}_mdrop", c),
                    removal_name(ref, c))
    for c in ROBUST_CONDITIONS:
        row(f"{EXPERIMENTS[CLASSIC_REF].display}: dropout − standard", c, removal_name(CLASSIC_REF_MDROP, c),
            removal_name(CLASSIC_REF, c))
    return "\n".join(lines)


def no_text_thresholds(preds: dict, name: str) -> dict | None:
    """{(seed, fold): threshold F1-optimal on that run's validation rows with both streams removed}, from
    the experiment `<name>__no_text`; None for a model without text input or without that experiment."""
    entry = preds.get(removal_name(name, "no_text"))
    if entry is None:
        return None
    p = entry["pred"]
    p = p[p.split == "val"]
    return {(int(sd), int(k)): float(best_f1_threshold(g.y.to_numpy(), g.prob.to_numpy()))
            for (sd, k), g in p.groupby(["seed", "fold"])}


def eicu_operating_points(preds: dict, names: list[str]) -> str:
    """eICU F1 / recall / precision / specificity (mean ± sd over runs) at the run's full-text threshold
    and, for models with text input, at its no-text threshold (no_text_thresholds)."""
    head = ["Model", "Threshold", "F1", "Recall", "Precision", "Specificity"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in names:
        if n not in preds or not has_eicu(preds[n]):
            continue
        p = preds[n]["pred"]
        p = p[p.split == "eicu"]
        own = {(s["seed"], s["fold"]): s["threshold"] for s in preds[n]["summaries"]}
        nt = no_text_thresholds(preds, n)
        uses_text = EXPERIMENTS[n].modality != "Tabular"
        rows = [("full-text validation" if uses_text else "own (tabular only)", own)]
        if uses_text:
            rows.append(("no-text validation", nt))
        for label, thr in rows:
            if thr is None:
                lines.append(f"| {EXPERIMENTS[n].display} | {label} | not run | | | |")
                continue
            ms = pd.DataFrame([binary_metrics(g.y.to_numpy(), g.prob.to_numpy(), thr[(int(sd), int(k))])
                               for (sd, k), g in p.groupby(["seed", "fold"])])
            cells = [_fmt(ms[m].mean(), ms[m].std(ddof=1)) for m in ("f1", "recall", "precision", "specificity")]
            lines.append(f"| {EXPERIMENTS[n].display} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def eicu_comparisons(eb: dict) -> str:
    """Each dropout model against its standard training, the tabular models and the classical reference,
    on the averaged eICU probability (paired bootstrap CIs on shared resamples; DeLong)."""
    boot = eb.get("boot", {})
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    lines = ["| Comparison | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p | ΔAUPRC (A − B), 95% CI |",
             "|---|---|---|---|---|---|"]
    for m in FUSION_DISPLAY:
        a = f"{m}_mdrop"
        for b in (m, "catboost", "strokeformer", CLASSIC_REF, CLASSIC_REF_MDROP):
            if a not in boot or b not in boot:
                continue
            d = boot["_samples"][a] - boot["_samples"][b]
            d_ap = boot["_samples_ap"][a] - boot["_samples_ap"][b]
            ea, e_b = eb["ens"][a], eb["ens"][b]
            p = delong_test(ea.y.to_numpy(), ea.prob.to_numpy(), e_b.prob.to_numpy())["p"]
            lines.append(f"| {EXPERIMENTS[a].display} − {EXPERIMENTS[b].display} | {boot[a][0]:.4f} | {boot[b][0]:.4f} | "
                         f"{boot[a][0] - boot[b][0]:+.4f} ({np.nanquantile(d, lo_q):+.4f} to {np.nanquantile(d, hi_q):+.4f}) | "
                         f"{_p(p)} | {boot['_ap'][a][0] - boot['_ap'][b][0]:+.4f} "
                         f"({np.nanquantile(d_ap, lo_q):+.4f} to {np.nanquantile(d_ap, hi_q):+.4f}) |")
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


SETTING_NOTES = {
    "S6": "Strict setting at T0 + 6 h", "S12": "Strict setting at T0 + 12 h", "S24": "Strict setting at T0 + 24 h"}
TEMPORAL_DESCRIPTION = (
    "Temporal split (E7): training and validation rows from the anchor-year groups 2008-2016, test rows from "
    "2017-2019; no patient on both sides. One split, so the pooled AUC is that of the one test set (seeds averaged).")
STRICT_DESCRIPTION = (
    "Only what is known at T0 + h: comorbidities from admissions discharged before this one, measurements and "
    "neuro-imaging reports done and stored by T0 + h, no clinical text (it comes from the discharge summary). "
    "Same rows, labels and folds as setting R.")


def write_report(results: Path = RESULTS_DIR, n_boot: int = N_BOOTSTRAP, log=print, with_cohort: bool = True,
                 setting: str = "R", main_method: str | None = None, split: str = "cv") -> str:
    """Tables of one setting and split. main_method: the reference model when it is fixed elsewhere
    (the strict settings and the temporal split compare against the main method chosen in R with
    cross-validation); the validation choice of this setting is still shown."""
    preds = load_predictions(results, N_FOLDS if split == "cv" else 1)
    log(f"report: {len(preds)} finished experiments: {', '.join(preds)}")
    summary = summarize(preds, n_boot)
    tables = Path(results) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    enc_chosen, enc_table = select(preds, ENCODER_CANDIDATES)
    chosen, sel_table = select(preds, FUSION_CANDIDATES)
    ref = main_method if main_method is not None and main_method in preds else chosen
    missing = [n for n in FUSION_CANDIDATES if n not in preds]
    short = ["auc", "auprc", "f1", "recall", "precision"]
    title = "# Results (MIMIC-IV)\n" if setting == "R" else \
        f"# Results (MIMIC-IV, {SETTING_NOTES[setting].lower()})\n\n{STRICT_DESCRIPTION}\n"
    if split == "temporal":
        title = title.replace("MIMIC-IV", "MIMIC-IV, temporal validation", 1) + f"\n{TEMPORAL_DESCRIPTION}\n"
    main_cv = setting == "R" and split == "cv"
    parts = [title,
             "A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal "
             "threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, "
             "each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one "
             "scale (this changes no fold's AUC), "
             f"averaged over seeds; 95% CI from {n_boot} patient-level bootstrap resamples of that average. Val AUC: "
             "mean ± sd over runs on the validation rows, the only basis of model selection (ties within "
             f"{SELECTION_TIE} broken by validation AUPRC). Comparisons on the pooled test predictions: the paired "
             "bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI "
             "of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are "
             "frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. "
             "Classical and rule baselines are deterministic and have one seed.\n"]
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
                  + (f" {'Not finished' if main_cv else 'Not run in this setting'}, so not compared: "
                     f"{', '.join(EXPERIMENTS[n].display for n in missing)}." if missing else "")
                  + (f" Reference of this setting: **{EXPERIMENTS[ref].display}**, the main method chosen in setting R."
                     if ref != chosen else ""),
                  "", "Late fusion weights (chosen per fold on validation AUC):\n", late_weights_table(preds), ""]
    parts += [f"## Table 2. Unimodal and multimodal models (text: {ENCODERS[MAIN_ENCODER].name})\n",
              main_table(summary, TABLE2, METRICS, ref=ref), ""]
    if ref is not None:
        parts += ["### Key comparisons (pooled test)\n", key_comparisons(summary, preds, ref), ""]
    if main_cv and any(n in preds for n in GROUPS["streams"]):
        parts += ["## Table 5. Text streams (E5)\n",
                  "One stream at a time: the other stream is replaced by its placeholder, as for a row without it. "
                  "Same encoder, rows, folds and seeds as the models with both streams.\n",
                  main_table(summary, [n for n in TABLE5 if n in preds], METRICS, ref=ref), "",
                  stream_comparisons(summary), ""]
    if main_cv and any(n in preds for n in GROUPS["dropout"] + GROUPS["removal"]):
        parts += ["## Table 5b. Missing text at test time (E6)\n",
                  "Each trained model predicts the same test rows with a text stream, or both, replaced by its "
                  "placeholder ('both removed' is the input of every eICU row), at its own full-text threshold. "
                  "Modality dropout: during training each row's text is full (p = 0.55), without clinical text, "
                  "without radiology text or without both (0.15 each), drawn anew every epoch. Cells: pooled AUC "
                  "(95% CI) / pooled AUPRC.\n",
                  robustness_table(summary), "", robustness_comparisons(summary), ""]
    if main_cv and any(n in preds for n in GROUPS["ablation"]):
        parts += ["## Table 7. Ablations (E9)\n",
                  "Main method and its variants (tabular encoder: Strokeformer blocks at random initialisation, "
                  "frozen; a trained MLP in place of the Strokeformer), and concatenation with the projected [CLS] "
                  "state or an attention-pooled text vector (learned query). Ablations have one seed; the comparison "
                  "with the main method pairs it with each of its seeds.\n",
                  main_table(summary, [n for n in TABLE7 if n in preds], METRICS, ref=ref), "",
                  ablation_comparisons(summary), ""]
    eb = eicu_bootstrap(preds, TABLE6, n_boot) if main_cv and ref is not None else {}
    if eb:
        parts += ["## Table 6. External validation on eICU (no free text: both streams are placeholders)\n",
                  "Each run's model predicts the whole eICU cohort at its MIMIC-IV validation F1 threshold, unchanged. "
                  "Averaged probability: the mean over all runs of a model; CIs and the paired ΔAUC from "
                  f"{n_boot} patient-level bootstrap resamples; DeLong on the averaged probabilities. Every eICU row "
                  "has the both-removed text, so the classical text + tabular models predict without text too "
                  "(text-only models give every row one score and are left out).\n",
                  eicu_table(summary, TABLE6, ref, eb), "",
                  "### Operating point for rows without text\n",
                  "Mean ± sd over runs. Full-text validation: the run's own threshold. No-text validation: a second "
                  "threshold, F1-optimal on the run's MIMIC-IV validation rows with both streams removed (whether a "
                  "row has any text is known at prediction time; no eICU label is used).\n",
                  eicu_operating_points(preds, TABLE6), "",
                  "### Comparisons on eICU\n",
                  "Averaged probabilities; paired bootstrap CIs on the resamples above; DeLong p.\n",
                  eicu_comparisons(eb), ""]
    parts += ["## All finished models\n", main_table(summary, [n for n in EXPERIMENTS if n in preds], METRICS), ""]
    text = "\n".join(parts)
    (tables / "results.md").write_text(text)
    if eb:
        for n, v in eb["boot"].items():
            if not n.startswith("_"):
                summary["eicu"][n]["ensemble_auc_ci"] = v
                summary["eicu"][n]["ensemble_auprc_ci"] = eb["boot"]["_ap"][n]
    if main_cv and any(n in preds for n in GROUPS["dropout"]):
        robustness_figure(summary, Path(results) / "figures" / "robustness.png")
    serial = {"mimic": summary["mimic"], "val": summary["val"], "eicu": summary["eicu"],
              "setting": setting, "split": split,
              "selection": {"encoder": enc_chosen, "main_method": chosen, "reference": ref,
                            "candidates": sel_table.to_dict("records")},
              "comparisons_vs_main": compare(summary, ref, TABLE2) if ref else {}}
    serial = json.loads(json.dumps(serial, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (tables / "summary.json").write_text(json.dumps(serial, indent=2))
    log(f"report written to {tables / 'results.md'}")
    return text


# Robustness figure (E6, step 7) ----------------------------------------------------------------------
ROBUST_FIGURE = ["mmtrans", "mmtrans_mdrop", "crossattn_mdrop", "catboost_tfidf", "catboost_tfidf_mdrop"]


def robustness_figure(summary: dict, path: Path) -> None:
    """Pooled AUC (95% CI) under each test-time text condition on MIMIC-IV, and the eICU AUC of the averaged
    probability (95% CI), for the fusion and classical references trained with and without modality
    dropout; CatBoost (tabular only) as a dashed reference line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in ROBUST_FIGURE if n in summary["mimic"]]
    labels = [CONDITION_LABELS[c] for c in ROBUST_CONDITIONS] + ["eICU (no text)"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    off = np.linspace(-0.25, 0.25, max(len(names), 1))
    for j, n in enumerate(names):
        pts = [summary["mimic"].get(removal_name(n, c), {}).get("pooled_auc") for c in ROBUST_CONDITIONS]
        pts.append(summary["eicu"].get(n, {}).get("ensemble_auc_ci"))
        xs = [x[i] + off[j] for i, v in enumerate(pts) if v is not None]
        v = np.array([p for p in pts if p is not None], dtype=float)
        if not len(v):
            continue
        e = EXPERIMENTS[n]
        label = (EXPERIMENTS[e.model].display if e.family == "classic_text" else FUSION_DISPLAY.get(e.model, e.display)) + \
            (", modality dropout" if e.dropout else ", standard")
        ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o" if e.dropout else "s",
                    mfc=None if e.dropout else "none", ms=5, capsize=3, label=label)
    if "catboost" in summary["mimic"]:
        ax.axhline(summary["mimic"]["catboost"]["pooled_auc"][0], color="k", ls="--", lw=0.8,
                   label="CatBoost, tabular only (MIMIC-IV)")
        ci = summary["eicu"].get("catboost", {}).get("ensemble_auc_ci")
        if ci is not None:
            ax.plot([x[-1]], [ci[0]], marker="_", ms=18, color="k", label="CatBoost, tabular only (eICU)")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("AUC (95% CI)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Horizons (E2) --------------------------------------------------------------------------------------
def horizon_table(summaries: dict[str, dict], names: list[str]) -> str:
    """summaries: {setting: summary.json of that setting}. One row per model, pooled AUC (95% CI) and
    mean AUPRC per setting."""
    settings = list(summaries)
    lines = ["| Model | " + " | ".join(f"{st} AUC (95% CI) | {st} AUPRC" for st in settings) + " |",
             "|---|" + "---|---|" * len(settings)]
    for n in names:
        cells = []
        for st in settings:
            m = summaries[st]["mimic"].get(n)
            if m is None:
                cells += ["-", "-"]
            else:
                auc, lo, hi = m["pooled_auc"]
                cells += [f"{auc:.4f} ({lo:.4f}-{hi:.4f})", f"{m['mean']['auprc']:.4f}"]
        lines.append(f"| {EXPERIMENTS[n].display} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def horizon_figure(summaries: dict[str, dict], names: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = {st: int(st[1:]) for st in summaries if st.startswith("S")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for j, n in enumerate(names):
        for ax, key in zip(axes, ("auc", "auprc")):
            hs = [h for st, h in sorted(hours.items(), key=lambda x: x[1]) if n in summaries[st]["mimic"]]
            sts = [st for st, h in sorted(hours.items(), key=lambda x: x[1]) if n in summaries[st]["mimic"]]
            if key == "auc":
                v = [summaries[st]["mimic"][n]["pooled_auc"] for st in sts]
                mid, lo, hi = (np.array([x[i] for x in v]) for i in range(3))
                line = ax.errorbar(hs, mid, yerr=[mid - lo, hi - mid], marker="o", ms=4, capsize=3,
                                   label=EXPERIMENTS[n].display)
            else:
                mid = np.array([summaries[st]["mimic"][n]["mean"]["auprc"] for st in sts])
                line = ax.plot(hs, mid, marker="o", ms=4, label=EXPERIMENTS[n].display)
            color = (line.lines[0] if hasattr(line, "lines") else line[0]).get_color()
            if "R" in summaries and n in summaries["R"]["mimic"]:
                r = summaries["R"]["mimic"][n]
                ax.plot([30], [r["pooled_auc"][0] if key == "auc" else r["mean"]["auprc"]], marker="*", ms=10,
                        color=color, linestyle="none")
    for ax, label in zip(axes, ("Pooled AUC (95% CI)", "AUPRC (mean over runs)")):
        ax.set_xticks([6, 12, 24, 30], ["6 h", "12 h", "24 h", "R"])
        ax.set_xlabel("Information available until T0 + h (★ = retrospective setting R)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_horizons(results: Path = RESULTS_DIR, log=print) -> str:
    """R and the strict settings side by side, from each setting's summary.json (run `report` for each
    setting first). Writes results/tables/horizons.md and results/figures/horizon.png."""
    summaries = {}
    for st in ("R",) + HORIZON_SETTINGS:
        base = Path(results) if st == "R" else Path(results) / "settings" / st
        path = base / "tables" / "summary.json"
        if path.exists():
            summaries[st] = json.loads(path.read_text())
    if "R" not in summaries:
        raise FileNotFoundError("run the report of setting R first")
    main = summaries["R"]["selection"]["main_method"]
    strict = [st for st in summaries if st != "R"]
    names = [n for n in EXPERIMENTS if any(n in summaries[st]["mimic"] for st in strict)]
    curve = [n for n in ["catboost", "tfidf_tab_lr", TEXT_MAIN, main] if n is not None]
    text = "\n".join([
        "# Horizons: what is known when (E2)\n", STRICT_DESCRIPTION, "",
        "Pooled AUC: recalibrated out-of-fold test predictions, averaged over seeds, 95% patient-bootstrap CI. "
        "R: the retrospective setting (clinical text from the discharge summary, comorbidity codes of the "
        "admission itself, reports up to T0 + 24 h).\n",
        horizon_table(summaries, names), "", "Figure: `figures/horizon.png`.", ""])
    (Path(results) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(results) / "tables" / "horizons.md").write_text(text)
    horizon_figure(summaries, [n for n in curve if any(n in summaries[st]["mimic"] for st in strict)],
                   Path(results) / "figures" / "horizon.png")
    log(f"horizons written for settings {', '.join(summaries)}")
    return text


# Temporal validation (E7) ---------------------------------------------------------------------------
TEMPORAL_SETTINGS = ("R", "S24")


def write_temporal(log=print) -> str:
    """Cross-validation and the temporal split side by side for settings R and S24, from the
    summary.json of each (run `report` for each first). Writes results/tables/temporal.md."""
    cv, tm = {}, {}
    for st in TEMPORAL_SETTINGS:
        for store, split in ((cv, "cv"), (tm, "temporal")):
            path = results_dir_for(st, split) / "tables" / "summary.json"
            if path.exists():
                store[st] = json.loads(path.read_text())
    if not tm:
        raise FileNotFoundError("run the temporal reports first")
    settings = [st for st in TEMPORAL_SETTINGS if st in tm]
    head = ["Model"] + [h for st in settings for h in (f"{st} CV AUC", f"{st} temporal AUC (95% CI)",
                                                         f"{st} temporal AUPRC")]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in TEMPORAL:
        cells = []
        for st in settings:
            c = cv.get(st, {}).get("mimic", {}).get(n)
            t = tm[st]["mimic"].get(n)
            cells.append("-" if c is None else f"{c['pooled_auc'][0]:.4f}")
            cells += ["-", "-"] if t is None else [f"{t['pooled_auc'][0]:.4f} ({t['pooled_auc'][1]:.4f}-{t['pooled_auc'][2]:.4f})",
                                                   f"{t['pooled_auprc'][0]:.4f}"]
        lines.append(f"| {EXPERIMENTS[n].display} | " + " | ".join(cells) + " |")
    comp = ["| Setting | Reference | Row | ΔAUC (reference − row), 95% CI | DeLong p | ΔAUPRC, 95% CI |",
            "|---|---|---|---|---|---|"]
    for st in settings:
        ref = tm[st]["selection"].get("reference")
        for n, t in tm[st].get("comparisons_vs_main", {}).items():
            if n not in TEMPORAL or "ci_auprc" not in t:
                continue
            comp.append(f"| {st} | {EXPERIMENTS[ref].display} | {EXPERIMENTS[n].display} | {t['diff']:+.4f} "
                        f"({t['ci'][0]:+.4f} to {t['ci'][1]:+.4f}) | {_p(t['p'])} | {t['diff_auprc']:+.4f} "
                        f"({t['ci_auprc'][0]:+.4f} to {t['ci_auprc'][1]:+.4f}) |")
    text = "\n".join(["# Temporal validation (E7)\n", TEMPORAL_DESCRIPTION, "",
                      "CV AUC: pooled AUC of the 5-fold cross-validation of the same setting. Temporal: pooled AUC with "
                      "95% patient-bootstrap CI and pooled AUPRC on the 2017-2019 test rows.\n",
                      "\n".join(lines), "", "## Against the main method (temporal test rows)\n", "\n".join(comp), ""])
    (RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tables" / "temporal.md").write_text(text)
    log(f"temporal summary written for settings {', '.join(settings)}")
    return text
