"""Experiment registry and the per-fold runner.

For every experiment and fold the runner trains on the fold's training rows, selects the model on
its validation rows, picks the F1-optimal decision threshold on the validation rows, and predicts
the validation rows, the test rows and (when PREDICT_EICU) the whole eICU cohort. Predictions go to
results/predictions/<experiment>/fold<k>.pkl with a fold<k>.json summary next to it.

Seeds: seed 0 is the original run (paths above, random seed SEED + k). Seed s > 0 repeats the
experiment with random seed SEED + k + 1000 s and writes results/predictions/<experiment>/seed<s>/.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from . import classic, textbase
from .config import ENCODERS, LATE_WEIGHTS, MAIN_ENCODER, PREDICT_EICU, SEED, SETTING_COHORTS, SETTINGS, results_dir_for
from .data import Cohort, Fold, TabularPreprocessor, class_weights, load_cohort, load_folds
from .metrics import best_f1_threshold, binary_metrics
from .models import FUSION_MODELS, TabTransformer, TabularModel, TextOnlyModel
from .strokeformer import StrokeformerModel
from .textenc import TokenStore, store_dir
from .train import RowDataset, fit, predict


@dataclass(frozen=True)
class Exp:
    name: str
    display: str
    modality: str  # Tabular / Text / Tab + Text
    family: str  # classic, classic_text, rule, tabnet, tabular_nn, text_nn, fusion_nn, late
    model: str = ""
    encoder: str = ""
    variant: str = "both"
    members: tuple = ()  # late fusion: (tabular model, text model)


TEXT_STREAMS = ("clinical", "radiology")  # E5 store variants

_EXPS = [
    Exp("lr", "Logistic Regression", "Tabular", "classic", "lr"),
    Exp("svm", "SVM (RBF, Nystroem)", "Tabular", "classic", "svm"),
    Exp("rf", "Random Forest", "Tabular", "classic", "rf"),
    Exp("xgboost", "XGBoost", "Tabular", "classic", "xgboost"),
    Exp("lightgbm", "LightGBM", "Tabular", "classic", "lightgbm"),
    Exp("catboost", "CatBoost", "Tabular", "classic", "catboost"),
    Exp("tabnet", "TabNet", "Tabular", "tabnet", "tabnet"),
    Exp("tabtransformer", "TabTransformer", "Tabular", "tabular_nn", "tabtransformer"),
    Exp("ft_transformer", "FT-Transformer", "Tabular", "tabular_nn", "ft"),
    Exp("strokeformer", "Strokeformer", "Tabular", "tabular_nn", "strokeformer"),
    *[Exp(f"text_{k}", e.name, "Text", "text_nn", "textonly", encoder=k) for k, e in ENCODERS.items()],
    Exp(f"late_strokeformer_{MAIN_ENCODER}", f"Late fusion (Strokeformer + {ENCODERS[MAIN_ENCODER].name})",
        "Tab + Text", "late", members=("strokeformer", f"text_{MAIN_ENCODER}")),
    Exp(f"late_catboost_{MAIN_ENCODER}", f"Late fusion (CatBoost + {ENCODERS[MAIN_ENCODER].name})",
        "Tab + Text", "late", members=("catboost", f"text_{MAIN_ENCODER}")),
    # classical baselines on the text and on text availability (E1, specs/03)
    Exp("flag_radiology", "Neuro-imaging report present (flag alone)", "Availability", "rule", "has_radiology"),
    Exp("catboost_flags", "CatBoost + text-availability flags", "Tabular + flags", "classic_text", "catboost_flags"),
    Exp("tfidf_lr", "TF-IDF + logistic regression", "Text", "classic_text", "tfidf_lr"),
    Exp("tfidf_tab_lr", "TF-IDF + tabular, logistic regression", "Tab + Text", "classic_text", "tfidf_tab_lr"),
    Exp("catboost_tfidf", "CatBoost, tabular + TF-IDF SVD", "Tab + Text", "classic_text", "catboost_tfidf"),
    Exp("concat", "Feature concatenation", "Tab + Text", "fusion_nn", "concat", MAIN_ENCODER),
    Exp("crossattn", "Cross-attention fusion (paper)", "Tab + Text", "fusion_nn", "crossattn", MAIN_ENCODER),
    Exp("medfuse", "MedFuse-style fusion (adapted)", "Tab + Text", "fusion_nn", "medfuse", MAIN_ENCODER),
    Exp("mmtrans", "MM-Trans (early fusion)", "Tab + Text", "fusion_nn", "mmtrans", MAIN_ENCODER),
    # E5 (specs/03): one text stream only, the other set to its placeholder (stores "clinical", "radiology")
    *[Exp(f"text_{MAIN_ENCODER}_{v}", f"{ENCODERS[MAIN_ENCODER].name}, {v} text only", "Text", "text_nn", "textonly",
          MAIN_ENCODER, variant=v) for v in TEXT_STREAMS],
    *[Exp(f"{m}_{v}", f"{d}, {v} text only", "Tab + Text", "fusion_nn", m, MAIN_ENCODER, variant=v)
      for m, d in (("crossattn", "Cross-attention fusion (paper)"), ("mmtrans", "MM-Trans (early fusion)"))
      for v in TEXT_STREAMS],
]
EXPERIMENTS = {e.name: e for e in _EXPS}
GROUPS = {
    "classic": ["lr", "svm", "rf", "xgboost", "lightgbm", "catboost"],
    "tabular_dl": ["tabnet", "tabtransformer", "ft_transformer", "strokeformer"],
    "text": [f"text_{k}" for k in ENCODERS],
    "fusion": ["concat", "crossattn", "medfuse", "mmtrans"],
    "late": [f"late_strokeformer_{MAIN_ENCODER}", f"late_catboost_{MAIN_ENCODER}"],
    "shortcut": ["flag_radiology", "catboost_flags"],
    "classic_text": ["tfidf_lr", "tfidf_tab_lr", "catboost_tfidf"],
    "streams": [f"{m}_{v}" for m in (f"text_{MAIN_ENCODER}", "crossattn", "mmtrans") for v in TEXT_STREAMS],
}
GROUPS["all"] = [n for g in ("classic", "shortcut", "classic_text", "tabular_dl", "text", "fusion", "late", "streams")
                 for n in GROUPS[g]]


# Shared state ----------------------------------------------------------------------------------
class Context:
    """Cohorts and folds of one setting (R or a strict view), loaded once per process. `mimic` is the
    setting's MIMIC cohort; results go to the setting's own folder."""

    _instances: dict = {}

    def __init__(self, processed_dir=None, results_dir: Path | None = None, text_root=None, setting: str = "R"):
        kw = {} if processed_dir is None else {"processed_dir": processed_dir}
        self.setting = setting
        self.mimic: Cohort = load_cohort(SETTING_COHORTS[setting], **kw)
        self.eicu: Cohort = load_cohort("eicu_stroke", **kw)
        self.folds: list[Fold] = load_folds(self.mimic, **kw)
        self.results = Path(results_dir) if results_dir is not None else results_dir_for(setting)
        self.text_root = text_root
        self._stores: dict = {}

    @classmethod
    def get(cls, setting: str = "R") -> "Context":
        if setting not in cls._instances:
            cls._instances[setting] = cls(setting=setting)
        return cls._instances[setting]

    def store(self, encoder: str, variant: str, cohort: Cohort) -> TokenStore:
        key = (encoder, variant, cohort.name)
        if key not in self._stores:
            kw = {} if self.text_root is None else {"root": self.text_root}
            s = TokenStore(store_dir(encoder, variant, cohort.name, **kw))
            s.check_rows(cohort.ids)
            self._stores[key] = s
        return self._stores[key]

    def pred_path(self, name: str, k: int, seed: int = 0) -> Path:
        return self.results / "predictions" / name / seed_dir(seed) / f"fold{k}.pkl"

    def ckpt_path(self, name: str, k: int, seed: int, suffix: str) -> Path:
        return self.results / "checkpoints" / name / seed_dir(seed) / f"fold{k}{suffix}"


def seed_dir(seed: int) -> str:
    """Sub-folder of a seed's files: none for seed 0 (the original run), seed<s> otherwise."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    return "" if seed == 0 else f"seed{seed}"


def run_seed(fold: Fold, seed: int) -> int:
    """Random seed of one (fold, seed) run; seed 0 keeps the original SEED + k."""
    return SEED + fold.k + 1000 * seed


def _pred_splits(ctx: Context, fold: Fold) -> list[tuple[str, np.ndarray]]:
    """(split, rows) to predict: validation and test rows, and the eICU cohort when enabled."""
    out = [("val", fold.val), ("test", fold.test)]
    if PREDICT_EICU:
        out.append(("eicu", np.arange(len(ctx.eicu.df))))
    return out


def _records(ctx: Context, fold: Fold, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    parts = []
    for split, rows, cohort in (("val", fold.val, ctx.mimic), ("test", fold.test, ctx.mimic),
                                ("eicu", np.arange(len(ctx.eicu.df)), ctx.eicu)):
        if split not in preds:
            continue
        parts.append(pd.DataFrame({"split": split, "row": rows, "hadm_id": cohort.ids[rows],
                                   "subject_id": cohort.groups[rows], "y": cohort.y[rows], "prob": preds[split]}))
    return pd.concat(parts, ignore_index=True)


def _save(ctx: Context, exp: Exp, fold: Fold, preds: dict, info: dict, log, seed: int = 0) -> dict:
    yv = ctx.mimic.y[fold.val]
    thr = best_f1_threshold(yv, preds["val"])
    df = _records(ctx, fold, preds)
    path = ctx.pred_path(exp.name, fold.k, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    summary = {"experiment": exp.name, "fold": fold.k, "seed": seed, "threshold": thr,
               "val": binary_metrics(yv, preds["val"], thr),
               "test": binary_metrics(ctx.mimic.y[fold.test], preds["test"], thr),
               "eicu": binary_metrics(ctx.eicu.y, preds["eicu"], thr) if "eicu" in preds else None,
               "spec": asdict(exp), **info}
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=str))
    t = summary["test"]
    eicu = f"; eICU AUC {summary['eicu']['auc']:.4f}" if summary["eicu"] else ""
    tag = f" seed {seed}" if seed else ""
    log(f"  {exp.name} fold {fold.k}{tag}: val AUC {summary['val']['auc']:.4f}, test AUC {t['auc']:.4f} "
        f"AUPRC {t['auprc']:.4f} F1 {t['f1']:.4f} (thr {thr:.3f}){eicu}")
    return summary


def _tab_arrays(ctx: Context, fold: Fold):
    prep = TabularPreprocessor(ctx.mimic.numeric, ctx.mimic.categorical).fit(ctx.mimic.df.iloc[fold.train])
    arrays = {s: prep.transform(ctx.mimic.df.iloc[getattr(fold, s)]) for s in ("train", "val", "test")}
    if PREDICT_EICU:
        arrays["eicu"] = prep.transform(ctx.eicu.df)
    return prep, arrays


# Families --------------------------------------------------------------------------------------
def _run_classic(ctx, exp, fold, device, log, seed=0):
    prep, A = _tab_arrays(ctx, fold)
    kind = exp.model
    mode = classic.INPUT[kind]
    n_num, n_cat = len(prep.numeric), len(prep.categorical)

    def design(split):
        xn, xc = A[split]
        if mode == "onehot":
            return prep.one_hot(xn, xc)
        if mode == "ordinal":
            return np.concatenate([xn, xc.astype(np.float32)], axis=1)
        df = pd.DataFrame(xn, columns=prep.numeric)
        for j, c in enumerate(prep.categorical):
            df[c] = xc[:, j]
        return df

    X = {s: design(s) for s in A}
    y = {"train": ctx.mimic.y[fold.train], "val": ctx.mimic.y[fold.val]}
    cat_idx = list(range(n_num, n_num + n_cat)) if mode == "catboost" else None
    t = time.time()
    model, params, grid = classic.grid_search(kind, X["train"], y["train"], X["val"], y["val"], run_seed(fold, seed),
                                              n_num, n_cat, cat_idx, log)
    preds = {s: model.predict_proba(X[s])[:, 1] for s, _ in _pred_splits(ctx, fold)}
    ckpt = ctx.ckpt_path(exp.name, fold.k, seed, ".pkl")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"model": model, "params": params}, ckpt)
    return preds, {"params": params, "grid": grid, "seconds": round(time.time() - t, 1)}


def _split_frames(ctx: Context, fold: Fold) -> dict[str, pd.DataFrame]:
    out = {"train": ctx.mimic.df.iloc[fold.train], "val": ctx.mimic.df.iloc[fold.val],
           "test": ctx.mimic.df.iloc[fold.test]}
    if PREDICT_EICU:
        out["eicu"] = ctx.eicu.df
    return out


def _run_classic_text(ctx, exp, fold, device, log, seed=0):
    prep, A = _tab_arrays(ctx, fold)
    frames = _split_frames(ctx, fold)
    texts = {s: f["text"] for s, f in frames.items()}
    flags = {s: f[textbase.FLAGS].fillna(0).to_numpy(dtype=np.float32) for s, f in frames.items()}
    y = {"train": ctx.mimic.y[fold.train], "val": ctx.mimic.y[fold.val]}
    return textbase.run(exp.model, texts, flags, prep, A, y, run_seed(fold, seed), log)


def _run_rule(ctx, exp, fold, device, log, seed=0):
    """A single column used as the score, no training."""
    frames = _split_frames(ctx, fold)
    return {s: frames[s][exp.model].fillna(0).to_numpy(dtype=float) for s, _ in _pred_splits(ctx, fold)}, {}


def _run_tabnet(ctx, exp, fold, device, log, seed=0):
    from pytorch_tabnet.tab_model import TabNetClassifier

    prep, A = _tab_arrays(ctx, fold)
    n_num = len(prep.numeric)
    X = {s: np.concatenate([A[s][0], A[s][1].astype(np.float32)], axis=1) for s in A}
    t = time.time()
    model = TabNetClassifier(n_d=32, n_a=32, n_steps=5, gamma=1.5, lambda_sparse=1e-4,
                             cat_idxs=list(range(n_num, n_num + len(prep.categorical))), cat_dims=prep.cardinalities,
                             cat_emb_dim=3, optimizer_params={"lr": 2e-2},
                             scheduler_fn=torch.optim.lr_scheduler.StepLR,
                             scheduler_params={"step_size": 10, "gamma": 0.9}, mask_type="sparsemax",
                             seed=run_seed(fold, seed), device_name=device, verbose=0)
    model.fit(X["train"], ctx.mimic.y[fold.train], eval_set=[(X["val"], ctx.mimic.y[fold.val])],
              eval_name=["val"], eval_metric=["auc"], max_epochs=100, patience=15, batch_size=1024,
              virtual_batch_size=128, weights=1, drop_last=False)
    preds = {s: model.predict_proba(X[s])[:, 1] for s, _ in _pred_splits(ctx, fold)}
    log(f"    tabnet best epoch {model.best_epoch}, val AUC {model.best_cost:.4f}")
    return preds, {"best_epoch": int(model.best_epoch), "best_val_auc": float(model.best_cost),
                   "selected_on": "val_auc", "seconds": round(time.time() - t, 1)}


def build_nn(exp: Exp, prep: TabularPreprocessor, d_text: int | None):
    n_num, cards = len(prep.numeric), prep.cardinalities
    if exp.model == "ft":
        return TabularModel(n_num, cards, SETTINGS.tabular)
    if exp.model == "strokeformer":
        return StrokeformerModel(n_num, cards)
    if exp.model == "tabtransformer":
        return TabTransformer(n_num, cards)
    if exp.model == "textonly":
        return TextOnlyModel(d_text, SETTINGS.fusion)
    return FUSION_MODELS[exp.model](n_num, cards, d_text, SETTINGS.fusion)


def _run_nn(ctx, exp, fold, device, log, seed=0):
    prep, A = _tab_arrays(ctx, fold)
    uses_text = exp.family in ("text_nn", "fusion_nn")
    stores = {}
    d_text = None
    if uses_text:
        stores = {"mimic": ctx.store(exp.encoder, exp.variant, ctx.mimic)}
        if PREDICT_EICU:
            stores["eicu"] = ctx.store(exp.encoder, exp.variant, ctx.eicu)
        d_text = stores["mimic"].hidden
    torch.manual_seed(run_seed(fold, seed))
    model = build_nn(exp, prep, d_text)

    def ds(split):
        rows = getattr(fold, split) if split != "eicu" else np.arange(len(ctx.eicu.df))
        y = ctx.mimic.y[rows] if split != "eicu" else ctx.eicu.y
        store = stores.get("eicu" if split == "eicu" else "mimic")
        return RowDataset(*A[split], y, store, rows if store is not None else None)

    alpha = class_weights(ctx.mimic.y[fold.train])
    t = time.time()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  {exp.name} fold {fold.k}: {n_params:,} trainable parameters, alpha {alpha[0]:.3f}/{alpha[1]:.3f}")
    if stores.get("mimic") is not None:
        log(f"    text states read from {stores['mimic'].states_file}")
    info = fit(model, ds("train"), ds("val"), SETTINGS.train, alpha, device, run_seed(fold, seed), log)
    preds = {s: predict(model, ds(s), device, SETTINGS.train.eval_batch_size, SETTINGS.train.num_workers)
             for s, _ in _pred_splits(ctx, fold)}
    ckpt = ctx.ckpt_path(exp.name, fold.k, seed, ".pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
    return preds, {**info, "n_params": n_params, "alpha": alpha, "seconds": round(time.time() - t, 1)}


def late_weight(y_val: np.ndarray, p_tab: np.ndarray, p_text: np.ndarray,
                weights=LATE_WEIGHTS) -> tuple[float, dict]:
    """Weight w of the tabular member in w * p_tab + (1 - w) * p_text with the highest validation
    AUC. Ties go to the weight nearest 0.5 (the plain average of the paper's late fusion)."""
    scores = {float(w): float(roc_auc_score(y_val, w * p_tab + (1 - w) * p_text)) for w in weights}
    best = max(scores.values())
    tied = [w for w, a in scores.items() if a >= best - 1e-12]
    return min(tied, key=lambda w: (abs(w - 0.5), w)), scores


def member_seed(name: str, seed: int) -> int:
    """Seed of a late-fusion member: deterministic families (classical models) exist only as seed 0."""
    return 0 if EXPERIMENTS[name].family in SINGLE_SEED_FAMILIES else seed


def _run_late(ctx, exp, fold, device, log, seed=0):
    """Probability-level late fusion of a tabular and a text model, with the mixing weight chosen
    on the fold's validation rows. Seed s combines the members' seed-s runs (seed 0 for classical
    members, which have one run)."""
    member = {}
    for m in exp.members:
        p = ctx.pred_path(m, fold.k, member_seed(m, seed))
        if not p.exists():
            raise FileNotFoundError(f"late fusion {exp.name} needs {m} fold {fold.k} seed {member_seed(m, seed)} first")
        prob = pd.read_pickle(p).set_index(["split", "row"])["prob"]
        member[m] = {}
        for split, rows in _pred_splits(ctx, fold):
            if split not in prob.index.get_level_values(0):
                raise ValueError(f"late fusion {exp.name}: {m} has no {split} predictions")
            v = prob.loc[split].reindex(rows).to_numpy()
            if np.isnan(v).any():
                raise ValueError(f"late fusion {exp.name}: missing {m} predictions in {split}")
            member[m][split] = v
    tab, text = exp.members
    w, scores = late_weight(ctx.mimic.y[fold.val], member[tab]["val"], member[text]["val"])
    log(f"    {exp.name} fold {fold.k}: tabular weight {w:.2f} (val AUC {scores[w]:.4f}; "
        f"plain average {scores[0.5]:.4f})")
    preds = {s: w * member[tab][s] + (1 - w) * member[text][s] for s, _ in _pred_splits(ctx, fold)}
    return preds, {"members": list(exp.members), "member_seeds": [member_seed(m, seed) for m in exp.members],
                   "weight_tabular": w, "val_auc_by_weight": scores}


RUNNERS = {"classic": _run_classic, "classic_text": _run_classic_text, "rule": _run_rule, "tabnet": _run_tabnet,
           "tabular_nn": _run_nn, "text_nn": _run_nn, "fusion_nn": _run_nn, "late": _run_late}
# Families whose result does not depend on a random seed worth repeating: only seed 0 is run.
SINGLE_SEED_FAMILIES = ("classic", "classic_text", "rule")


def run_experiment(name: str, folds: list[int] | None = None, device: str = "cuda", force: bool = False,
                   ctx: Context | None = None, log=print, seed: int = 0, setting: str = "R") -> list[dict]:
    exp = EXPERIMENTS[name]
    if seed and exp.family in SINGLE_SEED_FAMILIES:
        raise ValueError(f"{name}: the {exp.family} family is run with seed 0 only")
    ctx = ctx or Context.get(setting)
    if ctx.setting != setting:
        raise ValueError(f"context is setting {ctx.setting}, asked for {setting}")
    out = []
    for fold in ctx.folds:
        if folds is not None and fold.k not in folds:
            continue
        path = ctx.pred_path(name, fold.k, seed)
        tag = f" seed {seed}" if seed else ""
        if path.exists() and path.with_suffix(".json").exists() and not force:
            log(f"  {name} fold {fold.k}{tag}: done already")
            out.append(json.loads(path.with_suffix(".json").read_text()))
            continue
        log(f"{name} fold {fold.k}{tag}")
        preds, info = RUNNERS[exp.family](ctx, exp, fold, device, log, seed)
        out.append(_save(ctx, exp, fold, preds, info, log, seed))
    return out
