"""Experiment registry and the per-fold runner.

For every experiment and fold the runner trains on the fold's training rows, selects the model on
its validation rows, picks the F1-optimal decision threshold on the validation rows, and predicts
the validation rows, the test rows and (when PREDICT_EICU) the whole eICU cohort. Predictions go to
results/predictions/<experiment>/fold<k>.pkl with a fold<k>.json summary next to it.

Seeds: seed 0 is the original run (paths above, random seed SEED + k). Seed s > 0 repeats the
experiment with random seed SEED + k + 1000 s and writes results/predictions/<experiment>/seed<s>/.

Splits: "cv" is the 5-fold cross-validation; "temporal" (E7) is one split by anchor-year group, run as
fold 0 in results/temporal/<setting>/. eICU is predicted only in setting R with cross-validation.

E6 (specs/03): `<model>_mdrop` trains with modality dropout (config.MODALITY_DROPOUT); the "removal"
family `<model>__<condition>` takes a trained model's checkpoint and predicts the same validation and
test rows with text removed (config.REMOVAL_CONDITIONS), at the trained model's own threshold.
Step 5b: the same for the classical text + tabular references (CLASSIC_REMOVAL_BASES), whose model
is refitted at its selected grid point (text_pipeline); that refit also gives their eICU predictions.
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
from .config import (ENCODERS, LATE_WEIGHTS, MAIN_ENCODER, MODALITY_DROPOUT, PREDICT_EICU, PROCESSED_DIR,
                     REMOVAL_CONDITIONS, SEED, SETTING_COHORTS, SETTINGS, SPLITS, results_dir_for)
from .data import Cohort, Fold, TabularPreprocessor, class_weights, load_cohort, load_folds, load_temporal_split
from .metrics import best_f1_threshold, binary_metrics
from .models import FUSION_MODELS, TabTransformer, TabularModel, TextOnlyModel
from .strokeformer import StrokeformerModel
from .textenc import TokenStore, store_dir
from .train import MixedTextDataset, RowDataset, fit, predict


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
    dropout: bool = False  # E6: modality dropout during training
    base: str = ""  # removal family: the trained experiment whose checkpoints are evaluated
    condition: str = ""  # removal family: a key of REMOVAL_CONDITIONS


TEXT_STREAMS = ("clinical", "radiology")  # E5 store variants
FUSION_DISPLAY = {"crossattn": "Cross-attention fusion (paper)", "mmtrans": "MM-Trans (early fusion)"}
REMOVAL_LABELS = {"no_radiology": "radiology removed", "no_clinical": "clinical removed", "no_text": "both removed"}
DROPOUT_BASES = [m for m in FUSION_DISPLAY] + [f"{m}_mdrop" for m in FUSION_DISPLAY]  # E6 models tested with text removed
# step 5b: the classical references (and CatBoost + TF-IDF trained with modality dropout), tested the same way
CLASSIC_REMOVAL_BASES = list(textbase.PIPELINE_KINDS) + ["catboost_tfidf_mdrop"]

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
      for m, d in FUSION_DISPLAY.items() for v in TEXT_STREAMS],
    # E6 (specs/03): modality dropout during training
    *[Exp(f"{m}_mdrop", f"{d}, modality dropout", "Tab + Text", "fusion_nn", m, MAIN_ENCODER, dropout=True)
      for m, d in FUSION_DISPLAY.items()],
    # E9 ablations of the main method (trimmed plan, specs/03)
    Exp("mmtrans_tabrand", "MM-Trans, Strokeformer blocks random-init (frozen)", "Tab + Text", "fusion_nn",
        "mmtrans_tabrand", MAIN_ENCODER),
    Exp("mmtrans_tabmlp", "MM-Trans, MLP tabular encoder", "Tab + Text", "fusion_nn", "mmtrans_tabmlp", MAIN_ENCODER),
    Exp("concat_attnpool", "Feature concatenation, attention-pooled text", "Tab + Text", "fusion_nn", "concat_attnpool",
        MAIN_ENCODER),
    # classical reference trained with the same modality dropout (step 5b, specs/03)
    Exp("catboost_tfidf_mdrop", "CatBoost, tabular + TF-IDF SVD, modality dropout", "Tab + Text", "classic_text",
        "catboost_tfidf", dropout=True),
]
_EXPS += [Exp(f"{b.name}__{c}", f"{b.display}, test: {REMOVAL_LABELS[c]}", "Tab + Text", "removal", b.model, b.encoder,
              base=b.name, condition=c)
          for b in _EXPS if b.name in DROPOUT_BASES + CLASSIC_REMOVAL_BASES for c in REMOVAL_CONDITIONS]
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
    "dropout": [f"{m}_mdrop" for m in FUSION_DISPLAY] + ["catboost_tfidf_mdrop"],
    "ablation": ["mmtrans_tabrand", "mmtrans_tabmlp", "concat_attnpool"],
    "removal": [f"{b}__{c}" for b in DROPOUT_BASES + CLASSIC_REMOVAL_BASES for c in REMOVAL_CONDITIONS],
}
GROUPS["all"] = [n for g in ("classic", "shortcut", "classic_text", "tabular_dl", "text", "fusion", "late", "streams",
                             "dropout", "removal", "ablation") for n in GROUPS[g]]


# Shared state ----------------------------------------------------------------------------------
class Context:
    """Cohorts and folds of one setting (R or a strict view) and split (cross-validation or the
    temporal split), loaded once per process. `mimic` is the setting's MIMIC cohort; results go to the
    folder of the setting and split."""

    _instances: dict = {}

    def __init__(self, processed_dir=None, results_dir: Path | None = None, text_root=None, setting: str = "R",
                 split: str = "cv"):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split}")
        kw = {} if processed_dir is None else {"processed_dir": processed_dir}
        self.setting, self.split = setting, split
        self.processed_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
        self.mimic: Cohort = load_cohort(SETTING_COHORTS[setting], **kw)
        self.eicu: Cohort = load_cohort("eicu_stroke", **kw)
        self.folds: list[Fold] = load_folds(self.mimic, **kw) if split == "cv" else [load_temporal_split(self.mimic, **kw)]
        self.results = Path(results_dir) if results_dir is not None else results_dir_for(setting, split)
        self.text_root = text_root
        self._stores: dict = {}

    @classmethod
    def get(cls, setting: str = "R", split: str = "cv") -> "Context":
        if (setting, split) not in cls._instances:
            cls._instances[(setting, split)] = cls(setting=setting, split=split)
        return cls._instances[(setting, split)]

    @property
    def with_eicu(self) -> bool:
        """eICU is predicted by the models of setting R with cross-validation (the strict views and the
        temporal split have no eICU counterpart)."""
        return PREDICT_EICU and self.setting == "R" and self.split == "cv"

    def no_text_store(self, encoder: str) -> TokenStore:
        """The eICU store: every eICU row is the one 'both streams removed' sequence."""
        s = self.store(encoder, "both", self.eicu)
        if len(np.unique(s.row_seq)) != 1:
            raise ValueError(f"{s.path}: expected one sequence (eICU has no text)")
        return s

    def text_source(self, encoder: str, condition: str, rows: np.ndarray) -> tuple[TokenStore, np.ndarray]:
        """Store and store rows that hold the text input of MIMIC `rows` under a condition: 'full' or
        a key of REMOVAL_CONDITIONS."""
        if condition == "full":
            return self.store(encoder, "both", self.mimic), np.asarray(rows)
        variant = REMOVAL_CONDITIONS[condition]
        if variant is None:
            return self.no_text_store(encoder), np.zeros(len(rows), dtype=np.int64)
        return self.store(encoder, variant, self.mimic), np.asarray(rows)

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
    if ctx.with_eicu:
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
    """info["fixed_threshold"], when given, replaces the F1-optimal threshold of these validation rows
    (removal family: the trained model keeps its own threshold)."""
    yv = ctx.mimic.y[fold.val]
    fixed = info.pop("fixed_threshold", None)
    thr = best_f1_threshold(yv, preds["val"]) if fixed is None else fixed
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


def _tab_arrays(ctx: Context, fold: Fold, eicu: bool | None = None):
    """Preprocessing fitted on the fold's training rows, and the arrays of its parts (and of the eICU
    cohort when eicu, by default ctx.with_eicu). The fit is deterministic: refitting it reproduces the
    arrays a saved model was trained on."""
    prep = TabularPreprocessor(ctx.mimic.numeric, ctx.mimic.categorical).fit(ctx.mimic.df.iloc[fold.train])
    arrays = {s: prep.transform(ctx.mimic.df.iloc[getattr(fold, s)]) for s in ("train", "val", "test")}
    if ctx.with_eicu if eicu is None else eicu:
        arrays["eicu"] = prep.transform(ctx.eicu.df)
    return prep, arrays


def _classic_design(prep: TabularPreprocessor, xn: np.ndarray, xc: np.ndarray, mode: str):
    """Input of a classical model: one-hot, ordinal codes, or a frame with categorical columns (CatBoost)."""
    if mode == "onehot":
        return prep.one_hot(xn, xc)
    if mode == "ordinal":
        return np.concatenate([xn, xc.astype(np.float32)], axis=1)
    df = pd.DataFrame(xn, columns=prep.numeric)
    for j, c in enumerate(prep.categorical):
        df[c] = xc[:, j]
    return df


# Families --------------------------------------------------------------------------------------
def _run_classic(ctx, exp, fold, device, log, seed=0):
    prep, A = _tab_arrays(ctx, fold)
    kind = exp.model
    mode = classic.INPUT[kind]
    n_num, n_cat = len(prep.numeric), len(prep.categorical)
    X = {s: _classic_design(prep, *A[s], mode) for s in A}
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
    if ctx.with_eicu:
        out["eicu"] = ctx.eicu.df
    return out


def _run_classic_text(ctx, exp, fold, device, log, seed=0):
    prep, A = _tab_arrays(ctx, fold)
    frames = _split_frames(ctx, fold)
    texts = {s: f["text"] for s, f in frames.items()}
    flags = {s: f[textbase.FLAGS].fillna(0).to_numpy(dtype=np.float32) for s, f in frames.items()}
    y = {"train": ctx.mimic.y[fold.train], "val": ctx.mimic.y[fold.val]}
    train_aug = None
    if exp.dropout:  # every training row once per dropout condition, weighted by its probability
        train_aug = [(textbase.condition_texts(frames["train"], c), MODALITY_DROPOUT[c]) for c in MODALITY_DROPOUT]
    preds, info = textbase.run(exp.model, texts, flags, prep, A, y, run_seed(fold, seed), log, train_aug=train_aug)
    pipe = info.pop("_pipeline", None)
    if pipe is not None:  # kept for the removal runs and eICU (text_pipeline)
        ckpt = ctx.ckpt_path(exp.name, fold.k, seed, ".pkl")
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"pipeline": pipe, "max_gap": 0.0}, ckpt)
    return preds, info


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
        if ctx.with_eicu:
            stores["eicu"] = ctx.store(exp.encoder, exp.variant, ctx.eicu)
        d_text = stores["mimic"].hidden
    torch.manual_seed(run_seed(fold, seed))
    model = build_nn(exp, prep, d_text)

    def ds(split):
        rows = getattr(fold, split) if split != "eicu" else np.arange(len(ctx.eicu.df))
        y = ctx.mimic.y[rows] if split != "eicu" else ctx.eicu.y
        if split == "train" and exp.dropout:
            if exp.variant != "both":
                raise ValueError("modality dropout needs both streams")
            conds = list(MODALITY_DROPOUT)
            return MixedTextDataset(*A[split], y, [ctx.text_source(exp.encoder, c, rows) for c in conds],
                                    [MODALITY_DROPOUT[c] for c in conds], run_seed(fold, seed))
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


def _load_nn(ctx: Context, exp: Exp, fold: Fold, seed: int, prep: TabularPreprocessor, d_text: int | None, device):
    ckpt = ctx.ckpt_path(exp.name, fold.k, seed, ".pt")
    if not ckpt.exists():
        raise FileNotFoundError(f"{exp.name} fold {fold.k} seed {seed}: no checkpoint {ckpt}")
    model = build_nn(exp, prep, d_text)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(device).eval()


def text_pipeline(ctx: Context, exp: Exp, fold: Fold, log=print) -> textbase.TextPipeline:
    """Step 5b: the fitted model of a classical text + tabular run (seed 0), which is not saved at training.
    It is refitted on the fold's training rows at the grid point in the run's summary, saved as the
    run's checkpoint, and reused. Either way it must reproduce the run's saved validation and test
    predictions."""
    summ = ctx.pred_path(exp.name, fold.k).with_suffix(".json")
    if not summ.exists():
        raise FileNotFoundError(f"{exp.name} fold {fold.k} has not run")
    prep, A = _tab_arrays(ctx, fold, eicu=False)
    frames = _split_frames(ctx, fold)
    ckpt = ctx.ckpt_path(exp.name, fold.k, 0, ".pkl")
    if ckpt.exists():
        pipe = pd.read_pickle(ckpt)["pipeline"]
    elif exp.dropout:
        raise FileNotFoundError(f"{exp.name} fold {fold.k}: no saved model {ckpt} (a dropout model is not refitted)")
    else:
        params = json.loads(summ.read_text())["params"]
        t = time.time()
        pipe = textbase.fit_pipeline(exp.model, params, {s: frames[s]["text"] for s in ("train", "val")}, prep,
                                     {s: A[s] for s in ("train", "val")},
                                     {"train": ctx.mimic.y[fold.train], "val": ctx.mimic.y[fold.val]}, run_seed(fold, 0))
        log(f"    {exp.name} fold {fold.k}: refitted at {params} ({time.time() - t:.0f}s)")
    saved = pd.read_pickle(ctx.pred_path(exp.name, fold.k))
    gap = 0.0
    for s in ("val", "test"):
        p = pipe.predict(frames[s]["text"], *A[s])
        ref = saved[saved.split == s].set_index("row").prob.reindex(getattr(fold, s)).to_numpy()
        gap = max(gap, float(np.max(np.abs(ref - p))))
    if not gap <= 1e-4:
        raise ValueError(f"{exp.name} fold {fold.k}: refitted model differs from the saved predictions "
                         f"(max gap {gap:.2e})")
    if not ckpt.exists():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"pipeline": pipe, "max_gap": gap}, ckpt)
    log(f"    {exp.name} fold {fold.k}: reproduces its saved predictions (max gap {gap:.1e})")
    return pipe


def _run_removal(ctx, exp, fold, device, log, seed=0):
    """E6: the trained model `exp.base` (same fold and seed) predicts the validation and test rows with
    text removed. Nothing is trained; the threshold stays the trained model's own (full-text validation)."""
    base = EXPERIMENTS[exp.base]
    summ = ctx.pred_path(base.name, fold.k, seed).with_suffix(".json")
    if not summ.exists():
        raise FileNotFoundError(f"{exp.name} needs {base.name} fold {fold.k} seed {seed} first")
    prep, A = _tab_arrays(ctx, fold, eicu=False)
    if base.family == "classic_text":
        pipe = text_pipeline(ctx, base, fold, log)
        preds = {s: pipe.predict(textbase.condition_texts(ctx.mimic.df.iloc[getattr(fold, s)], exp.condition), *A[s])
                 for s in ("val", "test")}
    else:
        src = {s: ctx.text_source(base.encoder, exp.condition, getattr(fold, s)) for s in ("val", "test")}
        model = _load_nn(ctx, base, fold, seed, prep, src["val"][0].hidden, device)
        cfg = SETTINGS.train
        preds = {s: predict(model, RowDataset(*A[s], ctx.mimic.y[getattr(fold, s)], *src[s]), device,
                            cfg.eval_batch_size, cfg.num_workers) for s in ("val", "test")}
    thr = json.loads(summ.read_text())["threshold"]
    log(f"    {exp.name} fold {fold.k}: {base.name} with {REMOVAL_LABELS[exp.condition]}")
    return preds, {"base": base.name, "condition": exp.condition, "fixed_threshold": thr,
                   "threshold_source": f"{base.name} (full-text validation rows)"}


RUNNERS = {"classic": _run_classic, "classic_text": _run_classic_text, "rule": _run_rule, "tabnet": _run_tabnet,
           "tabular_nn": _run_nn, "text_nn": _run_nn, "fusion_nn": _run_nn, "late": _run_late,
           "removal": _run_removal}
# Families whose result does not depend on a random seed worth repeating: only seed 0 is run.
SINGLE_SEED_FAMILIES = ("classic", "classic_text", "rule")


def run_experiment(name: str, folds: list[int] | None = None, device: str = "cuda", force: bool = False,
                   ctx: Context | None = None, log=print, seed: int = 0, setting: str = "R",
                   split: str = "cv") -> list[dict]:
    exp = EXPERIMENTS[name]
    if seed and (exp.family in SINGLE_SEED_FAMILIES
                 or (exp.family == "removal" and EXPERIMENTS[exp.base].family in SINGLE_SEED_FAMILIES)):
        raise ValueError(f"{name}: the {exp.family} family is run with seed 0 only")
    ctx = ctx or Context.get(setting, split)
    if ctx.setting != setting or ctx.split != split:
        raise ValueError(f"context is setting {ctx.setting} / {ctx.split}, asked for {setting} / {split}")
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


# eICU predictions from saved checkpoints ---------------------------------------------------------
EICU_FAMILIES = ("classic", "classic_text", "tabular_nn", "text_nn", "fusion_nn")
N_CHECK = 256  # test rows predicted again to check that the reloaded model is the saved one


def add_eicu(name: str, folds: list[int] | None = None, device: str = "cuda", seed: int = 0,
             ctx: Context | None = None, log=print, force: bool = False) -> list[dict]:
    """eICU predictions of a model trained before PREDICT_EICU was on. For each fold the preprocessing
    is refitted on the same training rows (deterministic), the saved model is reloaded, and it
    predicts the eICU cohort; the rows are added to the fold's predictions and the metrics (at the
    run's own threshold) to its summary. The reloaded model must reproduce its saved test predictions."""
    exp = EXPERIMENTS[name]
    if exp.family not in EICU_FAMILIES or (exp.family == "classic_text" and exp.model not in textbase.PIPELINE_KINDS):
        raise ValueError(f"{name}: no eICU predictions from checkpoints for the {exp.family} family")
    if seed and exp.family in SINGLE_SEED_FAMILIES:
        raise ValueError(f"{name}: the {exp.family} family is run with seed 0 only")
    ctx = ctx or Context.get("R", "cv")
    if not ctx.with_eicu:
        raise ValueError("eICU is predicted in setting R with cross-validation only (and PREDICT_EICU on)")
    out = []
    for fold in ctx.folds:
        if folds is not None and fold.k not in folds:
            continue
        path = ctx.pred_path(name, fold.k, seed)
        js = path.with_suffix(".json")
        if not (path.exists() and js.exists()):
            raise FileNotFoundError(f"{name} fold {fold.k} seed {seed} has not run")
        pred = pd.read_pickle(path)
        summary = json.loads(js.read_text())
        if (pred.split == "eicu").any() and not force:
            log(f"  {name} fold {fold.k} seed {seed}: eICU done already")
            out.append(summary)
            continue
        prep, A = _tab_arrays(ctx, fold, eicu=True)
        check = fold.test[:N_CHECK]
        xt = tuple(a[:N_CHECK] for a in A["test"])
        if exp.family == "classic":
            model = pd.read_pickle(ctx.ckpt_path(name, fold.k, seed, ".pkl"))["model"]
            mode = classic.INPUT[exp.model]
            p_eicu = model.predict_proba(_classic_design(prep, *A["eicu"], mode))[:, 1]
            p_check = model.predict_proba(_classic_design(prep, *xt, mode))[:, 1]
        elif exp.family == "classic_text":
            pipe = text_pipeline(ctx, exp, fold, log)
            p_eicu = pipe.predict(ctx.eicu.df["text"], *A["eicu"])
            p_check = pipe.predict(ctx.mimic.df["text"].iloc[check], *xt)
        else:
            uses_text = exp.family in ("text_nn", "fusion_nn")
            st_m = ctx.store(exp.encoder, exp.variant, ctx.mimic) if uses_text else None
            st_e = ctx.store(exp.encoder, exp.variant, ctx.eicu) if uses_text else None
            model = _load_nn(ctx, exp, fold, seed, prep, st_m.hidden if uses_text else None, device)
            cfg = SETTINGS.train
            n_e = len(ctx.eicu.df)
            p_eicu = predict(model, RowDataset(*A["eicu"], ctx.eicu.y, st_e, np.arange(n_e) if uses_text else None),
                             device, cfg.eval_batch_size, cfg.num_workers)
            p_check = predict(model, RowDataset(*xt, ctx.mimic.y[check], st_m, check if uses_text else None),
                              device, cfg.eval_batch_size, cfg.num_workers)
        saved = pred[pred.split == "test"].set_index("row").prob.reindex(check).to_numpy()
        gap = float(np.max(np.abs(saved - p_check)))
        if not gap <= 1e-4:
            raise ValueError(f"{name} fold {fold.k} seed {seed}: reloaded model differs from the saved "
                             f"predictions (max gap {gap:.2e})")
        recs = _records(ctx, fold, {"eicu": p_eicu})
        pd.concat([pred[pred.split != "eicu"], recs], ignore_index=True).to_pickle(path)
        summary["eicu"] = binary_metrics(ctx.eicu.y, p_eicu, summary["threshold"])
        summary["eicu_from_checkpoint"] = {"check_rows": len(check), "max_gap": gap}
        js.write_text(json.dumps(summary, indent=2, default=str))
        log(f"  {name} fold {fold.k} seed {seed}: eICU AUC {summary['eicu']['auc']:.4f} "
            f"(reload check: max gap {gap:.1e} on {len(check)} test rows)")
        out.append(summary)
    return out
