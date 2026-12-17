"""Paths and hyperparameters of the experiments (phase 2). One place, no hidden defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TEXT_CACHE_DIR = REPO_ROOT / "data" / "text_cache"
RESULTS_DIR = REPO_ROOT / "results"
# Prediction settings (specs/03-paper-experiments.md): R is the retrospective cohort; S<h> is the strict
# view at T0 + h (data-builder views.py). Every setting has the same rows and folds.
SETTING_COHORTS = {"R": "mimic_stroke", "S6": "mimic_strict6", "S12": "mimic_strict12", "S24": "mimic_strict24"}
HORIZON_SETTINGS = ("S6", "S12", "S24")


SPLITS = ("cv", "temporal")  # 5-fold cross-validation (splits.json) or the temporal split of E7


def results_dir_for(setting: str, split: str = "cv") -> Path:
    """Cross-validation: R keeps the top-level results folder; a strict setting writes to
    results/settings/<setting>. Temporal split (E7): results/temporal/<setting>."""
    if setting not in SETTING_COHORTS:
        raise ValueError(f"unknown setting {setting}; known: {', '.join(SETTING_COHORTS)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}; known: {', '.join(SPLITS)}")
    if split == "temporal":
        return RESULTS_DIR / "temporal" / setting
    return RESULTS_DIR if setting == "R" else RESULTS_DIR / "settings" / setting
HF_HOME = REPO_ROOT / "data" / "hf_cache"
# Official Strokeformer code and pre-trained transformer blocks (Cao et al. 2025), used unchanged
STROKEFORMER_DIR = REPO_ROOT / "third_party" / "Strokeformer"
STROKEFORMER_CHECKPOINT = STROKEFORMER_DIR / "modelBest" / "selected_layers.pth"
STROKEFORMER_CHECKPOINT_MD5 = "ab0abdd3a58ba7a0d7cab256e318476c"  # same file as the paper's original code
os.environ.setdefault("HF_HOME", str(HF_HOME))

SEED = 42

# Text --------------------------------------------------------------------------------------------
CLINICAL_PLACEHOLDER = "no clinical history"
RADIOLOGY_PLACEHOLDER = "no radiology report"
MASK_MARK = "[MASK]"  # de-identification marker written by the data builder
# The cohort's model text, as written by the data builder (stroke_data.text.build_model_text).
MODEL_TEXT = "clinical: {clinical} [SEP] radiology: {radiology}"


@dataclass(frozen=True)
class Encoder:
    key: str
    name: str  # display name used in tables
    hf_id: str
    max_len: int
    global_cls: bool = False  # Longformer: global attention on the first token


ENCODERS = {
    "clinicalbert": Encoder("clinicalbert", "ClinicalBERT", "emilyalsentzer/Bio_ClinicalBERT", 512),
    "longformer": Encoder("longformer", "ClinicalLongformer", "yikuan8/Clinical-Longformer", 1024, True),
    "bioclinicalmodernbert": Encoder("bioclinicalmodernbert", "BioClinicalModernBERT",
                                     "thomas-sounack/BioClinical-ModernBERT-base", 1024),
    "clinicalmodernbert": Encoder("clinicalmodernbert", "ClinicalModernBERT", "Simonlee711/Clinical_ModernBERT", 1024),
}
# Text encoder of every fusion model: the best text-only encoder of Table 3 on validation (rule:
# SELECTION_TIE below). Set before any fusion model is trained; the report warns if the rule now
# picks another encoder.
MAIN_ENCODER = "bioclinicalmodernbert"
TEXT_VARIANTS = ("both", "clinical", "radiology")  # which streams are kept; the other is the placeholder


# Models and training -----------------------------------------------------------------------------
@dataclass(frozen=True)
class TabularArch:
    """FT-Transformer baseline (the Strokeformer architecture is fixed by its official code)."""
    d_token: int = 192
    n_blocks: int = 3
    n_heads: int = 8
    attention_dropout: float = 0.2
    ffn_dropout: float = 0.1
    residual_dropout: float = 0.0


@dataclass(frozen=True)
class FusionArch:
    d_model: int = 256  # shared bottleneck dimension (paper: d_model)
    n_heads: int = 4  # cross-attention heads (paper: h)
    attention_dropout: float = 0.1
    head_hidden: int = 256
    head_dropout: float = 0.2
    mmtrans_layers: int = 2  # MM-Trans baseline: joint transformer depth
    text_dropout: float = 0.1  # dropout on projected text tokens
    # E9 ablation `mmtrans_tabmlp` (specs/03): MLP tabular encoder giving one token of the Strokeformer width
    mlp_hidden: int = 256
    mlp_cat_embedding: int = 8
    mlp_dropout: float = 0.1
    mlp_out: int = 192


@dataclass(frozen=True)
class TrainConfig:
    """Paper section 4.4: AdamW, lr 1e-4, batch 12, linear warmup, <= 10 epochs, best val loss."""
    lr: float = 1e-4
    weight_decay: float = 1e-2
    batch_size: int = 12
    max_epochs: int = 10
    patience: int = 3
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    num_workers: int = 6
    eval_batch_size: int = 8  # inference only (results do not depend on it); small so MM-Trans fits next to other jobs


@dataclass(frozen=True)
class Settings:
    tabular: TabularArch = field(default_factory=TabularArch)
    fusion: FusionArch = field(default_factory=FusionArch)
    train: TrainConfig = field(default_factory=TrainConfig)


SETTINGS = Settings()

# Evaluation --------------------------------------------------------------------------------------
N_BOOTSTRAP = 2000
CI_LEVEL = 0.95
# Late fusion: weight of the tabular member's probability, chosen per fold on validation AUC
LATE_WEIGHTS = tuple(round(0.05 * i, 2) for i in range(21))
# Model selection on validation (mean over folds): AUC differences below this are ties, broken by
# validation AUPRC. Used for the text encoder of the fusion models and for the main fusion method.
SELECTION_TIE = 0.002
# Step 7 explanations (E10-E13; specs/03, "Step 7 protocol")
EXPLAIN_FOLD = 0  # E11-E13 explain the fold-0 models (seed 0) on fold-0 test rows
SHAP_ROWS, SHAP_BACKGROUND, SHAP_SAMPLES = 1000, 200, 200  # E11: rows explained, background rows, samples per row
IG_STEPS = 32  # E12: midpoint-rule steps of Integrated Gradients
DELETION_K = (1, 5, 10, 20)  # E12: tokens deleted per row
DELETION_RANDOM_DRAWS = 3  # E12: random deletions per row, averaged
WORD_MIN_ROWS = 50  # E12: a word is listed only when at least this many rows of the class contain it
CASE_CONFIDENT_FP = 0.5  # E13: a false positive is confident at this recalibrated probability or above
# Supplement (specs/03, "Supplement material"): eICU hospitals in the per-hospital analysis need this many
# strokes and this many non-strokes; |SMD| above SMD_SHIFT marks a shift between MIMIC-IV and eICU
SITE_MIN_CLASS = 20
SMD_SHIFT = 0.1
# eICU external validation (Table 6, E6): every model trained in setting R with cross-validation also
# predicts the eICU cohort. Models trained while this was off get their eICU predictions from their
# saved checkpoints (`run.py eicu`), without retraining. Opened by the user on 2026-12-16.
PREDICT_EICU = True
# E6 modality dropout: for each training row and epoch, the text input is drawn from these conditions.
# A stream the row does not have cannot be removed, so for such a row the draw changes nothing.
MODALITY_DROPOUT = {"full": 0.55, "no_clinical": 0.15, "no_radiology": 0.15, "no_text": 0.15}
# E6 evaluation: the trained model is tested with text removed (store variant that holds the input;
# None = both streams are placeholders, the input of every eICU row).
REMOVAL_CONDITIONS = {"no_radiology": "clinical", "no_clinical": "radiology", "no_text": None}
