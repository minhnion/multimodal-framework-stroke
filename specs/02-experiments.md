# Experiments and analyses

Phase 2 of the reproduction of *A Cross-Attention Multimodal Framework for Stroke Prediction*: the
models, the evaluation protocol, the paper's tables (1-6), its figures (2-3) and the significance
tests, run on the data built in phase 1 (`specs/01-data-build.md`). As in phase 1, the paper is
followed where it is explicit and workable. Every other choice is written down here with its reason,
and only one version of each experiment exists.

Code: `src/stroke_exp/`, command line `src/run.py`, tests `src/tests/`. All hyperparameters:
`src/stroke_exp/config.py`.

**Order of work (decided 2026-12-06).** The paper's choices are not taken on trust; each is
re-derived on validation data, in this order:
1. Table 3: text-only models of the four encoders. The best on validation becomes the text encoder of
   every fusion model.
2. Table 2: tabular-only, text-only and all fusion candidates with that encoder. The fusion candidate
   best on validation becomes the main method. The paper's cross-attention model is one candidate,
   not the presumed winner.
3. Later, after review: ablations of the main method (Table 4), text streams (Table 5), eICU (Table 6)
   and the analyses, all on the main method.
The first run (all fusion models on ClinicalModernBERT, a self-written Strokeformer) is archived in
`results_frozen_v1/` and is not part of the report.

**Next phase (2026-12-13).** The experiments for our own paper (classical baselines, strict setting,
seeds, calibration, robustness, external and temporal validation, ablations, explanations) are
designed in `specs/03-paper-experiments.md`. That file overrides point 3 above.

## Data used

- MIMIC-IV cohort: 65,391 ICU admissions, 5,503 strokes (8.42%, natural rate), with the 5 patient-grouped
  folds of `splits.json`. Each fold has train / val (12.5% of the training pool) / test parts.
- eICU cohort: 155,986 stays, 10,018 strokes. External test only. It has no free text, so both text
  streams are the placeholders.
- Tabular preprocessing is fitted on each fold's training rows only. Numeric features: training median
  imputation, then z-score. Categorical features: training mode imputation, then ordinal codes. Linear
  models get one-hot categoricals. CatBoost gets the categorical columns natively.

## Protocol shared by all models

- Train on the fold's training rows.
- Select hyperparameters or the checkpoint on the validation rows.
- Report on the test rows.
- Every model handles class imbalance with the paper's balanced weights, α_c = N / (2 N_c):
  - neural networks: weighted BCE (eq. 19);
  - sklearn models and CatBoost: balanced class weights;
  - XGBoost and LightGBM: balanced sample weights;
  - TabNet: its balanced sampler.
- **Decision threshold.** At 8.4% prevalence the threshold 0.5 is meaningless for a model trained with
  balanced weights. Each model therefore uses the threshold that maximises F1 on its validation rows,
  applied unchanged to the test rows and to eICU. F1, recall, precision, accuracy and specificity are
  all reported at that threshold.
- **Metrics.**
  - Main numbers: AUC (primary), AUPRC (added; informative at low prevalence), F1, recall, precision,
    accuracy and specificity, as mean ± sd over the 5 test folds. The paper reports this fold average.
  - Pooled AUC: computed on all out-of-fold test predictions together. Its 95% CI comes from 2,000
    bootstrap resamples of patients, because admissions of one patient are correlated.
  - DeLong's test (paper ref. 20) compares the reference model of a table (Table 2: the selected main
    method; Table 3: the selected encoder) with every other row on the pooled predictions. A paired
    bootstrap CI of the AUC difference is reported as well.
- **Model selection: validation only.** Mean validation AUC over the 5 folds; candidates within 0.002
  of the best are tied and the tie goes to the higher mean validation AUPRC. This picks the fusion
  encoder (Table 3) and the main method (Table 2). Test rows play no part in any choice.
- **eICU (opened by the user on 2026-12-16, `PREDICT_EICU = True`).** Each run's model predicts the
  whole cohort at its own MIMIC-IV threshold. Models trained before that day get their eICU predictions
  from their saved checkpoints (`run.py eicu`), with no retraining. The table gives the mean over runs,
  and the AUC and AUPRC of the runs' averaged probability with patient-bootstrap CIs. Details are in
  specs/03, E6.

## Neural network training (paper section 4.4)

- AdamW, learning rate 1e-4, weight decay 0.01, batch size 12, gradient clipping at 1.0.
- Linear warmup over 10% of the planned steps, then linear decay.
- At most 10 epochs. **The checkpoint with the highest validation AUC is kept**, and training stops after
  3 epochs without improvement (added, to save compute). The paper keeps the lowest validation loss.
  At the natural stroke rate the positive-class weight is about 5.9 (paper: 1.36), and the weighted
  validation loss jumps between epochs (for example 0.57, 0.79, 0.57) while the validation AUC moves
  smoothly; the loss rule kept epochs with clearly lower AUC (Strokeformer fold 0: AUC 0.792 kept,
  0.815 available; BioClinical-ModernBERT text-only fold 0: 0.928 kept, 0.937 available). AUC is the
  primary metric and already decides every other choice. TabNet early-stops on validation AUC too.
  Gradient boosting keeps its standard early stopping on validation log-loss for the number of rounds;
  its hyperparameters are chosen on validation AUC.
- One seed per fold (42 + fold).

## Text encoders: public checkpoints, frozen, states cached

- **Every text encoder is the public checkpoint, frozen, in every experiment** (text-only and fusion;
  decided with the user for a uniform, fair comparison). The paper keeps ClinicalModernBERT frozen in
  its model, and Table 3 picks the encoder for that frozen role. Fine-tuning would also need about
  250-330 GPU-hours on the shared GPUs.
- **Fusion encoder: the Table 3 winner on validation** (rule above), fixed in `config.MAIN_ENCODER`
  before any fusion model is trained. With the earlier loss-based checkpoints the order was
  Clinical-Longformer 0.9375, BioClinical-ModernBERT 0.9371 (a tie, broken by validation AUPRC 0.815 vs
  0.805), ClinicalBERT 0.9313, ClinicalModernBERT 0.9254. The text-only models are re-run with
  AUC-based checkpoints and the choice is re-checked; the report warns if the rule and the config
  disagree.
- The last-layer hidden states of every admission are computed once per (encoder, text variant) and
  stored as int8 with a per-dimension affine map (`data/text_cache/`, 20-27 GB per variant). The map
  (mean, and the 99.999th percentile of |x - mean| / 127) is fitted once per encoder on 400 MIMIC
  sequences and shared by all variants and cohorts. Storage error: about 1% relative (cosine 0.99997);
  about 0.0015% of values are clipped, mostly on [SEP] states. The encoder forward itself runs under
  fp16 autocast and matches a float32 forward to about 5e-4 relative error.
- Training reads token states in random row order, which the shared HDD serves at about 25 MB/s
  (about 100 min per epoch). A store in use is therefore copied to RAM first (`run.py stage`, to
  `/dev/shm/stroke_text_cache`); `TokenStore` reads the copy when its meta.json matches. With it an
  epoch takes about 2.5 min (7 min for MM-Trans).
- The GPUs are shared and nearly full; a CUDA out-of-memory error during a step waits 30 s and
  retries the step (`train.retry_oom`). Inference uses batches of 16.
- **Input layout.** `[CLS] clinical: <clinical text> [SEP] radiology: <radiology text> [SEP]` (eq. 8),
  with the placeholders for missing streams. The data builder writes `[MASK]` for de-identified text;
  it is mapped to each tokenizer's own mask token.
- **Token budget.** 1,024 tokens per admission (512 for ClinicalBERT, its maximum). This truncates 8.5% of
  admissions. Plain end truncation would cut the radiology stream first, and that stream carries the
  neuro-imaging findings. So when the two streams do not fit, a stream shorter than half the budget is
  kept whole and the other is cut; otherwise each stream gets half.

| Key | Model | Hugging Face id | Max tokens |
|---|---|---|---|
| clinicalbert | ClinicalBERT | emilyalsentzer/Bio_ClinicalBERT | 512 |
| longformer | ClinicalLongformer | yikuan8/Clinical-Longformer | 1024 (global attention on [CLS]) |
| bioclinicalmodernbert | BioClinicalModernBERT | thomas-sounack/BioClinical-ModernBERT-base | 1024 |
| clinicalmodernbert | ClinicalModernBERT | Simonlee711/Clinical_ModernBERT | 1024 |

The `Simonlee711/Clinical_ModernBERT` checkpoint is stored in BERT format (22 layers, absolute positions,
`model_type: bert`). It loads completely as `BertModel`: only the unused pooler is new. A masked-token
check gives sensible clinical completions for all four encoders.

## Models

**Strokeformer: the official code and checkpoint** (`third_party/Strokeformer`, Cao et al. 2025; the
user confirmed with the paper's authors that this is the network to use). `stroke_exp/strokeformer.py`
imports its `FITransformer_model.py` unchanged and follows its `main.py`:
- `FITransformer.make_default(23 numeric, 8 categorical cardinalities, d_out=1)`: feature tokens, then a
  per-feature MLP (192-96-192, ReLU, dropout 0.2), then 3 pre-norm blocks (d = 192, 8 heads, ReGLU),
  no [CLS] token. The pooled vector is the token mean of the first block's output plus that of the
  last block's output; the head is LayerNorm, ReLU, Linear.
- `modelBest/selected_layers.pth` (46 tensors, the 3 blocks, pre-trained by the authors with
  self-supervision on Covertype; md5 equal to the file the paper's original code used) is loaded with
  `strict=False`. The loader checks that every tensor arrived.
- The pre-trained blocks are **frozen**, as in `main.py`; the feature tokens, per-feature MLPs and head
  (1.17M parameters) are trained. This is the same rule as for the text encoders: pre-trained
  backbones frozen, new layers trained.
- Inputs as in its datasets: z-scored numerics and 0-based categorical codes. Two necessary
  differences: the z-score and the imputation are fitted on the training rows (the official code
  normalises over the whole dataset), and missing values are imputed (the official code drops rows
  with any missing value; MIMIC-IV has missing values, and dropping rows would change the cohort).
- Not used: the official training script (it evaluates every fold on the last fold's test loader) and
  `FITransformer_<k>_modelBestParameters` (fine-tuned on the authors' hospital data, 2 numeric and 12
  categorical features).
- The Strokeformer baseline and every fusion model use this network. Fusion models take
  h_tab = W_proj LayerNorm(pooled), the vector the official head reads (paper eq. 3 uses a [CLS] state;
  the official Strokeformer has none). MM-Trans takes the 31 last-block feature tokens.

**FT-Transformer** (Table 2 baseline) is the standard network of Gorishniy et al., trained from scratch:
feature tokens (eqs. 1-2), a prepended [CLS] (eq. 3), 3 pre-norm blocks, d = 192, 8 heads, ReGLU.

| Experiment | Table | Model |
|---|---|---|
| lr, svm, rf, xgboost, lightgbm, catboost | 2 | grid search on validation AUC; boosting with early stopping on validation; SVM is RBF through a Nystroem map (exact kernel SVM is infeasible on 46k rows) + Platt scaling |
| tabnet | 2 | pytorch-tabnet, n_d = n_a = 32, 5 steps, early stopping on validation log-loss |
| tabtransformer | 2 | Huang et al.: contextual embeddings of the 8 categorical columns + normalised numerics -> MLP |
| ft_transformer | 2 | FT-Transformer from scratch |
| strokeformer | 2 | official Strokeformer (above) with its own head |
| text_<encoder> | 2, 3 | text only. The fusion head with the tabular query replaced by one learned query: projection (eq. 10), 4-head attention, [LayerNorm(q + attn) ‖ h_pool] -> MLP. Its text branch is identical to the cross-attention model's. A frozen [CLS] of an MLM-only encoder is a poor sentence vector, so attention pooling is the fair text-only counterpart |
| late_strokeformer_bioclinicalmodernbert, late_catboost_bioclinicalmodernbert | 2 | w · p_tab + (1 − w) · p_text, w on a 0.05 grid chosen per fold on validation AUC (ties: nearest 0.5, the paper's plain average). The CatBoost variant pairs the text model with the strongest tabular model |
| concat | 2 | [h_tab ‖ h_pool] -> MLP head: the cross-attention model without its attention term |
| crossattn | 2 | paper eqs. 7-17: 4-head attention of h_tab over the projected text tokens (padding masked); h_fuse = [LayerNorm(h_tab + MHCA) ‖ h_pool], h_pool the projected [CLS] state; MLP head (256 hidden, ReLU, dropout 0.2); d_model = 256 |
| medfuse | 2 | MedFuse adapted: the modality vectors [h_tab, projected mean of the text states] form a sequence for an LSTM; its last state feeds the MLP head |
| mmtrans | 2 | MM-Trans adapted as early fusion: a joint 2-layer transformer over [CLS; Strokeformer feature tokens; text tokens], with modality embeddings |

Dropped from the paper's Table 2: the TabNet + ClinicalBERT late fusion (it mixes components used by no
other model, so it answers none of the comparisons); the probability-level late fusions above take
its place. Every model reports its number of trainable parameters.

Differences from the original code (reference only):
- It loaded, per fold, a Strokeformer already trained tabular-only (itself started from
  `selected_layers.pth`) and froze all of it inside the fusion model, contrary to paper section 3.5.
  Here the Strokeformer's new layers train jointly with the fusion model; only its pre-trained blocks
  are frozen.
- It chose each fold's checkpoint by AUC on the fold's test rows (its validation loader was the test
  fold). Here only validation rows are used.
- Its "cross-attention" attends over a sequence of length 1: one pooled text vector. A softmax over one
  key is always 1, so that layer reduces to a linear map. The model here attends over the text tokens,
  as the paper's equations say.
- It had no MedFuse, MM-Trans or TabNet code. Those baselines are written here from their papers.

## Analyses

Not yet re-run on the current models: they will be run on the main method selected in Table 2. The
code below still names the cross-attention model.

- **Informative missingness** (paper 6.2):
  - stroke rate by text availability;
  - test performance of the main models by subgroup: radiology present or absent, clinical text absent;
  - recall by stroke subtype and by position of the stroke code;
  - the trained cross-attention model evaluated with the radiology stream, the clinical stream or
    both removed at test time. "Both removed" is exactly the eICU input.
- **SHAP** (paper 6.3.1, Fig. 2):
  - GradientExplainer on the tabular inputs of the cross-attention model. Each patient's own text is
    held fixed, and categoricals enter as one-hot vectors through their embedding tables;
  - the same on the Strokeformer baseline;
  - CatBoost's exact tree SHAP;
  - fold 0, 1,000 test rows, 200 training rows as background.
- **Cross-attention** (paper 6.3.2, Fig. 3):
  - attention mass on clinical tokens, radiology tokens and special tokens by class;
  - most attended words by class;
  - two case studies: a stroke missed by Strokeformer but caught by the fusion model, and a false
    alarm suppressed. Each shows a heatmap of heads × most attended words.
  - The paper's Fig. 3 has one row per tabular feature, which its own equations cannot produce: the
    query is the single vector h_tab. In its place, each case shows how the attention changes when one
    feature is set to its training median.

## Outputs

- `results/predictions/<experiment>/fold<k>.pkl`: rows of val, test and eICU with y and probability;
  `fold<k>.json`: threshold, metrics, training history, hyperparameters.
- `results/checkpoints/<experiment>/fold<k>.(pt|pkl)`: weights.
- `results/tables/results.md`: Table 1, Table 3 with the encoder choice, the main-method selection,
  Table 2 with comparisons against the main method, key comparisons, all finished models;
  `summary.json`.
- `results/tables/{subgroups,shap,attention}.md`, `results/figures/*.png`.

## Running

```
cd src
python run.py encode --encoder bioclinicalmodernbert --variant both   # also: clinical, radiology; other encoders
python run.py stage --encoder bioclinicalmodernbert --variant both    # RAM copy before training; --drop after
python run.py train --group classic                                   # classic, tabular_dl, text, fusion, late, all
python run.py report
python run.py analyze --what subgroups,shap,attention
python -m pytest                                                   # unit and end-to-end tests
```
