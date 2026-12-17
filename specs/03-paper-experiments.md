# Experiments for our own paper

Phase 3. The reproduction (phases 1-2) is finished. From here on, the published paper is used only as
a list of tasks. Its numbers are not targets. We write our own paper, and our story follows our
own results. This file holds the design, the setup of each experiment, the order of work and the
rules that keep the results honest. Decided with the user on 2026-12-13.

Existing documents: `specs/01-data-build.md` (cohort, features, text), `specs/02-experiments.md`
(models, protocol, Table 2 run). Current results: `results/tables/results.md`.

## 1. Where we stand

Table 2 (MIMIC-IV, 65,391 ICU admissions, 8.4% stroke, 5-fold patient-grouped CV; one seed). Each
pooled test AUC has a 95% CI.

| Group | Model | Pooled test AUC |
|---|---|---|
| Tabular | best (LightGBM / CatBoost) | 0.834-0.837 |
| Tabular | official Strokeformer | 0.827 |
| Text only | BioClinical-ModernBERT, frozen | 0.937 |
| Late fusion | best | 0.937-0.938 |
| Joint fusion | cross-attention | 0.946 |
| Joint fusion | MM-Trans | 0.949 |

MM-Trans was chosen as the main method on validation AUC: a tie with cross-attention within 0.002,
broken by AUPRC.

Checks run on 2026-12-13 found four weaknesses that a reviewer would raise. The design below
answers them.

1. **No strong classical baseline.**
   - TF-IDF + logistic regression on the same text reaches a fold-mean AUC of 0.943.
   - Frozen BioClinical-ModernBERT text-only reaches 0.942.
2. **Shortcuts and timing.**
   - Shortcut by care process: the flag "has a neuro-imaging report" alone reaches AUC 0.809. Stroke: 83.7% have one; non-stroke: 22.0%.
   - Clinical text is written at discharge: it comes from the admission sections of the discharge summary.
   - Diagnosis words in the chief complaint: 22.5% of strokes against 2.7% of non-strokes.
   - Comorbidity flags use ICD codes of the current admission, which are assigned at discharge.
   - Radiology is clean: every report was stored before T0 + 24 h.
   - Removing diagnosis words from the text barely changes TF-IDF (0.942). The signal is spread through the text, so keyword masking cannot prove the absence of leakage.
3. **One seed.** The main-method choice was a tie (val AUC 0.9506 vs 0.9491). The test gap is 0.003.
4. **No multimodal external validation.**
   - eICU has no text.
   - A fusion model trained without modality dropout fell to AUC 0.69 when text was removed (archived run). That is below tabular-only.

## 2. Settings, tasks and naming

**Task name.** "Stroke identification in the first 24 h of an ICU admission". We do not call it
"prediction": the text can describe the diagnosis. The label is unchanged: an acute-stroke ICD code
(I60/I61/I63, ICD-9 430/431/433.x1/434.x1/436) in any position.

**Two information settings.** Both use the same rows and the same folds.

| Setting | Tabular | Comorbidities | Clinical text | Radiology text | Use in the paper |
|---|---|---|---|---|---|
| **R**: retrospective (current) | first 24 h | ICD codes of this and earlier admissions | admission sections of the discharge summary | neuro-imaging stored by T0 + 24 h | benchmark comparable with prior work |
| **S**: strict | first h hours | ICD codes of **earlier** admissions only | **none** (no timestamp) | neuro-imaging **stored** by T0 + h | what a deployed model could see |

- **Horizon h.** Setting S at h ∈ {6, 12, 24} h gives the horizon curve.
- **No row removal.** In S, rows without a neuro-imaging report have no text and get the placeholder. No row is dropped; the cohort and the folds stay fixed.
- **Run key.** Every run is keyed by (setting, horizon, experiment, seed). R is the default. Seeds are 0, 1 and 2; seed 0 is the existing run.

## 3. Rules that keep results honest

1. **Selection on validation only.**
   - All choices are made on validation and fixed before the test fold is read: hyperparameters, checkpoint epoch, late-fusion weights, recalibration, encoder and main method.
   - Rule for close calls: mean validation AUC over folds and seeds; a tie (within 0.002) goes to the higher validation AUPRC.
2. **Read the test fold once.** Re-running an experiment after seeing its test results requires a written reason in this file.
3. **Fixed protocol.**
   - Frozen public text encoders and the official Strokeformer with frozen blocks.
   - AdamW, lr 1e-4, batch 12, at most 10 epochs, patience 3, checkpoint chosen on validation AUC.
   - Weighted BCE. Threshold: F1-optimal on validation.
   - Natural class ratio. No change without an entry here.
4. **Statistics.**
   - Mean ± sd over folds (and seeds).
   - Pooled out-of-fold AUC with a 95% patient-cluster bootstrap CI.
   - DeLong test and paired bootstrap ΔAUC CIs against the reference model.
   - With several seeds, paired differences are computed per seed and the CI pools seeds and patients. Holm correction applies inside each table's family of comparisons.
5. **Story gate.** The narrative is chosen only after E1 and E2 (section 6), not before.

## 4. Experiments

Priority P0 decides the story and must finish before writing. P1 strengthens the paper. P2 holds the
explanation figures. The user dropped P3 (LoRA fine-tuning, LLM baselines) on 2026-12-13.

### P0

**E1. Strong classical baselines** (CPU). Setting R first, then S.

| Baseline | Inputs | Tuning on validation |
|---|---|---|
| TF-IDF + LR, text | model text (1-2 grams, min_df 5, sublinear tf) | C ∈ {0.25, 1, 4, 16} |
| TF-IDF + LR, text + tabular | the same, plus scaled numeric and one-hot categorical features | C, and the weight of the tabular block |
| CatBoost, tabular + text | tabular + 256-dim truncated SVD of the TF-IDF (SVD fit on the training fold) | same grid as the CatBoost baseline |
| CatBoost, tabular + availability flags | tabular + `has_radiology`, `has_clinical` | same grid |
| Availability flag alone | `has_radiology` | none |

- **Question answered:** does deep fusion beat a strong classical model?
- **The "availability flag" rows** measure the care-process shortcut.
- **Placement:** all rows enter Table 2; the TF-IDF text row also enters Table 3.
- **Implementation** (`src/stroke_exp/textbase.py`, experiments `tfidf_lr`, `tfidf_tab_lr`, `catboost_tfidf`,
  `catboost_flags`, `flag_radiology`):
  - the text is the same model string the encoders read, so the baselines see exactly the same information;
  - the vectoriser (at most 200,000 terms) and the SVD are fitted on the fold's training rows only;
  - the tabular block of `tfidf_tab_lr` is the design matrix of the linear baselines (z-scored numerics,
    one-hot categoricals); its weight is chosen from {0.1, 0.3, 1};
  - logistic regressions use balanced class weights, like every other model;
  - these models are deterministic given the data, so they run with seed 0 only (family `classic_text`/`rule`).
- **Result, setting R** (2026-12-13; pooled test AUC; the deep models still have seed 0 only):
  - TF-IDF + LR 0.9407 beats the frozen BioClinical-ModernBERT text-only model 0.9370 (Δ −0.0037,
    CI −0.0068 to −0.0009, p = 0.014);
  - TF-IDF + tabular LR 0.9453 and CatBoost + TF-IDF SVD 0.9466 against MM-Trans 0.9489: Δ +0.0036
    (+0.0008 to +0.0064, p = 0.013) and +0.0023 (−0.0003 to +0.0051, p = 0.077). The deep models lead more
    clearly on AUPRC (0.836 against 0.817 and 0.803) and F1 (0.80 against 0.76 and 0.75);
  - the availability flag alone gives AUC 0.809; adding the two flags to CatBoost moves it from 0.834 to 0.889.

**E2. Strict setting and horizon curve.**

- **Data build:**
  - comorbidities from earlier admissions only (`src_time < admittime`);
  - radiology text rebuilt from the cached per-report rows (`mimic_radiology` cache), keeping reports with `storetime ≤ T0 + h`;
  - tabular windows `[T0, T0 + h]`, with labs from `pre_icu_start`;
  - same `hadm_id` set and folds; written as feature/text "views" next to the existing cohort.
- **Models:**
  - for S24: CatBoost, LightGBM, Strokeformer, text-only (radiology), late fusion, cross-attention, MM-Trans, TF-IDF + tabular;
  - for S6 and S12: CatBoost, text-only, the main method and TF-IDF + tabular.
- **Output:** Table "strict setting" and the horizon figure (AUC and AUPRC against h, one line per model, R24 as a reference marker).
- **Implementation** (`data-builder/stroke_data/views.py`, `python data-builder/build.py views`; 2026-12-14):
  - each view is a cohort of its own, `data/processed/mimic_strict<h>`, with the rows, row order, labels and
    `splits.json` of `mimic_stroke`, so every model, store and report runs on it unchanged;
  - comorbidities: only admissions discharged by this admission's start count. This is stricter than
    `src_time < admittime`, because ICD codes are assigned at discharge, so an overlapping earlier admission
    is not known yet;
  - chart rows are cut at T0 + h; labs and reports must be performed by T0 + h **and** stored (resulted) by
    T0 + h, so the labs are extracted again with their `storetime` (`mimic_labs_timed` cache);
  - the clinical stream is empty in every view: the model text is "clinical: no clinical history [SEP]
    radiology: <reports by T0 + h>", the same template as the R "radiology" variant;
  - the rows are still the ones of the cohort, which was selected with the discharge note (has clinical
    note or neuro-imaging report). The views change what is known about a row, not who is in the study; the
    paper states this as a limitation;
  - checks written to `data/processed/strict_views_report.md`: same rows and labels, no clinical text,
    strict flags never above the cohort's, no report stored after T0 + h, report counts growing with h,
    and S24 reproducing the cohort's tabular features and radiology text (same window). The last check
    also proves that the new extraction matches the cohort build.
- **Built** (2026-12-14), every check passed:

  | | R | S6 | S12 | S24 |
  |---|---|---|---|---|
  | Neuro-imaging report among strokes / non-strokes, % | 83.7 / 22.0 | 67.7 / 18.4 | 74.5 / 20.2 | 83.7 / 22.0 |
  | Clinical text, % | 98.9 | 0 | 0 | 0 |
  | Hypertension / AF / diabetes flag, % | 68.7 / 29.9 / 32.2 | 35.5 / 12.9 / 18.2 | same | same |
  | INR missing, % | 7.9 | 16.4 | 11.3 | 7.9 |

  About half of every comorbidity flag in R comes from the codes of the admission itself. The S24 store
  has the same 17,775 distinct sequences and 7,798,633 tokens as the R "radiology" store, as expected.
  BioClinical-ModernBERT stores: R "clinical" and "radiology" (E5), S6, S12 and S24 "both".
- **Runs** (`src/run.py train --setting S24`; config `SETTING_COHORTS`):
  - a setting is a cohort plus its own results folder, `results/settings/<setting>/` (R keeps `results/`);
    models, folds, seeds, grids and selection rules are those of R, so a difference between settings is
    the information only;
  - every neural model of the list above gets 3 seeds, the same as in R (E3); classical models have one;
  - the reference model of a strict setting is the main method chosen in R (MM-Trans), not a new choice:
    the method is fixed before the strict runs. The report still shows which fusion candidate wins
    validation in S24, as a check;
  - `run.py report --setting <S>` writes the setting's tables; `run.py evaluate --setting S24` its
    calibration and subgroups; `run.py horizons` writes `results/tables/horizons.md` and
    `results/figures/horizon.png` (pooled AUC with 95% CI and AUPRC against h, R as a marker).
- **Results** (2026-12-15; 3 seeds for neural models; pooled AUC, recalibrated, 95% CI; full table in
  `results/tables/horizons.md`):

  | Model | R | S24 | S12 | S6 |
  |---|---|---|---|---|
  | CatBoost | 0.834 | 0.837 | 0.826 | 0.818 |
  | Text only (BCMB) | 0.941 | 0.891 | 0.843 | 0.809 |
  | TF-IDF + tabular LR | 0.948 | 0.920 | 0.894 | 0.874 |
  | CatBoost + TF-IDF SVD | 0.946 | 0.923 | 0.898 | 0.885 |
  | Late fusion CatBoost + text | 0.942 | 0.922 | 0.898 | 0.881 |
  | Cross-attention | 0.949 | 0.926 | - | - |
  | MM-Trans | 0.949 | 0.924 | 0.902 | 0.885 |
  | MM-Trans AUPRC | 0.836 | 0.797 | 0.735 | 0.697 |
  | CatBoost + TF-IDF SVD AUPRC | 0.803 | 0.760 | 0.689 | 0.655 |

  - The retrospective information is worth 0.025 AUC to MM-Trans and 0.050 to text only (R vs S24, same
    rows and reports). Tabular models do not lose anything: the comorbidity codes of the admission itself
    do not help them.
  - The tabular stream matters more as information gets scarce: MM-Trans over text only gains +0.008 in
    R, +0.033 in S24, +0.059 in S12 and +0.076 in S6 (all p < 0.001), and late fusion gains almost as
    much.
  - The best classical text + tabular model (CatBoost + TF-IDF SVD, chosen on validation in every strict
    setting) matches MM-Trans at every horizon: ΔAUC (MM-Trans − classical) +0.0015 in S24 (CI −0.0012
    to +0.0039, p = 0.44), +0.0031 in S12 (CI +0.0003 to +0.0059, p = 0.13), −0.0001 in S6 (CI −0.0029
    to +0.0027, p = 0.95). TF-IDF + tabular LR is weaker at early horizons (−0.008 in S12, −0.011 in S6,
    p < 0.001), so the CatBoost variant is the classical reference.
  - MM-Trans over late fusion: +0.003 to +0.004 in S24, S12 and S6 (CI above 0, DeLong p ≥ 0.11).
  - AUPRC tells another story than AUC. Pooled AUPRC (recalibrated, seed mean) with the paired bootstrap
    95% CI of the difference (same resamples as the AUC; `report.compare`, added 2026-12-15):

    | MM-Trans − | R | S24 | S12 | S6 |
    |---|---|---|---|---|
    | CatBoost + TF-IDF SVD | +0.026 (+0.020 to +0.032) | +0.032 (+0.026 to +0.038) | +0.038 (+0.031 to +0.045) | +0.039 (+0.032 to +0.046) |
    | TF-IDF + tabular LR | +0.011 (+0.006 to +0.016) | +0.016 (+0.011 to +0.021) | - | - |
    | Late fusion CatBoost + text | +0.008 (+0.004 to +0.011) | +0.014 (+0.010 to +0.019) | +0.021 (+0.016 to +0.026) | +0.029 (+0.024 to +0.035) |
    | Cross-attention | −0.001 (−0.004 to +0.002) | −0.002 (−0.005 to +0.001) | - | - |

    Joint fusion ranks the highest-risk admissions better than the classical models and late fusion, at
    equal AUC, and the gap grows as information gets scarce. The two joint-fusion architectures are
    equal on AUPRC too. These are bootstrap CIs without a correction for the number of comparisons; the
    paper reports them as secondary.
  - In S24, cross-attention and MM-Trans tie on validation (0.9257 both); on test cross-attention is
    0.0016 higher (CI −0.0029 to −0.0004 for MM-Trans − cross-attention, DeLong p = 0.87). The two
    architectures are interchangeable here too.
  - In S24, the deep text encoder no longer beats TF-IDF (+0.0004, p = 0.56); the radiology report alone is
    short and templated.
  - S24, at 90% sensitivity: MM-Trans specificity 0.741 and 31 alerts per 100 admissions (R: 0.855 and 21).
    Without a report by T0 + 24 h, the AUC is 0.69 (n = 47,616, 1.9% strokes) and the sensitivity at the
    F1 threshold is 0.01: the model finds almost only strokes that already have a neuro-imaging report.

**E3. Seeds.**

- **Runs:** seeds 1 and 2 for every neural model of Table 2 in setting R:
  - Strokeformer, FT-Transformer, TabTransformer, TabNet;
  - text-only BioClinical-ModernBERT;
  - concatenation, cross-attention, MedFuse, MM-Trans.
- **Selection redone:** the encoder and main-method selection are redone on the seed mean. MM-Trans stays the main method only if the rule picks it again.
- **Placement:** Table 2 then shows mean ± sd over 3 seeds × 5 folds.
- **Strict setting:** the same applies to the main models of E2.
- **Encoders:** text-only ClinicalBERT, Clinical-Longformer and Clinical-ModernBERT also get seeds 1 and 2,
  because the encoder choice is redone on the seed mean.
- **Implementation:**
  - seed s > 0 uses random seed `SEED + k + 1000 s` and writes to `predictions/<exp>/seed<s>/` and
    `checkpoints/<exp>/seed<s>/`; seed 0 is the original run, unchanged;
  - classical models are deterministic and keep one run; a late fusion of seed s combines the members' seed s
    (seed 0 for a classical member);
  - the GPU runs go through a file queue (`src/jobqueue.py`), one (experiment, seed, fold) per job, so free GPU
    memory is used as it appears and no fold runs twice.
- **Statistics over seeds** (`report.py`):
  - fold-level tables use one row per run (seed, fold);
  - the pooled AUC is the mean over seeds of each seed's pooled out-of-fold AUC; its CI comes from the
    patient-level bootstrap of that seed mean;
  - a comparison reports the difference of seed means with its bootstrap CI, and the largest DeLong p over
    the seed pairs (same seed for two multi-seed models; a single-seed model is paired with every seed).
    The largest p is conservative: a difference counts only if it holds for every seed.
  - pooled predictions are recalibrated first (2026-12-14): each run's test scores go through a Platt map fitted
    on that run's validation rows, then the folds are pooled. Reason: each fold's model has its own score scale,
    and pooling raw scores mixes the scales, which lowers the pooled AUC without any fold ranking worse. The map
    is increasing and uses validation rows only, so no fold's AUC changes and no test row is used. Evidence:
    MM-Trans seed 1 had fold AUCs 0.947-0.951 but a raw pooled AUC of 0.9427; the median probability of its
    fold 4 was 0.022 against 0.005-0.009 for the other folds. After recalibration the pooled AUC is 0.9479,
    next to its fold mean 0.9496. The raw pooled AUC stays in `summary.json` (`pooled_auc_raw`).
- **Result** (2026-12-14, 3 seeds, recalibrated pooled test AUC):
  - the validation selection is unchanged: BioClinical-ModernBERT (tied with Longformer, wins on AUPRC) and
    MM-Trans (tied with cross-attention, wins on AUPRC);
  - MM-Trans 0.9491 vs cross-attention 0.9491 (Δ 0.0000, p = 0.75); vs text only 0.9408 (+0.0083, p < 0.001);
    vs best late fusion 0.9419 (+0.0072, p = 0.001); vs TF-IDF + tabular LR 0.9480 (+0.0012, CI −0.0008 to
    +0.0033, p = 0.98); vs CatBoost + TF-IDF 0.9463 (+0.0028, CI +0.0006 to +0.0050, largest p 0.21);
  - TF-IDF + LR 0.9435 vs BioClinical-ModernBERT text only 0.9408 (Δ −0.0027, CI −0.0051 to −0.0003, largest
    p 0.35);
  - the seed sd of fold-mean test AUC is small for the fusion models (MM-Trans 0.9505 ± 0.0015 over 15 runs).

**E4. Calibration and clinical utility** (CPU, from the saved predictions).

- **Recalibration:** Platt scaling fitted on each validation fold, applied to its test fold. Weighted BCE moves the probabilities, so recalibration is part of the protocol.
- **Calibration measures,** before and after recalibration: Brier score, calibration intercept and slope, ECE (10 bins), reliability diagrams.
- **Operating points:**
  - sensitivity at 90% and 95% specificity;
  - specificity and PPV at 90% sensitivity;
  - alerts per 100 admissions.
- **Decision curve analysis:** net benefit for thresholds 1-50% against "treat all" and "treat none".
- **Implementation** (`src/stroke_exp/evaluation.py`, `python src/run.py evaluate`):
  - Platt: logistic regression of the validation labels on the logit of the validation probabilities, per run;
  - calibration and decision curves use the pooled out-of-fold test predictions of each seed, then average over
    seeds; the calibration intercept is calibration-in-the-large (slope fixed at 1);
  - operating points: the threshold reaching the target on the run's validation rows is applied to its test rows;
    the table gives mean ± sd over runs;
  - outputs: `results/tables/calibration.md`, `results/figures/calibration.png` and `decision_curve.png`.

**E5. Text streams** (Table 5).

- **New stores:** BioClinical-ModernBERT for two variants (same template as the "both" variant):
  - "clinical only": radiology stream set to its placeholder;
  - "radiology only": clinical stream set to its placeholder.
- **Storage:** each variant is encoded as a full store (the encoder already stores each distinct sequence once, so the radiology-only store is small: about 18k distinct sequences). Disk has room, and a full store needs no new loader.
- **Models:** text-only, cross-attention and the main method, on clinical-only, radiology-only and both. Both is already run.
- **Implementation** (2026-12-15):
  - experiments `<model>_clinical` and `<model>_radiology` (runner group `streams`, `Exp.variant`) read the
    stores of the same name; everything else is the model with both streams;
  - 3 seeds x 5 folds, the same as the models with both streams (90 GPU jobs, queue `data/logs/e5.queue`);
  - Table 5 of the setting-R report, with each single-stream model against the same model with both
    streams (ΔAUC with DeLong p, ΔAUPRC).
- **Results** (2026-12-16, all 90 runs, 3 seeds; pooled AUC / AUPRC as the mean over runs; CIs in `results/tables/results.md`):

  | Model | Both streams | Clinical only | Radiology only |
  |---|---|---|---|
  | Text only | 0.941 / 0.828 | 0.920 / 0.760 | 0.891 / 0.768 |
  | Cross-attention | 0.949 / 0.832 | 0.932 / 0.775 | 0.925 / 0.796 |
  | MM-Trans | 0.949 / 0.836 | 0.931 / 0.777 | 0.925 / 0.798 |

  - Both streams beat either stream alone for every model. All DeLong p < 0.001, and every ΔAUC and ΔAUPRC CI is above 0:
    - ΔAUC is +0.017 to +0.021 against clinical only, and +0.024 to +0.050 against radiology only;
    - ΔAUPRC is +0.058 to +0.067 against clinical only, and +0.036 to +0.053 against radiology only.
  - The two streams carry different information:
    - clinical text gives the higher AUC (it covers more admissions);
    - radiology text gives the higher AUPRC (it is the sharper signal for the top-ranked admissions).
  - Fusion with the tabular features recovers most of what one stream misses. With radiology only, the text-only model reaches 0.891 and fusion reaches 0.925.
  - MM-Trans and cross-attention stay tied with one stream, as they are with both.

### P1

**E6. Robustness to missing modalities and external validation** (Table 6).

- **Training:** the main method and cross-attention with modality dropout. For each training row and epoch the text input is drawn from:
  - full, with p = 0.55;
  - clinical removed, 0.15;
  - radiology removed, 0.15;
  - both removed, 0.15.

  Only streams that exist are removed. The states come from the E5 stores; "both removed" is one constant placeholder encoding.
- **Evaluation on MIMIC test folds:** full text, radiology removed, clinical removed and no text, each with and without dropout training.
- **Evaluation on eICU** (155,986 admissions, no text, so every row is "no text"): CatBoost, LightGBM, Strokeformer, and the main method and cross-attention with and without dropout.
- **Targets:**
  - with dropout, the no-text AUC reaches the level of tabular-only models;
  - the full-text AUC stays within the seed variability of the model trained without dropout.
- **Decision:** if dropout costs full-text AUC on validation, the paper reports both models and does not hide the trade-off.
- **Implementation** (2026-12-16; the user opened eICU on that day, `PREDICT_EICU = True`):
  - **eICU predictions.** Every model trained in setting R with cross-validation predicts the eICU cohort.
    - Models trained before that day get their eICU predictions from their saved checkpoints (`run.py eicu`). This needs no retraining.
    - The fold's preprocessing is refitted on the same training rows, which is deterministic. Before the eICU rows are added, the reloaded model must reproduce its saved predictions on 256 test rows (maximum gap at most 1e-4).
    - Strict settings and the temporal split do not predict eICU: eICU has no counterpart of the strict features or of the anchor-year split.
  - **Dropout models** `crossattn_mdrop` and `mmtrans_mdrop`. Each row's condition is drawn anew for each epoch, from (seed, epoch) only, so a run can be reproduced. The input sources are:
    - full: the "both" store;
    - clinical removed: the "radiology" store;
    - radiology removed: the "clinical" store;
    - both removed: the single sequence of the eICU store.

    A test checks that this sequence equals the both-placeholder sequence of the MIMIC stores. For a row without a stream, a draw that removes that stream leaves the input unchanged.
  - **Checkpoint and threshold of the dropout models:** chosen on full-text validation rows, the same rule as for every other model. The decision above compares full-text AUC, and one rule keeps the comparison fair.
  - **Removal experiments** `<model>__<condition>`, for 4 trained models (cross-attention and MM-Trans, with and without dropout) and 3 conditions (radiology removed, clinical removed, both removed):
    - the trained run's checkpoint predicts the same validation and test rows with the text removed;
    - nothing is trained;
    - the threshold stays the trained run's own. A deployed model has one threshold, and choosing it per condition would use knowledge of which text is missing.
  - **Report**:
    - **Table 5b:** pooled AUC / AUPRC by condition, and dropout against standard training under each condition. The dropout model with no text is compared with CatBoost and the Strokeformer, the test of the first target.
    - **Table 6:** each model's mean over runs, and the AUC and AUPRC of its averaged probability, with patient-bootstrap CIs and the paired ΔAUC against the main method.
    - Table 6 leaves out the text-only and late-fusion models: on eICU every row has the same text, so a text model gives every row one score.
- **Results** (2026-12-17; 3 seeds × 5 folds; `results/tables/results.md`, Tables 5b and 6):

  | Model (training) | Full text | Radiology removed | Clinical removed | Both removed | eICU, averaged probability |
  |---|---|---|---|---|---|
  | Cross-attention (standard) | 0.949 / 0.829 | 0.917 / 0.728 | 0.911 / 0.767 | 0.668 / 0.201 | 0.684 / 0.146 |
  | Cross-attention (dropout) | 0.950 / 0.833 | 0.928 / 0.762 | 0.921 / 0.779 | 0.814 / 0.362 | 0.786 / 0.249 |
  | MM-Trans (standard) | 0.949 / 0.827 | 0.917 / 0.729 | 0.913 / 0.769 | 0.637 / 0.168 | 0.646 / 0.121 |
  | MM-Trans (dropout) | 0.951 / 0.837 | 0.929 / 0.763 | 0.915 / 0.777 | 0.814 / 0.364 | 0.790 / 0.253 |
  | CatBoost (tabular only) | 0.834 / 0.399 | | | | 0.805 / 0.281 |
  | Strokeformer (tabular only) | 0.829 / 0.387 | | | | 0.797 / 0.271 |

  Cells are pooled AUC / AUPRC on the MIMIC-IV test folds; the last column is eICU AUC / AUPRC of the probability averaged over runs.
  - **Second target met:** dropout costs no full-text accuracy.
    - Validation AUC is 0.9513 with dropout against 0.9502 without for MM-Trans, and 0.9502 against 0.9494 for cross-attention.
    - On test, ΔAUC is +0.0017 (DeLong p = 0.112) for MM-Trans and +0.0004 (p = 0.970) for cross-attention.
    - ΔAUPRC is positive for both: +0.0096 (95% CI +0.0067 to +0.0127) and +0.0045 (+0.0016 to +0.0074).
    - Because there is no trade-off, the Decision rule above does not apply.
  - **Dropout fixes missing text.** With both streams removed, AUC rises by +0.146 (cross-attention) and +0.176 (MM-Trans).
    - With one stream removed, it rises by +0.010 to +0.012.
    - The one exception is MM-Trans with clinical text removed: +0.0017 (p = 0.650).
  - **First target narrowly missed:**
    - With no text, the dropout models reach 0.814. That is 0.020 below CatBoost (CI -0.023 to -0.017) and 0.014 below the Strokeformer (CI -0.016 to -0.012).
    - On eICU the gap is 0.007 to 0.019 AUC (0.786-0.790 against 0.797-0.805).
    - The paper must say this: without text, a dedicated tabular model is still slightly better.
  - **eICU threshold does not transfer.** At their full-text MIMIC thresholds the dropout models have F1 0.14-0.15 and recall about 0.11 on eICU, against F1 0.32 and recall 0.34 for CatBoost.
    - The cause: the threshold is chosen on full-text validation rows, and no-text probabilities sit lower.
    - Their AUC is close to the tabular models', so the problem is the operating point, not the ranking.
  - **Main method unchanged:** Table 6's reference is still MM-Trans with standard training, which scores 0.646 on eICU. Whether the dropout model should replace it as the main method is open; the user decides.
  - **Main method kept (user, 2026-12-17).** MM-Trans with standard training stays the main method, as chosen on validation on 2026-12-15, before E6.
    - Switching after reading the E6 test results would be a post-hoc choice.
    - Dropout does not change full-text discrimination, so the full-text tables represent both versions.
    - The paper reports the dropout version wherever text is missing (Tables 5b and 6, E10).
- **Step 5b additions** (2026-12-17). These were decided after reading the E6 results, the user approved them, and the paper says so.
  1. **The classical reference with text removed.**
     - Models: `tfidf_tab_lr__<condition>` and `catboost_tfidf__<condition>`, under the same three conditions as the fusion models.
     - Reason: story B keeps deep fusion for its robustness to missing text, and that claim needs the classical text + tabular models tested under the same conditions.
     - The text of a removed stream becomes its placeholder, in the format of the cohort's `text` column. Rebuilding that column from the two streams reproduces all 65,391 MIMIC rows and all 155,986 eICU rows exactly. With both streams removed, the text equals that of every eICU row.
     - These models save no fitted model, so the removal run refits it: the same training rows, seed and selected hyperparameters (from the fold's summary). Each grid point is fitted independently, so this gives the same model.
     - The refit must reproduce the saved validation and test predictions (maximum gap 1e-4), or the run stops. The refit is saved as a checkpoint and reused.
     - Nothing else changes from the fusion removal experiments: one seed (these models are deterministic), and the threshold stays the run's own.
  2. **eICU for the same two models.** `run.py eicu` uses the same refit.
     - Every eICU row has the both-removed text, so these are no-text predictions, as for the fusion models. Table 6 adds them.
     - Text-only models stay out: they give every eICU row one score.
  3. **A second threshold, for rows without text.** Table 6 adds the eICU operating point at a threshold chosen F1-optimal on each run's MIMIC validation rows with both streams removed (from `<model>__no_text`).
     - Whether a row has any text is known when the model predicts, so a deployed model can carry a second threshold for those rows.
     - No eICU label is used.
     - Tabular-only models keep their one threshold.
     - The full-text threshold results stay in the table.
  4. **Table 6 comparisons.** On the averaged eICU probability (ΔAUC with bootstrap CI, DeLong p, ΔAUPRC with CI), each dropout model is compared with:
     - its standard-trained version;
     - CatBoost and the Strokeformer;
     - CatBoost + TF-IDF SVD.

     Table 5b adds the same comparison with CatBoost + TF-IDF SVD under each test-time condition.
- **Step 5b results** (2026-12-17; `data/logs/phase_5b.sh`, CPU, 14:51-15:45).
  - **The refits are exact.** All 10 refits (2 models × 5 folds) reproduce their saved validation and test predictions with a maximum gap of 0.
  - **The classical references collapse without text, like standard-trained fusion.** Pooled AUC on MIMIC test with both streams removed:

    | Model | AUC with both streams removed |
    |---|---|
    | TF-IDF + tabular LR | 0.667 |
    | CatBoost + TF-IDF SVD | 0.675 |
    | Cross-attention, standard training | 0.668 |
    | MM-Trans, standard training | 0.637 |
    | CatBoost, tabular only | 0.834 |

    On eICU, the averaged-probability AUC is 0.673 for TF-IDF + tabular LR and 0.695 for CatBoost + TF-IDF SVD.
  - **Dropout fusion against CatBoost + TF-IDF SVD** (MM-Trans; cross-attention is similar):

    | Test-time text | ΔAUC (95% CI) | DeLong p | ΔAUPRC |
    |---|---|---|---|
    | Full text | +0.0045 (+0.0025 to +0.0067) | 0.002 | +0.036 |
    | Radiology removed | +0.024 | <0.001 | +0.080 |
    | Clinical removed | +0.005 | 0.236 | +0.033 |
    | Both removed | +0.139 | <0.001 | +0.198 |
    | eICU | +0.095 (+0.090 to +0.099) | <0.001 | +0.119 |

  - **The no-text threshold fixes the eICU operating point.**

    | Model | eICU F1 at full-text threshold | eICU F1 at no-text threshold | Recall at no-text threshold |
    |---|---|---|---|
    | MM-Trans, dropout | 0.14 | 0.31 | 0.40 |
    | Cross-attention, dropout | 0.15 | 0.30 | 0.41 |
    | CatBoost, tabular only | 0.32 (own) | | |
    | Strokeformer, tabular only | 0.33 (own) | | |
    | Standard fusion models | | 0.17-0.19 | |
    | Classical references | | 0.17-0.19 | |

    At their full-text thresholds the classical references flag no eICU row (F1 0).
  - **Reading at step 5b:** robustness to missing text comes from training with missing text. At that point only the dropout-trained fusion models had been trained that way.
  - **Superseded:** the classical model trained with the same dropout (next entry, results below) is as robust. So the comparison above sets dropout fusion against a model that never saw missing text. The paper compares like with like: dropout against dropout.
- **Classical text dropout** (2026-12-17, approved by the user after the step 5b results). Experiment `catboost_tfidf_mdrop`: CatBoost + TF-IDF SVD trained with the same modality dropout as the fusion models.
  - **Training rows:** each training row appears once per condition of `MODALITY_DROPOUT` (full, clinical removed, radiology removed, both removed), with that condition's text. Its sample weight is the condition's probability (0.55 / 0.15 / 0.15 / 0.15), multiplied by CatBoost's balanced class weight.
    - The neural models draw the condition anew each epoch; a tree model sees its data once. So this is the weighted, deterministic form of the same training distribution.
  - **Kept as in the standard model:**
    - The vectoriser and the SVD are fitted on the full-text training rows. They are the model's text representation, as the frozen encoder is for the fusion models.
    - The grid, early stopping and the threshold use the full-text validation rows. This is the rule of the fusion dropout models.
    - One seed, because the model is deterministic.
  - **Saved model:** the fitted pipeline is saved at training. A dropout model cannot be refitted from the standard recipe, so its removal runs need that checkpoint.
  - **Evaluation:** the same as for the other models:
    - `catboost_tfidf_mdrop__<condition>` with the three conditions;
    - eICU;
    - Table 5b compares it with its standard version, and each fusion dropout model with it, under each condition;
    - Table 6 adds it to the eICU table and to the comparisons.
  - Only CatBoost + TF-IDF SVD is run: it is the classical reference of story B. TF-IDF + tabular LR on four times the rows would take several CPU hours for no new question.
  - **Results** (2026-12-17; `data/logs/phase_cdrop.sh`, CPU, 15:56-17:36).
    - **Dropout makes the classical model robust too.** Pooled AUC on MIMIC test:

      | Test-time text | Standard | Dropout | Δ (dropout − standard), DeLong p |
      |---|---|---|---|
      | Full text | 0.9463 | 0.9456 | −0.0008, 0.254 |
      | Radiology removed | 0.9045 | 0.9238 | +0.019, <0.001 |
      | Clinical removed | 0.9099 | 0.9149 | +0.005, 0.013 |
      | Both removed | 0.6746 | 0.8220 | +0.147, <0.001 |

      eICU: averaged-probability AUC 0.792 (standard 0.695). At the no-text threshold, eICU F1 is 0.315, with recall 0.38.
    - **Dropout MM-Trans against dropout CatBoost + TF-IDF SVD** (cross-attention is similar):

      | Test-time text | ΔAUC (95% CI) | DeLong p | ΔAUPRC (95% CI) |
      |---|---|---|---|
      | Full text | +0.0052 (+0.0032 to +0.0074) | <0.001 | +0.038 (+0.032 to +0.044) |
      | Radiology removed | +0.0052 (+0.0025 to +0.0080) | 0.006 | +0.054 (+0.046 to +0.062) |
      | Clinical removed | +0.0002 (−0.0025 to +0.0028) | 0.727 | +0.028 (+0.021 to +0.034) |
      | Both removed | −0.0083 (−0.0108 to −0.0057) | <0.001 | −0.004 (−0.009 to +0.002) |
      | eICU | −0.0026 (−0.0042 to −0.0010) | 0.001 | +0.006 (+0.003 to +0.009) |

    - **Reading:**
      - Robustness to missing text is a property of the training, not of the architecture. With the same dropout, CatBoost + TF-IDF SVD is as robust as deep fusion, and slightly better on AUC when no text is present.
      - What deep fusion keeps over the classical reference is AUPRC: +0.03 to +0.05 whenever any text is present, with CIs above 0, and +0.006 on eICU.
      - This fits story B. The claim "deep fusion is robust to missing text" is dropped; the robustness result becomes "dropout training, for any model".

**E7. Temporal validation.**

- **Split:** train and validation on anchor year groups 2008-2016 (53,657 admissions); test on 2017-2019 (11,734 admissions, 12.5% stroke). Validation is a patient-grouped, stratified 12.5% of the earlier rows, the same fraction and method as the CV folds. MIMIC's anchor-year group is per patient, so no patient is on both sides; the builder checks it. File: `splits_temporal.json` in `mimic_stroke` and in every view; loader `data.load_temporal_split`.
- **Models:** CatBoost, Strokeformer, text-only, late fusion, cross-attention, the main method and TF-IDF + tabular; 3 seeds for neural models; settings R and S24.
- **Placement:** this is the external check for the multimodal models, because eICU has no text.
- **Implementation** (2026-12-16):
  - **Running:** `--split temporal` runs the usual runner on the one split as fold 0. Results go to `results/temporal/<setting>/`, and the seeds work as in cross-validation.
  - **Models added to the list above:**
    - CatBoost + TF-IDF SVD, the classical reference of story B (decided 2026-12-15);
    - both late fusions, which cost no training.
  - **Reports:**
    - `report --split temporal --setting R|S24`: the reference is the main method of R;
    - `temporal`: writes `results/tables/temporal.md` with cross-validation and the temporal split side by side.
- **Results** (2026-12-17; `results/tables/temporal.md`). Neural models use 3 seeds; CatBoost, TF-IDF + tabular and CatBoost + TF-IDF use 1.

  | Model | R: CV | R: temporal (95% CI) / AUPRC | S24: CV | S24: temporal (95% CI) / AUPRC |
  |---|---|---|---|---|
  | CatBoost | 0.834 | 0.834 (0.822-0.846) / 0.477 | 0.837 | 0.830 (0.819-0.842) / 0.470 |
  | Strokeformer | 0.829 | 0.822 (0.810-0.835) / 0.470 | 0.828 | 0.822 (0.810-0.833) / 0.461 |
  | BioClinicalModernBERT | 0.941 | 0.941 (0.932-0.949) / 0.855 | 0.891 | 0.883 (0.871-0.895) / 0.783 |
  | TF-IDF + tabular LR | 0.948 | 0.944 (0.937-0.952) / 0.837 | 0.920 | 0.911 (0.901-0.921) / 0.793 |
  | CatBoost + TF-IDF SVD | 0.946 | 0.941 (0.934-0.949) / 0.828 | 0.923 | 0.913 (0.903-0.923) / 0.779 |
  | Late fusion (Strokeformer) | 0.942 | 0.942 (0.934-0.950) / 0.845 | 0.921 | 0.917 (0.908-0.927) / 0.798 |
  | Late fusion (CatBoost) | 0.942 | 0.942 (0.934-0.950) / 0.849 | 0.922 | 0.921 (0.911-0.930) / 0.797 |
  | Cross-attention | 0.949 | 0.951 (0.943-0.958) / 0.862 | 0.926 | 0.916 (0.906-0.926) / 0.805 |
  | MM-Trans | 0.949 | 0.949 (0.941-0.956) / 0.856 | 0.924 | 0.917 (0.907-0.927) / 0.809 |

  - **No drift in R.** Every model's temporal AUC is within 0.007 of its CV AUC. AUPRC is higher than in CV because the 2017-2019 test rows have 12.5% stroke, against 8.4% overall.
  - **S24 loses a little more:** 0.001-0.010 AUC (MM-Trans 0.924 to 0.917, text-only 0.891 to 0.883, both late fusions the least).
  - **MM-Trans against the classical references** (ΔAUC with bootstrap CI and DeLong p, ΔAUPRC):

    | Comparison | ΔAUC (95% CI) | DeLong p | ΔAUPRC |
    |---|---|---|---|
    | R, vs TF-IDF + tabular LR | +0.0045 (+0.0009 to +0.0077) | 0.318 | +0.020 |
    | R, vs CatBoost + TF-IDF | +0.0075 (+0.0033 to +0.0116) | 0.037 | +0.029 |
    | S24, vs TF-IDF + tabular LR | +0.0062 (+0.0020 to +0.0103) | 0.729 | +0.016 |
    | S24, vs CatBoost + TF-IDF | +0.0036 (-0.0015 to +0.0089) | 0.256 | +0.030 |

    - The bootstrap CI and DeLong disagree, because DeLong reports the maximum p over seed pairs and is the more conservative of the two.
    - The AUPRC gain is consistent: +0.016 to +0.030.
  - **Joint fusion against late fusion in S24:** they tie on AUC, ΔAUC -0.0008 (p = 0.976) and -0.0039 (p = 0.441). MM-Trans keeps an AUPRC lead of +0.011 to +0.012.
    - In R, MM-Trans leads late fusion by +0.0068 AUC (p = 0.006 and 0.046).
  - **Cross-attention ties MM-Trans** in both settings (p = 0.539 and 0.825), as in CV.

**E8. Subgroups and fairness** (CPU, from pooled predictions; R and S24).

- **Subgroups:**
  - age < 65, 65-79 and ≥ 80;
  - sex; race (five groups);
  - neuro ICU vs other ICU;
  - text availability;
  - stroke subtype (ischemic, ICH, SAH), recall only;
  - stroke code primary vs secondary.
- **Metrics:** AUC with CI, sensitivity and PPV at the validation threshold, calibration-in-the-large.
- **Output:** a forest plot.
- **Implementation** (`evaluation.py`, same command as E4):
  - neuro ICU = `first_careunit` containing "Neuro" (Neuro SICU, Neuro Intermediate, Neuro Stepdown);
  - race groups: WHITE, BLACK, HISPANIC, ASIAN, OTHER + UNKNOWN; year groups are added as a drift check;
  - models: the best tabular, text-only, best classical multimodal, best late fusion, cross-attention and the
    main method;
  - subgroup AUC uses the recalibrated pooled predictions, for the same reason as the pooled AUC (E3);
  - the threshold is each run's validation F1 threshold; CITL is the mean recalibrated probability minus the
    observed rate;
  - outputs: `results/tables/fairness.md`, `results/figures/forest_auc.png`.
- **Expected weakness:** secondary-code strokes, mostly in-hospital strokes, had recall around 0.27 in the archived run. They will be reported as a limitation with an error analysis (E13).

**E9. Ablations of the main method** (setting R, 3 seeds for the main method, 1 seed for the rest).

| Ablation | Variants |
|---|---|
| Tabular encoder inside fusion | official Strokeformer (pretrained blocks, frozen; default), same with random-init frozen blocks, Strokeformer fully trainable, FT-Transformer encoder, MLP |
| Capacity | cross-attention widened to about the parameters of MM-Trans (3.1M), and MM-Trans narrowed to about the parameters of cross-attention (1.8M) |
| Joint depth (MM-Trans) | 1, 2 (default), 4 layers |
| Fair concatenation | [h_tab ‖ attention-pooled text] with a learned query, instead of the frozen [CLS] state |
| Text encoder in fusion | BioClinical-ModernBERT (default), Clinical-Longformer (tied in Table 3) |

These variants answer three likely objections:
- "the Strokeformer pretraining on Covertype does nothing";
- "the winner only has more parameters";
- "the concatenation baseline was weakened".

If E3 changes the main method, the ablations apply to the new one.

- **Trimmed plan** (user, 2026-12-17: the journal deadline is close). Three variants are run, each with 1 seed and 5 folds in setting R:
  - `mmtrans_tabrand`: MM-Trans with the Strokeformer blocks randomly initialised and frozen. This answers "the pretraining does nothing".
  - `mmtrans_tabmlp`: MM-Trans with an MLP tabular encoder in place of the Strokeformer. This answers "the fusion needs the Strokeformer".
  - `concat_attnpool`: concatenation with an attention-pooled text vector. This answers "the concatenation baseline was weakened".
- **Dropped variants and why:**
  - Capacity and joint depth: story B does not claim that MM-Trans beats cross-attention (they tie, E3, E7), so "the winner only has more parameters" is not an objection to answer.
  - Strokeformer fully trainable and an FT-Transformer encoder: the random-init and MLP variants already bracket the role of the tabular encoder.
  - Clinical-Longformer in fusion: an encoder ablation, and Table 3 already compares the encoders.
- **Implementation:**
  - **Random-init blocks:** the official FITransformer is built exactly as `strokeformer.build`, without loading the checkpoint. Its blocks are frozen, so the variant keeps the same number of trainable parameters as MM-Trans.
    - The random initialisation comes from the run seed: `torch.manual_seed` runs before the model is built.
  - **MLP encoder** (trained):
    - Input: the numeric features, plus an 8-dimensional embedding per categorical feature.
    - Layers: Linear(n_in, 256), ReLU, Dropout(0.1), Linear(256, 192).
    - The output is one tabular token of the Strokeformer width. MM-Trans's projection and joint transformer are unchanged and read [CLS; tabular token; text tokens].
  - **Attention-pooled concatenation:** the text vector comes from the text-only model's pooling, LayerNorm(q + MHA(q, H_text)), with q a learned query. Then [h_tab ‖ text vector] goes to the MLP head.
    - It sits between concatenation and cross-attention: the text pooling is learned, but the tabular branch does not steer it.
  - **Report:** "Table 7. Ablations (E9)" in setting R lists MM-Trans, its two variants, concatenation and the attention-pooled concatenation, and gives:
    - ΔAUC (CI, DeLong p) and ΔAUPRC of MM-Trans against each row;
    - the attention-pooled concatenation against concatenation.
- **Results** (2026-12-17; `data/logs/phase_e9.sh`, GPU1 and GPU2, 16:30-20:07; Table 7). Pooled test AUC and AUPRC; MM-Trans has 3 seeds and each variant 1. The DeLong p is the largest over the 3 seed pairs, and the CI is the paired bootstrap CI of AUC(MM-Trans) − AUC(variant).

  | Model | Trainable params | AUC | AUPRC | DeLong p | ΔAUC, MM-Trans − variant (95% CI) |
  |---|---|---|---|---|---|
  | MM-Trans (reference) | 3.11M | 0.9491 | 0.827 | | |
  | Strokeformer blocks random-init, frozen | 3.11M | 0.9494 | 0.832 | 0.895 | −0.0017 to +0.0012 |
  | MLP tabular encoder | 2.01M | 0.9484 | 0.824 | 0.642 | −0.0010 to +0.0024 |
  | Concatenation, projected [CLS] | 1.54M | 0.9266 | 0.705 | <0.001 | +0.0201 to +0.0250 |
  | Concatenation, attention-pooled text | 1.81M | 0.9509 | 0.830 | 0.299 | −0.0032 to −0.0005 |

  Attention-pooled minus [CLS] concatenation: ΔAUC +0.024 (+0.022 to +0.027), ΔAUPRC +0.125 (+0.116 to +0.135).
  - **The Strokeformer pretraining does nothing here.** Random-init frozen blocks and a trained MLP both tie MM-Trans. The text carries the fusion, and any reasonable tabular encoder supplies the rest.
  - **The concatenation baseline was weakened, by its text vector.** The whole gap between concatenation and the attention-based fusions (0.024 AUC, 0.12 AUPRC) is the frozen encoder's [CLS] state. Pooled with a learned query, plain concatenation matches MM-Trans:
    - its pooled AUC is 0.0018 higher (bootstrap CI excludes 0; DeLong p 0.30);
    - its AUPRC is 0.003 higher pooled and 0.004 lower as a fold mean.
  - **Main method unchanged.** The variant was not a candidate in the validation selection of the main method. Swapping it in now would select on these test results. Its validation AUC (0.9508 vs 0.9502) is within the selection tie as well. Per the user's decision of 2026-12-17, the main method stays MM-Trans.
  - **Reading for story B:**
    - Once the text is read token by token (joint attention, cross-attention or a pooled query), the fusion architecture no longer matters.
    - Neither does the tabular encoder.
    - The paper states this as a finding: what matters is how the frozen text representation is read, not the fusion depth. The earlier "MM-Trans beats concatenation" claim becomes "token-level text pooling beats the [CLS] state".

### P2: explanations

- **E10. Modality attribution.**
  - Exact Shapley values over three players {tabular, clinical, radiology}: 8 masked evaluations per patient.
  - Uses the dropout-trained model of E6 only. Without dropout training the masked inputs are out of distribution.
  - Reported globally (by class and subgroup) and per patient.
- **E11. Tabular SHAP.**
  - GradientExplainer on the tabular inputs of the main model, with each patient's text held fixed.
  - Compared with CatBoost TreeSHAP; agreement measured by the rank correlation of mean |SHAP|.
  - Fold 0: 1,000 test rows, 200 background rows.
- **E12. Text attribution with a faithfulness test.**
  - Integrated Gradients on the token states at the fusion input, compared with attention (cross-attention weights; for MM-Trans, attention rollout from [CLS]).
  - Deletion test: replace the top-k attributed tokens (k = 1, 5, 10, 20) with padding and measure the drop in test AUC, against the same number of random tokens and of top-attention tokens.
  - An attribution that beats random is called faithful.
- **E13. Error analysis and cases.**
  - Four case types:
    - strokes missed by tabular models and caught by fusion;
    - false alarms of text-only models suppressed by fusion;
    - strokes missed by every model;
    - false positives with high confidence.
  - Each case shows modality attribution, top tabular SHAP and top text tokens.
  - Patient text is shown only as short de-identified excerpts.

**Step 7 protocol** (user-approved, 2026-12-17; written before running). Code: `src/stroke_exp/explain.py`; command `python src/run.py explain --what modality,tabular,text,cases`.

- **E10 changed to two players, {clinical, radiology}, with the tabular input always present.**
  - **Reason:** modality dropout removed text streams, never the tabular input. Masking the tabular input would have no in-distribution reference. Every text coalition, on the other hand, is a training condition.
  - **Values:**
    - v(S) is the model's logit with the streams in S present.
    - The four coalitions are the E6 predictions already saved: full text; `__no_radiology` (clinical only); `__no_clinical` (radiology only); `__no_text` (∅).
    - φ_clinical = ½[(v(C) − v(∅)) + (v(C,R) − v(R))], and φ_radiology likewise. They sum to v(full) − v(∅).
    - v(∅), the logit with no text, is reported next to them as the tabular-only prediction.
  - **Models:** dropout MM-Trans, dropout cross-attention and dropout CatBoost + TF-IDF SVD.
    - All test rows of the 5 folds.
    - Neural models: values per run, then averaged over the 3 seeds per row.
  - **Report:**
    - mean φ by class and by text availability;
    - the share of |φ| per stream;
    - the same for stroke rows by subtype.
  - **Check:** a row without a radiology report has the same input with and without the radiology stream, so its φ_radiology must be 0. The same holds for φ_clinical on rows without clinical text.
- **E11 as planned:**
  - Model: MM-Trans, standard training, seed 0, fold 0. Categorical inputs are one-hot, and their SHAP values are summed per feature.
  - Units: logit.
  - The wrapper must reproduce the model's logit (relative gap ≤ 1e-3).
  - TreeSHAP on the same rows for:
    - CatBoost (tabular only);
    - CatBoost + TF-IDF SVD. Its SVD columns are summed into one "text" value.
  - Agreement: the Spearman correlation of mean |SHAP| over the 31 features, and the overlap of the top 10.
- **E12, Integrated Gradients:**
  - Model: MM-Trans, seed 0, fold 0, all fold-0 test rows.
  - Input: the frozen token states, with the tabular input held fixed.
  - Baseline: the store's mean token state at every position.
  - 32 midpoint steps. The completeness gap |Σ IG − (z(x) − z(x′))| is reported.
  - A token's attribution is Σ over dimensions of (x − x′) · mean gradient.
- **E12, attention:** rollout from the fusion [CLS] through the 2 joint layers (Abnar and Zuidema 2020): heads averaged, identity added, rows normalised, layers multiplied. Only the text positions are kept.
- **E12, deletion test:**
  - **Candidates:** text tokens other than [CLS] and [SEP].
  - **Deletion:** the top k tokens (k = 1, 5, 10, 20) are masked out of attention. This is "replaced with padding".
  - **Rankings:**
    1. IG toward the model's decision: IG × (+1 if p ≥ the run's threshold, else −1). No label is used.
    2. Attention rollout.
    3. Random tokens: 3 seeded draws, averaged.
  - **Measures:**
    - comprehensiveness: the mean over rows of d · (z_full − z_deleted), with d the decision sign, in logit units;
    - test AUC after deletion.
  - **Criterion:** an attribution is faithful when its comprehensiveness CI (paired row bootstrap) lies above that of random deletion.
  - **Also reported:** the share of |IG| on clinical vs radiology tokens, and the words with the largest mean IG in stroke and non-stroke rows. Words are merged sub-word pieces; [MASK] and the stream prefixes are excluded.
- **E13, compact:**
  - **Data:** pooled test rows of the 5 folds, seed 0, each model at its own validation threshold.
  - **Models:** MM-Trans, Strokeformer, CatBoost, text only and CatBoost + TF-IDF SVD.
  - **Case types:**
    1. strokes missed by both tabular models and caught by MM-Trans;
    2. text-only false alarms that MM-Trans does not raise;
    3. strokes missed by all five models;
    4. MM-Trans false positives with a Platt-recalibrated probability ≥ 0.5.
  - **Aggregate table (paper):** per type, the count, text availability and age; for strokes also the subtype and code position.
  - **Cases:** one per type from fold 0, the largest margin. Each shows:
    - the model probabilities;
    - the modality Shapley values of dropout MM-Trans (labelled as such);
    - the top tabular SHAP;
    - the top IG words;
    - a short excerpt.

    Cases go to `results/analysis/cases.md`, which is git-ignored. They need the user's approval before any public use.
- **Figures:**
  - Fig. 5: modality Shapley values, and mean |SHAP| of MM-Trans against both CatBoost models.
  - Fig. 6: deletion curves.
  - A robustness figure from `summary.json`: AUC by test-time text condition and on eICU, standard vs dropout. It is drawn by `run.py report`.
  - E4 and E8 are rerun so that Figs. 3 and 4 use all 3 seeds. (Result: the rerun on 2026-12-17 wrote outputs identical to those of 2026-12-14, so they already used all 3 seeds.)
  - **TRIPOD+AI:** `docs/tripod-ai-checklist.md` maps the 27 items to where the repository addresses them. It also lists what the manuscript and the authors still have to supply.

**Step 7 results** (2026-12-17; `data/logs/phase_7.sh`, logs in `data/logs/step7/`).

- **E10** (`results/tables/modality_shapley.md`; all 65,391 test rows, 3 seeds averaged). Mean logits and Shapley values for dropout MM-Trans:

  | Rows | v(no text) | v(full) | φ clinical | φ radiology | share of \|φ\| on radiology |
  |---|---|---|---|---|---|
  | Strokes | −0.78 | +3.60 | +1.80 | +2.58 | 0.53 |
  | Strokes with both streams | | | +2.00 | +3.02 | 0.57 |
  | Non-strokes | −2.98 | −4.29 | −1.24 | −0.08 | 0.15 |

  - **Text moves strokes most.** For strokes, the text adds 4.4 logits to the tabular-only prediction, and radiology carries a little more than half of it.
  - **Clinical text clears non-strokes.** For non-strokes, the text lowers the logit by 1.3, almost all through the clinical text: 78% of them have no radiology report.
  - **By subtype:** ICH and SAH get +2.2 to +2.3 from clinical text and +2.9 from radiology. Ischemic strokes get +1.2 and +2.2, and start from the lowest tabular-only logit (−1.06).
  - **Other models:** cross-attention is nearly identical. Dropout CatBoost + TF-IDF SVD has the same pattern on a smaller logit scale: the radiology share for strokes is 0.59.
  - **Check passed:**
    - CatBoost: φ of an absent stream is exactly 0.
    - Neural models: at most 0.037 logit, from the encoder's batch arithmetic.
- **E11** (`results/tables/tabular_shap.md`; 1,000 fold-0 test rows).
  - **MM-Trans ranks the tabular inputs like a neurological examination:**
    - the three GCS components first;
    - then maximum SBP, hypertension, maximum glucose and age.
  - **The directions are clinical:**
    - lower GCS raises the stroke logit (ρ −0.48 to −0.90);
    - higher SBP raises it (+0.89), and so do age (+0.87) and hypertension (+0.81).
  - **Ranking agreement** (Spearman ρ of mean |SHAP|, top-10 overlap):

    | Pair | ρ | Top-10 overlap |
    |---|---|---|
    | MM-Trans vs CatBoost + TF-IDF SVD | 0.66 | 7/10 |
    | MM-Trans vs tabular-only CatBoost | 0.40 | 6/10 |

    The tabular-only model spreads its attribution over laboratory values and demographics: minimum haemoglobin, mean SBP, maximum PT, minimum heart rate, BMI and sex. A model that has the text concentrates on the neurological signs.
  - **CatBoost + TF-IDF SVD puts 63% of its mean |SHAP| on the text columns.**
- **E12** (`results/tables/text_attribution.md`; all 13,006 fold-0 test rows).
  - **IG is complete:** the median relative completeness gap is 0.2%, the 95th percentile 3.2%. The rollout forward pass matches the model logit within 3e-5.
  - **Deletion test:** IG is faithful, and attention rollout much less so.

    | k | Comprehensiveness: IG | Rollout | Random | Test AUC after deletion: IG | Rollout | Random |
    |---|---|---|---|---|---|---|
    | 5 | +0.55 | +0.07 | 0.00 | 0.944 | 0.948 | 0.952 |
    | 20 | +1.08 | +0.22 | 0.00 | 0.899 | 0.933 | 0.952 |

    - Comprehensiveness is in logit units. The full-text AUC is 0.952.
    - IG − random has its CI above 0 at every k. IG − rollout is +0.15 to +0.86, also with CIs above 0.
  - **Stream shares:** with both streams present, radiology holds 63% of |IG| in stroke rows and 47% in non-stroke rows, consistent with E10.
  - **Words toward stroke:**
    - "hemorrhage", by far the largest;
    - "stroke", "weakness", "hypodensity", "IPH", "droop", "SAH", "M1", "slurred", "infarct", "occlusion".
  - **Words against stroke in non-stroke rows:**
    - "RA" (room air), "fall", "fracture", "respiratory", "ERCP", "arrest";
    - "subdural", "SDH" and "hematoma". These are bleeds the label excludes (I62), so the model has learned the label's boundary.
  - **Caution:** word-level IG pools each word over all its contexts, including negations ("no hemorrhage"), so a word's value is not its meaning. The paper shows it as a summary, next to the deletion test that validates the attribution.
- **E13** (`results/tables/error_analysis.md`; pooled test rows, seed 0).

  | Type | n | Radiology report | Ischemic / ICH / SAH | Stroke code primary |
  |---|---|---|---|---|
  | All strokes | 5,503 | 84% | 45 / 42 / 13% | 69% |
  | Caught by MM-Trans, missed by both tabular models | 1,444 (26% of strokes) | 93% | 37 / 45 / 18% | 76% |
  | Missed by all five models | 898 (16% of strokes) | 40% | 73 / 19 / 8% | 10% |
  | Text-only false alarms that MM-Trans does not raise | 181 | 88% | | |
  | MM-Trans false positives, recalibrated p ≥ 0.5 | 648 | 86% | | |

  - **The strokes every model misses are mostly secondary-code ischemic strokes without an early neuro-imaging report,** i.e. in-hospital strokes. This is the expected weakness (E8): the information is not in the first window, whatever the model.
  - **Confident false positives mostly have a neuro-imaging report.**
  - **Cases:** one per type from fold 0, in `results/analysis/cases.md` (git-ignored). They are not shown to anyone until the user approves; their excerpts must be checked for identifiers first.

**Supplement material** (user request, 2026-12-17, while the paper template is prepared; protocol written before running). Code: `src/stroke_exp/supplement.py`; command `python src/run.py supplement --what predictors,flow,sets,sites,hyper`. CPU only, from the built cohorts and the saved runs. Nothing is trained.

- **`predictors`: MIMIC-IV vs eICU** (TRIPOD+AI 20b, 20c). Raw cohort values, not the preprocessed ones.
  - Characteristics: admissions, patients, stroke rate, subtype, code position, age, sex, neuro ICU, text availability, years.
  - Every predictor:
    - numeric features: median [IQR] and missing %;
    - categorical features: % per level, and missing %.
  - The standardised mean difference (SMD) eICU vs MIMIC-IV per numeric feature and per level. |SMD| > 0.1 is flagged as a shift.
  - Output: `results/tables/predictors.md`.
- **`flow`: flow diagram** (TRIPOD+AI 20a) from the cohort flow in each `build_report.json`, plus the analysis sets.
  - Output: `results/figures/flow.png`.
- **`sets`: participants and events per analysis** (TRIPOD+AI 21):
  - each CV fold's training, validation and test rows and strokes;
  - the temporal split;
  - eICU.
  - Output: `results/tables/analysis_sets.md`.
- **`sites`: eICU heterogeneity across hospitals** (TRIPOD+AI 12d, 23b).
  - Models: CatBoost, Strokeformer, dropout MM-Trans and dropout CatBoost + TF-IDF SVD. Each uses the averaged probability over its runs, as in Table 6.
  - Hospitals: those with at least 20 strokes and 20 non-strokes (`config.SITE_MIN_CLASS`).
  - Per hospital: AUC with the DeLong variance.
  - Pooling: DerSimonian-Laird random effects on logit(AUC). Reported: pooled AUC with 95% CI, the 95% prediction interval (t with k − 2 degrees of freedom) and I².
  - Paired view: per hospital, AUC(dropout MM-Trans) − AUC(CatBoost). Reported: its median, and the share of hospitals above 0.
  - Also reported: the number of hospitals in the cohort and how many are included.
  - Output: `results/tables/eicu_sites.md`, `results/figures/eicu_sites.png`.
- **`hyper`: hyperparameters and compute.**
  - The configuration in force (`config.py`).
  - The grid point selected per fold for the classical models.
  - The best epoch per run for the neural models.
  - Training time per experiment: the sum of each run's `seconds`. Neural models ran on A30 GPUs shared with other jobs; classical models on the CPU.
  - Output: `results/tables/hyperparameters.md`.

**Supplement results** (2026-12-17; CPU, about 10 s):

- **Shift between the cohorts.** 19 of 31 predictors have at least one |SMD| > 0.1 (eICU minus MIMIC-IV).
  - The largest are:
    - smoking history, 1.19: not recorded in eICU (spec 01);
    - SpO2 min, −0.56;
    - GCS eye, motor and verbal min, +0.44 to +0.54: eICU patients are less impaired;
    - SBP and DBP max, +0.43 and +0.46;
    - hemoglobin min, +0.32;
    - the comorbidity flags, −0.26 to −0.33: coded less often in eICU.
  - GCS and SBP are the features that MM-Trans relies on most (E11). This explains part of the eICU drop.
  - eICU strokes: subtype unspecified for 32.5% of strokes (MIMIC-IV: 0%).
- **eICU across hospitals.**
  - Coverage: 83 of 207 hospitals qualify; together they hold 78% of admissions and 93% of strokes.
  - Results by model:

    | Model | Pooled hospital AUC (95% CI) | 95% prediction interval | I² |
    |---|---|---|---|
    | CatBoost | 0.801 (0.792-0.810) | 0.730-0.857 | 67% |
    | Strokeformer | 0.794 | 0.727-0.848 | 63% |
    | Dropout MM-Trans | 0.786 (0.777-0.794) | 0.725-0.836 | 59% |
    | Dropout CatBoost + TF-IDF | 0.790 | 0.725-0.843 | 62% |

  - Per hospital, dropout MM-Trans minus CatBoost: median −0.015 [IQR −0.025, −0.009]. Dropout MM-Trans is above CatBoost in 14 of 83 hospitals (17%).
  - The whole-cohort ranking of Table 6 therefore holds hospital by hospital: without text, the tabular CatBoost stays the best model.
  - Heterogeneity is moderate and similar for every model.
- **Flow, analysis sets, hyperparameters:**
  - Flow:
    - MIMIC-IV: 85,242 admissions to 65,391 after the text rule removes 19,757;
    - eICU: 166,355 stays to 155,986.
  - Analysis sets:
    - CV test folds: 13,006-13,215 admissions, about 1,100 strokes each;
    - temporal test set: 11,734 admissions, 12.5% stroke.
  - Compute: 168 hours of training in total, 161 of them neural on the GPU.

## 5. Paper outline (results to collect)

| Item | Content | From |
|---|---|---|
| Table 1 | cohorts (MIMIC-IV, eICU), text availability, stroke rate by availability | done |
| Table 2 | benchmark, setting R: tabular, text, classical baselines, late fusion, joint fusion; 3 seeds | Table 2 + E1 + E3 |
| Table 3 | text encoders, text only, with a TF-IDF row | done + E1 |
| Table 4 | strict setting S24 and horizons | E2 |
| Table 5 | text streams and missing-modality robustness | E5 + E6 |
| Table 6 | external (eICU, no text) and temporal validation | E6 + E7 |
| Table 7 | ablations | E9 |
| Fig. 2 | horizon curve | E2 |
| Fig. 3 | calibration and decision curves | E4 |
| Fig. 4 | subgroup forest plot | E8 |
| Fig. 5 | modality attribution + tabular SHAP | E10 + E11 |
| Fig. 6 | text attribution, faithfulness curve, cases | E12 + E13 |
| Supplement | leakage audit (sections 1, 3); flow diagram, MIMIC-IV vs eICU predictors, analysis sets, eICU per hospital, hyperparameters and compute (`run.py supplement`); TRIPOD+AI checklist (`docs/tripod-ai-checklist.md`) | done |

**Story gate** (after E1, E2 and E3):

| Outcome | Narrative |
|---|---|
| A: joint fusion beats TF-IDF + tabular in R and S24 (CI of ΔAUC above 0) | robust multimodal stroke identification. Joint fusion > late fusion > unimodal, it holds under strict timing, and dropout training makes it usable without text (eICU). |
| B: classical models match deep fusion | what information is available, and when, matters more than the architecture. A careful benchmark with leakage control and a horizon curve; deep fusion is kept for robustness to missing modalities and for explanations. |

Both stories are publishable. B is the more conservative one. The choice is written here when the
gate is passed.

**Decision (2026-12-15): story B.** The rule for A fails:
- In R, MM-Trans vs TF-IDF + tabular LR is +0.0012 (CI −0.0008 to +0.0033).
- In S24, MM-Trans vs the best classical text + tabular model is +0.0015 (CI −0.0012 to +0.0039).
- In S12 and S6, CatBoost + TF-IDF SVD matches MM-Trans too (+0.0031 and −0.0001 AUC).

Story B is what the results support:
- The information, and when it is available, drives performance. Retrospective information is worth
  0.025 AUC to MM-Trans (R vs S24).
- The architecture does not. MM-Trans equals cross-attention, and a classical text + tabular model
  matches both in every setting.
- Deep fusion is kept for three things that B leaves open:
  - the higher AUPRC: +0.026 to +0.039 over CatBoost + TF-IDF SVD, CI above 0 in every setting (E2 results);
  - robustness to a missing text stream (E6). Amended after step 6: dropout training gives the classical reference the same robustness. Deep fusion keeps its AUPRC edge with any text present, not robustness as such (E6, "Classical text dropout");
  - explanations (E10-E13).
- Consequences for the rest of the plan:
  - The main method stays MM-Trans.
  - CatBoost + TF-IDF SVD is the classical reference of every later comparison.
  - The paper leads with the horizon figure.

## 6. Order of work

| Step | Content | Resources | Depends on |
|---|---|---|---|
| 1 | E1 (setting R), E4 and E8 on existing predictions | CPU | - |
| 1' | E3 seeds 1 and 2, setting R | 3 GPU lanes, about 20 h | - |
| 2 | data views: strict comorbidities, time-cut radiology, 6/12 h windows, stream variants, temporal split; encode new stores | CPU + short GPU encodes | - |
| 3 | E2 (strict + horizons), E1 in S24 | GPU + CPU | 2 |
| 4 | **story gate**; E5 | GPU | 1, 1', 3 |
| 5 | E6 (dropout, eICU), E7 (temporal) | GPU | 2, 4 |
| 6 | E9 ablations on the final main method | GPU | 4 |
| 7 | E10-E13 explanations; figures; TRIPOD+AI checklist | GPU + CPU | 5, 6 |

Steps 1 and 1' start together: step 1 uses only the CPU, and the seeds are needed whatever the story.
Step 2 runs on the CPU while the seeds train. On the shared GPUs (about 1.8 GB free per A30), all
steps take about 4-6 days.

## 7. Resources and housekeeping

- **Disk:** 1.6 TB free on `/mnt/disk1`. Text stores take 121 GB. New BioClinical-ModernBERT variants add about 30-40 GB.
- **Disk cleanup:** the ClinicalModernBERT `clinical` / `radiology` stores (27 GB) belong to the archived run and can be deleted when space is needed.
- **RAM:** at most two large stores in `/dev/shm` at a time (63 GB). Drop each one after its stage.
- **MM-Trans:** needs the evaluation batch of 8. Never let two processes train the same (experiment, fold, seed). The runner skips only finished folds.
- **Archive:** results of every setting live under `results/`. Superseded runs move to an archive folder with a README stating why.
