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
- **Storage:** each variant is encoded only for the rows where it differs from "both", to save disk and RAM.
- **Models:** text-only, cross-attention and the main method, on clinical-only, radiology-only and both. Both is already run.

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

**E7. Temporal validation.**

- **Split:** train and validation on anchor year groups 2008-2016 (53,657 admissions; validation is a patient-grouped 15%). Test on 2017-2019 (11,734 admissions, 12.5% stroke).
- **Models:** CatBoost, Strokeformer, text-only, late fusion, cross-attention, the main method and TF-IDF + tabular; 3 seeds for neural models; settings R and S24.
- **Placement:** this is the external check for the multimodal models, because eICU has no text.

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
| Supplement | leakage audit, hyperparameters, TRIPOD+AI checklist, compute | sections 1, 3 |

**Story gate** (after E1, E2 and E3):

| Outcome | Narrative |
|---|---|
| A: joint fusion beats TF-IDF + tabular in R and S24 (CI of ΔAUC above 0) | robust multimodal stroke identification. Joint fusion > late fusion > unimodal, it holds under strict timing, and dropout training makes it usable without text (eICU). |
| B: classical models match deep fusion | what information is available, and when, matters more than the architecture. A careful benchmark with leakage control and a horizon curve; deep fusion is kept for robustness to missing modalities and for explanations. |

Both stories are publishable. B is the more conservative one. The choice is written here when the
gate is passed.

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
