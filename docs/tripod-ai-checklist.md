# TRIPOD+AI checklist: where each item is addressed

TRIPOD+AI (Collins et al., BMJ 2024;385:e078378) has 27 items. This file maps each item to where the
project already holds the content: a spec, a results file, or the code. It also flags what the manuscript
still has to write and what only the authors can supply.

**Caveat:** item topics are abbreviated here. Before submission, check every item against the
official checklist (Table 2 / Supplementary Table 2 of the statement), and fill the abstract checklist
(13 items).

**Status values:**
- **ready:** the content exists in the repository.
- **write:** the content exists, but the manuscript must state it.
- **authors:** only the authors can supply it.
- **gap:** an analysis or table is missing.

| Item | Topic (abbreviated) | Where | Status |
|---|---|---|---|
| 1 | Title: development/evaluation of a multivariable model, population, outcome | Manuscript. Suggested elements: development, internal (cross-validation), temporal and external validation; multimodal (tabular + clinical and radiology text); stroke; adult ICU admissions. | write |
| 2 | Abstract (TRIPOD+AI for Abstracts) | Manuscript | write |
| 3a | Healthcare context and rationale | Manuscript. The task is mainly diagnostic: identifying stroke in an ICU admission from first-24 h data. It is partly prognostic for in-hospital strokes, i.e. secondary codes (spec 01 Label; E8, E13). | write |
| 3b | Target population, intended purpose | Adult ICU admissions; flagging stroke from the first 24 h of data and notes. The retrospective setting R and the strict settings S6/S12/S24 match two intended uses (specs/03 section 2, E2). | write |
| 3c | Known health inequalities | Manuscript introduction (literature). Our subgroup results are in E8: `results/tables/fairness.md`. | write |
| 4 | Objectives: development and/or validation | specs/03 section 1 and the story B decision (section 5) | write |
| 5a | Data sources, development and evaluation | specs/01 Sources: MIMIC-IV 3.1 and MIMIC-IV-Note 2.2 (development, temporal split); eICU-CRD 2.0 (external, no text) | ready |
| 5b | Dates of data | MIMIC-IV anchor-year groups 2008-2019, all four present in the cohort (`data/processed/mimic_stroke/build_report.md`). The text rule drops the 2020-2022 stays. eICU-CRD covers 2014-2015. Check the exact eICU range against its documentation. | write |
| 6a | Setting | MIMIC-IV: ICUs of one tertiary academic hospital in Boston. eICU-CRD: 207 US hospitals in our cohort (`results/tables/predictors.md`). | ready |
| 6b | Eligibility | specs/01 "Unit, index time and windows", "Other exclusions" and the text rule. The flow table is in `build_report.md`: 85,242 to 65,391. | ready |
| 6c | Treatments | No treatment variables are used. The manuscript must say so. | write |
| 7 | Data preparation, quality checks | specs/01 (feature windows; `storetime` ≤ cutoff; text streams); specs/02 "Protocol shared by all models" (per-fold preprocessing); leakage audit (specs/03 section 3) | ready |
| 8a | Outcome definition and time horizon | specs/01 Label: acute-stroke ICD code in any position of the admission. The horizon is the hospital admission. | ready |
| 8b | Subjective outcome assessment | ICD codes are assigned by hospital coders, not adjudicated. State it as a limitation. | write |
| 8c | Blinding of outcome assessment | Not blinded: coders see the same record, including the notes. The strict settings (E2) and the leakage audit bound the effect. | write |
| 9a | Choice of initial predictors | The 31 features of the reproduced paper, plus clinical and radiology text (specs/01, 02) | ready |
| 9b | Predictor definitions, timing | specs/01 "Tabular features", "Text", windows; specs/03 E2 for the strict views | ready |
| 9c | Subjective predictors | GCS (bedside assessment) and free text (clinician-written) | write |
| 10 | Sample size | All eligible admissions; no formal calculation. Development: 65,391 admissions, 5,503 strokes. eICU: 155,986 admissions, 10,018 strokes (Table 1). | write |
| 11 | Missing data | Numeric features: training-fold median imputation (specs/02). A missing text stream becomes a placeholder. Missing text at test time is studied in E6. | ready |
| 12a | Use of the data | 5-fold patient-grouped CV with an inner validation split; temporal split (E7); eICU external (E6). Selection on validation only (specs/03 section 3). | ready |
| 12b | Predictor handling | Per-fold standardisation and categorical codes; frozen text encoders; TF-IDF for the classical models (specs/02, 03) | ready |
| 12c | Model types, building steps, tuning | specs/02 "Models", specs/03 E1-E3, E9; `src/stroke_exp/config.py` | ready |
| 12d | Heterogeneity across clusters | Folds and seeds (mean ± sd); subgroups (E8); eICU hospitals: per-hospital AUC pooled by random effects, with I² and a prediction interval (`results/tables/eicu_sites.md`; specs/03 "Supplement material") | ready |
| 12e | Performance measures and plots | AUC, AUPRC, F1, calibration (Brier, ECE, intercept, slope), decision curves, DeLong and bootstrap CIs (specs/03 section 3, E4) | ready |
| 12f | Model updating (e.g. recalibration) | Platt recalibration per run on validation rows (E4). eICU: a no-text threshold from MIMIC validation rows, with no eICU labels (E6, step 5b). | ready |
| 12g | How predictions were calculated in evaluation | `src/run.py` (train, eicu, removal); saved checkpoints | ready |
| 13 | Class imbalance | Natural prevalence (8.4%); balanced class weights; Platt recalibration (CLAUDE.md rules, specs/02) | ready |
| 14 | Fairness | Subgroup evaluation by age, sex, race, ICU type, text availability and year group (E8). No mitigation is applied; state this. | write |
| 15 | Model output | Probability (recalibrated), and a flag at the F1-optimal validation threshold; operating points (E4) | ready |
| 16 | Development vs evaluation differences | specs/01 eICU: no text; troponin I instead of T (about 90% missing); smoking not recorded. Temporal split: later years. | ready |
| 17 | Ethical approval | De-identified PhysioNet data under the credentialed data use agreement. Cite the source IRBs (MIMIC-IV, eICU-CRD) as the databases require. | authors |
| 18a | Funding | | authors |
| 18b | Conflicts of interest | | authors |
| 18c | Protocol | `specs/03-paper-experiments.md`: each protocol change is dated and written before its run | write |
| 18d | Registration | Not registered; state this. | authors |
| 18e | Data sharing | MIMIC-IV, MIMIC-IV-Note and eICU-CRD via PhysioNet credentialed access; no derived patient data shared | write |
| 18f | Code sharing | This repository, once public. Patient-level outputs are excluded (`.gitignore`). | write |
| 19 | Patient and public involvement | None; state this. | authors |
| 20a | Participant flow | `results/figures/flow.png` (both cohorts, exclusions, analysis sets), from `build_report.json` | ready |
| 20b | Participant characteristics | Table 1 (cohorts); `results/tables/predictors.md`; `build_report.md` (features by class) | write |
| 20c | Development vs evaluation distributions | `results/tables/predictors.md`: characteristics and every predictor in MIMIC-IV and eICU, missing %, SMD | ready |
| 21 | Participants and events per analysis | `results/tables/analysis_sets.md`: every CV fold (train, validation, test), the temporal split and eICU | ready |
| 22 | Full model specification | Code, `config.py`, the official Strokeformer commit; hyperparameters, selected grid points and compute in `results/tables/hyperparameters.md`. Whether trained weights can be released under the data use agreement is still to be decided. | authors |
| 23a | Performance with CIs, incl. subgroups | Tables 2-7 (`results/tables/results.md`), E8 (`fairness.md`), E4 (`calibration.md`), temporal (`temporal.md`), horizons (`horizons.md`) | ready |
| 23b | Heterogeneity in performance | Folds, seeds and subgroups (E8); eICU per hospital (`results/tables/eicu_sites.md`, `results/figures/eicu_sites.png`) | ready |
| 24 | Model updating results | Recalibration (E4); the no-text threshold on eICU (Table 6, "Operating point") | ready |
| 25 | Interpretation, incl. fairness | Manuscript; story B (specs/03 section 5) | write |
| 26 | Limitations | Single development centre; ICD labels; secondary-code strokes (E8, E13); eICU without text; part of the clinical text comes from discharge documentation (timing, E2) | write |
| 27a | Poor or unavailable input data | Modality dropout and the no-text threshold (E6); imputation of missing features | ready |
| 27b | User interaction with inputs | None required: the inputs come from the EHR automatically | write |
| 27c | Next steps | Prospective or temporal deployment at sites with notes; external validation with text | write |

**Gaps:** none left on the analysis side. The four found on 2026-12-17 (eICU hospital count, predictor table,
per-hospital eICU AUC, flow diagram) were closed the same day by `python src/run.py supplement`. What remains
is writing (status write) and what only the authors can supply (status authors).
