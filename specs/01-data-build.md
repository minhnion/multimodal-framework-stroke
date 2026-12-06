# Data build: MIMIC-IV stroke cohort and eICU external cohort

This is the data part of the reproduction of *A Cross-Attention Multimodal Framework for Stroke
Prediction*. It follows the paper where the paper is explicit and checkable. Where the paper is
silent, contradicts itself or cannot be built from the raw data, the choice made here is written down
with its reason. There is one version of the data, not a "code" and a "paper" variant.

Code: `data-builder/`. Constants: `data-builder/stroke_data/config.py`.

## Sources

| Source | Version | Used for |
|---|---|---|
| MIMIC-IV | 3.1 (`hosp`, `icu`) | cohort, labels, tabular features |
| MIMIC-IV-Note | 2.2 (`discharge`, `radiology`, `radiology_detail`) | clinical text, radiology text |
| eICU-CRD | 2.0 | external test cohort |

The paper names these three databases without versions; the raw folder holds the latest release of
each. MIMIC-IV 3.1 adds ICU stays from 2020 to 2022 that MIMIC-IV-Note 2.2 does not cover, so those
stays have no text and leave the cohort through the paper's text rule.

## Unit, index time and windows

- One row per hospital admission that has an ICU stay; the first ICU stay is the index stay.
- T0 = ICU `intime`; cutoff = T0 + 24 h ("first 24 hours of ICU admission").
- Vital signs, GCS and heart rhythm: charted in [T0, cutoff].
- ICU weight and height are static, and the admission weight is often charted minutes to hours before
  `intime`: any value of the index ICU stay charted before the cutoff counts.
- Labs and radiology also cover the ED / ward time before the ICU: from
  `pre_icu_start = max(hospital arrival, T0 - 24 h)` to the cutoff, where hospital arrival is the
  earlier of `edregtime` and `admittime`. Without this, the head CT done in the ED, which is the
  report the paper's case studies rely on, would be lost for most stroke patients.
- A lab or report counts only if its result was stored by the cutoff (`storetime <= cutoff`).

## Label

`stroke = 1` when the admission has an acute-stroke ICD code in any position:

- ICD-10: I60 (subarachnoid), I61 (intracerebral), I63 (infarction).
- ICD-9: 430, 431, 433.x1 and 434.x1 (occlusion with infarction), 436.
- Not stroke: TIA (G45, 435), sequelae (I69, 438), I62 / 432 (mostly subdural), 433.x0 / 434.x0.

The paper does not give its code list. `stroke_subtype` (ischemic / ich / sah / unspecified) and
`stroke_primary` (stroke code in first position) are kept for analysis only, never as input.

**No negative sampling.** Every eligible ICU admission is kept, so the stroke rate is the natural one
of the cohort. The paper's 36.81% cannot be traced to a stated rule and was not targeted.

## Tabular features (31 = 23 numeric + 8 categorical)

The paper gives the counts and examples. The exact list matches the original author's feature table
(found in the git history of `../mimic-iv`), whose counts agree with the paper.

| Feature | MIMIC-IV source | Window | eICU source |
|---|---|---|---|
| age | `anchor_age` + admission year - `anchor_year` | - | `patient.age` ("> 89" = 90) |
| bmi | ICU admission weight (226512, else 224639) / height (226730, 226707); else latest OMR BMI within 3 years before admission | index ICU stay, up to cutoff | `admissionweight` / `admissionheight` |
| sbp_max, sbp_mean | 220050, 220179, 225309 | [T0, cutoff] | vitalPeriodic, vitalAperiodic, nurseCharting |
| dbp_max, dbp_mean | 220051, 220180, 225310 | [T0, cutoff] | same |
| hr_max, hr_mean, hr_min | 220045 | [T0, cutoff] | same |
| spo2_min, spo2_mean | 220277 | [T0, cutoff] | same |
| gcs_eye_min, gcs_verbal_min, gcs_motor_min, gcs_motor_max | 220739, 223900, 223901 (charted score; "No Response-ETT" = 1 as stored) | [T0, cutoff] | physicalExam GCS scores, nurseCharting; APACHE day-1 worst value if none |
| glucose_max/min/mean | labs 50931, 50809; chart 220621, 225664, 226537 | labs from pre-ICU start, chart from T0 | lab `glucose`, `bedside glucose` |
| inr_max, pt_max | 51237, 51274 | pre-ICU start to cutoff | `PT - INR`, `PT` |
| hemoglobin_min | 51222, 50811 | same | `Hgb` |
| platelet_min | 51265 | same | `platelets x 1000` |
| troponin_t_max | 51003; censored results such as "<0.01" take the bound | same | `troponin - T` |
| race | `admissions.race` grouped: WHITE, BLACK, HISPANIC, ASIAN, OTHER, UNKNOWN | - | `ethnicity`, same groups |
| gender | M / F | - | Male / Female |
| hypertension, atrial_fibrillation, diabetes, smoking_history, ischemic_heart_disease | ICD codes of this admission and of every earlier admission of the patient | - | diagnosis ICD codes + pastHistory |
| ecg_af_24h | heart rhythm 220048 shows AF | [T0, cutoff] | AF on the problem list in the first 24 h |

Values outside physiological ranges (`PLAUSIBLE_RANGES` in config.py) are dropped before aggregation.

**Missing values are kept as missing.** The paper imputes with training-set medians / modes and
standardises; that has to be fitted per training fold, so it belongs to the training code, not here.

## Text

**Clinical text.** MIMIC-IV-Note 2.2 has no triage or admission notes: it has discharge summaries and
radiology reports only. The paper's "clinical notes (triage and admission assessments)" are therefore
built from the admission-time sections of the discharge summary: Chief Complaint, History of Present
Illness (with any review of systems and ED course written inside it) and Past Medical History. Every
section that describes the stay itself (pertinent results, hospital course, discharge diagnosis,
medications, instructions) is dropped, and a kept header found after the hospital course is ignored.
This is how the paper's "discharge summaries and retrospective diagnostic conclusions were excluded"
is read here. Residual risk: these sections are written down at discharge, even though their content
is the admission picture.

**Radiology text.** Diagnostic neuro-imaging only, as the paper describes it: CT / CTA / MR / MRA /
MRV of the head or brain, CTA / MRA of the neck, perfusion and stroke-protocol studies, plus addenda
of those reports. Reports are joined in time order. TECHNIQUE and DOSE sections (acquisition
parameters, radiation dose) are removed: they carry no clinical content and cost tokens. Chest films and other studies are left out: with
them, almost every ICU patient has a radiology report and the coverage gap the paper describes
disappears.

**Cleaning** (paper section 3.3): lowercase, whitespace normalised, de-identification markers replaced
with `[MASK]`. MIMIC-IV marks them `___`, not the MIMIC-III `[** ... **]` the paper mentions, so both
are masked; runs of masks collapse to one.

**Model input** (paper Eq. 8): `clinical: <clinical text> [SEP] radiology: <radiology text>`, with
"no clinical history" / "no radiology report" for a missing stream. A stream counts as present with
at least 3 content words.

**Inclusion rule** (paper section 4.1): admissions with neither clinical nor radiology text are left
out.

## Other exclusions

- Age under 18.
- No heart rate, blood pressure or SpO2 at all in the first 24 h (data error or no ICU charting).

## Cross-validation splits

Stratified 5-fold CV with an inner 12.5% validation split per training pool, as in the paper. One
change: folds are grouped by patient, so all admissions of a patient sit in one part. The paper
stratified admissions only, which lets a patient appear in both train and test. Seed 42. Stored in
`splits.json` and in the `fold` column (test fold of each row).

## eICU external cohort

- One row per hospital stay, from its first ICU unit stay; offsets are minutes from unit admission.
- Same 31 features with the sources above. Smoking is not recorded in eICU, so it is almost always 0.
  Most eICU hospitals measure troponin I, not T, so `troponin_t_max` is missing for about 90% of stays.
- Label: the diagnosis table, by stroke diagnosis string or by the same ICD rules. Traumatic
  subarachnoid haemorrhage is not stroke, including the strings eICU files under the stroke branch. Hospital stays without any diagnosis entry are left out,
  because their label cannot be checked.
- **No text.** eICU has no free-text notes and no radiology reports (its `note` table holds templated
  fragments only), so both streams are the placeholders. The APACHE admission diagnosis is not used
  as text because it names the outcome ("CVA ... stroke"). eICU results therefore measure the model
  with the text modality absent; they are not comparable with the paper's Table 6.
- No folds: the whole cohort is a test set.

## Outputs

`data/processed/<mimic_stroke|eicu_stroke>/`:

| File | Content |
|---|---|
| `cohort.pkl`, `cohort.csv` | one row per admission: ids, times, label, 31 features (raw, with NaN), text fields, audit columns, `fold` |
| `splits.json` | per fold: train / val / test `hadm_id` lists (MIMIC only) |
| `feature_spec.json` | column roles for the training code |
| `build_report.md`, `build_report.json` | cohort flow, label and text statistics, per-class feature summaries, automatic checks |

Intermediate extractions are cached in `data/cache/` (delete it to rebuild from raw).
