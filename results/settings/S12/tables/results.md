# Results (MIMIC-IV, strict setting at t0 + 12 h)

Only what is known at T0 + h: comorbidities from admissions discharged before this one, measurements and neuro-imaging reports done and stored by T0 + h, no clinical text (it comes from the discharge summary). Same rows, labels and folds as setting R.

A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one scale (this changes no fold's AUC), averaged over seeds; 95% CI from 2000 patient-level bootstrap resamples of that average. Val AUC: mean ± sd over runs on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: the paired bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. Classical and rule baselines are deterministic and have one seed.

## Table 3. Text encoders, text only

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalLongformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | **BioClinicalModernBERT** | 3 | 0.8446 ± 0.0072 | 0.8426 (0.8361-0.8497) | 0.6758 ± 0.0177 | 0.6999 ± 0.0180 | 0.6167 ± 0.0259 | 0.8118 ± 0.0425 | 0.8466 ± 0.0144 | reference | - |
| Text | ClinicalModernBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| BioClinicalModernBERT | 0.8466 ± 0.0144 | 0.6726 | yes | **yes** |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| MM-Trans (early fusion) | 0.9017 ± 0.0127 | 0.7288 | yes | **yes** |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.8988 ± 0.0123 | 0.7068 | no |  |

Main method: **MM-Trans (early fusion)**. Not run in this setting, so not compared: Late fusion (Strokeformer + BioClinicalModernBERT), Feature concatenation, Cross-attention fusion (paper), MedFuse-style fusion (adapted).

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|---|
| Late fusion (CatBoost + BioClinicalModernBERT) | 0 | 0.05, 0.25, 0.30, 0.15, 0.10 | 0.8989 | 0.8961 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 1 | 0.15, 0.15, 0.20, 0.05, 0.10 | 0.8996 | 0.8954 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 2 | 0.05, 0.15, 0.20, 0.15, 0.25 | 0.8979 | 0.8950 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | SVM (RBF, Nystroem) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Random Forest | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | XGBoost | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | LightGBM | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | CatBoost | 1 | 0.8265 ± 0.0081 | 0.8261 (0.8200-0.8322) | 0.3835 ± 0.0157 | 0.4158 ± 0.0245 | 0.4781 ± 0.0731 | 0.3734 ± 0.0219 | 0.8877 ± 0.0093 | 0.9254 ± 0.0161 | 0.8263 ± 0.0087 | - | <0.001 | +0.0708 to +0.0806 |
| Tabular | TabNet | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | TabTransformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | FT-Transformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Strokeformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Availability | Neuro-imaging report present (flag alone) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular + flags | CatBoost + text-availability flags | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | BioClinicalModernBERT | 3 | 0.8446 ± 0.0072 | 0.8426 (0.8361-0.8497) | 0.6758 ± 0.0177 | 0.6999 ± 0.0180 | 0.6167 ± 0.0259 | 0.8118 ± 0.0425 | 0.9555 ± 0.0033 | 0.9866 ± 0.0041 | 0.8466 ± 0.0144 | 592k | <0.001 | +0.0538 to +0.0642 |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.8938 ± 0.0032 | 0.8935 (0.8879-0.8991) | 0.7055 ± 0.0077 | 0.6772 ± 0.0103 | 0.6035 ± 0.0190 | 0.7725 ± 0.0232 | 0.9516 ± 0.0019 | 0.9836 ± 0.0026 | 0.8902 ± 0.0130 | - | <0.001 | +0.0054 to +0.0109 |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.8988 ± 0.0032 | 0.8984 (0.8934-0.9040) | 0.6891 ± 0.0038 | 0.6552 ± 0.0081 | 0.6155 ± 0.0277 | 0.7022 ± 0.0244 | 0.9455 ± 0.0014 | 0.9759 ± 0.0035 | 0.8971 ± 0.0130 | - | 0.125 | +0.0003 to +0.0059 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9022 ± 0.0056 | 0.8977 (0.8924-0.9033) | 0.7148 ± 0.0201 | 0.7007 ± 0.0176 | 0.6140 ± 0.0283 | 0.8193 ± 0.0447 | 0.9558 ± 0.0032 | 0.9873 ± 0.0042 | 0.8988 ± 0.0123 | - | 0.113 | +0.0011 to +0.0066 |
| Tab + Text | Feature concatenation | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Cross-attention fusion (paper) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | MedFuse-style fusion (adapted) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.9040 ± 0.0050 | 0.9016 (0.8964-0.9070) | 0.7345 ± 0.0128 | 0.7083 ± 0.0129 | 0.6268 ± 0.0272 | 0.8162 ± 0.0275 | 0.9566 ± 0.0016 | 0.9869 ± 0.0028 | 0.9017 ± 0.0127 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.9016 | 0.8426 | +0.0590 (+0.0538 to +0.0642) | <0.001 | 0.7253 | 0.6735 | +0.0518 (+0.0462 to +0.0576) |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | CatBoost | 0.9016 | 0.8261 | +0.0755 (+0.0708 to +0.0806) | <0.001 | 0.7253 | 0.3816 | +0.3436 (+0.3305 to +0.3576) |
| Main method vs best classical text + tabular model (validation) | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | 0.9016 | 0.8984 | +0.0031 (+0.0003 to +0.0059) | 0.125 | 0.7253 | 0.6878 | +0.0375 (+0.0308 to +0.0445) |
| Best joint fusion vs best late fusion (validation) | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9016 | 0.8977 | +0.0039 (+0.0011 to +0.0066) | 0.113 | 0.7253 | 0.7047 | +0.0206 (+0.0155 to +0.0256) |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.8977 | 0.8426 | +0.0551 (+0.0503 to +0.0601) | <0.001 | 0.7047 | 0.6735 | +0.0312 (+0.0257 to +0.0365) |

## All finished models

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | CatBoost | 1 | 0.8265 ± 0.0081 | 0.8261 (0.8200-0.8322) | 0.3835 ± 0.0157 | 0.4158 ± 0.0245 | 0.4781 ± 0.0731 | 0.3734 ± 0.0219 | 0.8877 ± 0.0093 | 0.9254 ± 0.0161 | 0.8263 ± 0.0087 | - |
| Text | BioClinicalModernBERT | 3 | 0.8446 ± 0.0072 | 0.8426 (0.8361-0.8497) | 0.6758 ± 0.0177 | 0.6999 ± 0.0180 | 0.6167 ± 0.0259 | 0.8118 ± 0.0425 | 0.9555 ± 0.0033 | 0.9866 ± 0.0041 | 0.8466 ± 0.0144 | 592k |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9022 ± 0.0056 | 0.8977 (0.8924-0.9033) | 0.7148 ± 0.0201 | 0.7007 ± 0.0176 | 0.6140 ± 0.0283 | 0.8193 ± 0.0447 | 0.9558 ± 0.0032 | 0.9873 ± 0.0042 | 0.8988 ± 0.0123 | - |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.8938 ± 0.0032 | 0.8935 (0.8879-0.8991) | 0.7055 ± 0.0077 | 0.6772 ± 0.0103 | 0.6035 ± 0.0190 | 0.7725 ± 0.0232 | 0.9516 ± 0.0019 | 0.9836 ± 0.0026 | 0.8902 ± 0.0130 | - |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.8988 ± 0.0032 | 0.8984 (0.8934-0.9040) | 0.6891 ± 0.0038 | 0.6552 ± 0.0081 | 0.6155 ± 0.0277 | 0.7022 ± 0.0244 | 0.9455 ± 0.0014 | 0.9759 ± 0.0035 | 0.8971 ± 0.0130 | - |
| Tab + Text | MM-Trans (early fusion) | 3 | 0.9040 ± 0.0050 | 0.9016 (0.8964-0.9070) | 0.7345 ± 0.0128 | 0.7083 ± 0.0129 | 0.6268 ± 0.0272 | 0.8162 ± 0.0275 | 0.9566 ± 0.0016 | 0.9869 ± 0.0028 | 0.9017 ± 0.0127 | 3.11M |
