# Results (MIMIC-IV, temporal validation, strict setting at t0 + 24 h)

Only what is known at T0 + h: comorbidities from admissions discharged before this one, measurements and neuro-imaging reports done and stored by T0 + h, no clinical text (it comes from the discharge summary). Same rows, labels and folds as setting R.

Temporal split (E7): training and validation rows from the anchor-year groups 2008-2016, test rows from 2017-2019; no patient on both sides. One split, so the pooled AUC is that of the one test set (seeds averaged).

A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one scale (this changes no fold's AUC), averaged over seeds; 95% CI from 2000 patient-level bootstrap resamples of that average. Val AUC: mean ± sd over runs on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: the paired bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. Classical and rule baselines are deterministic and have one seed.

## Table 3. Text encoders, text only

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalLongformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | **BioClinicalModernBERT** | 3 | 0.8833 ± 0.0006 | 0.8833 (0.8714-0.8952) | 0.7828 ± 0.0044 | 0.7810 ± 0.0063 | 0.7081 ± 0.0154 | 0.8709 ± 0.0117 | 0.9057 ± 0.0021 | reference | - |
| Text | ClinicalModernBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| BioClinicalModernBERT | 0.9057 ± 0.0021 | 0.7783 | yes | **yes** |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| MM-Trans (early fusion) | 0.9270 ± 0.0011 | 0.7916 | yes |  |
| Cross-attention fusion (paper) | 0.9270 ± 0.0015 | 0.7929 | yes | **yes** |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9256 ± 0.0009 | 0.7766 | yes |  |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9255 ± 0.0008 | 0.7771 | yes |  |

Main method: **Cross-attention fusion (paper)**. Not run in this setting, so not compared: Feature concatenation, MedFuse-style fusion (adapted). Reference of this setting: **MM-Trans (early fusion)**, the main method chosen in setting R.

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|---|
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0 | 0.05 | 0.9248 | 0.9189 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 1 | 0.10 | 0.9265 | 0.9228 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 2 | 0.05 | 0.9256 | 0.9205 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0 | 0.10 | 0.9265 | 0.9214 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 1 | 0.10 | 0.9249 | 0.9209 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 2 | 0.10 | 0.9251 | 0.9201 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | SVM (RBF, Nystroem) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Random Forest | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | XGBoost | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | LightGBM | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | CatBoost | 1 | 0.8303 | 0.8303 (0.8185-0.8422) | 0.4701 | 0.4765 | 0.4918 | 0.4621 | 0.8652 | 0.9184 | 0.8330 | - | <0.001 | +0.0761 to +0.0967 |
| Tabular | TabNet | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | TabTransformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | FT-Transformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Strokeformer | 3 | 0.8216 ± 0.0005 | 0.8216 (0.8097-0.8334) | 0.4606 ± 0.0015 | 0.4600 ± 0.0036 | 0.4367 ± 0.0154 | 0.4867 ± 0.0157 | 0.8721 ± 0.0037 | 0.9342 ± 0.0063 | 0.8229 ± 0.0015 | 1.17M | <0.001 | +0.0848 to +0.1058 |
| Availability | Neuro-imaging report present (flag alone) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular + flags | CatBoost + text-availability flags | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | BioClinicalModernBERT | 3 | 0.8833 ± 0.0006 | 0.8833 (0.8714-0.8952) | 0.7828 ± 0.0044 | 0.7810 ± 0.0063 | 0.7081 ± 0.0154 | 0.8709 ± 0.0117 | 0.9505 ± 0.0010 | 0.9850 ± 0.0019 | 0.9057 ± 0.0021 | 592k | <0.001 | +0.0261 to +0.0404 |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9105 | 0.9105 (0.9006-0.9210) | 0.7927 | 0.7529 | 0.6960 | 0.8198 | 0.9430 | 0.9782 | 0.9238 | - | 0.729 | +0.0020 to +0.0103 |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9130 | 0.9130 (0.9033-0.9230) | 0.7787 | 0.7339 | 0.7158 | 0.7529 | 0.9352 | 0.9665 | 0.9305 | - | 0.256 | -0.0015 to +0.0089 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9174 ± 0.0001 | 0.9174 (0.9084-0.9270) | 0.7980 ± 0.0100 | 0.7810 ± 0.0063 | 0.7090 ± 0.0137 | 0.8695 ± 0.0083 | 0.9504 ± 0.0010 | 0.9848 ± 0.0014 | 0.9256 ± 0.0009 | - | 0.976 | -0.0046 to +0.0029 |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9205 ± 0.0009 | 0.9205 (0.9113-0.9297) | 0.7971 ± 0.0077 | 0.7789 ± 0.0055 | 0.7024 ± 0.0068 | 0.8743 ± 0.0099 | 0.9503 ± 0.0013 | 0.9856 ± 0.0013 | 0.9255 ± 0.0008 | - | 0.441 | -0.0083 to +0.0005 |
| Tab + Text | Feature concatenation | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9158 ± 0.0021 | 0.9158 (0.9060-0.9259) | 0.8054 ± 0.0077 | 0.7810 ± 0.0032 | 0.7234 ± 0.0089 | 0.8488 ± 0.0142 | 0.9494 ± 0.0011 | 0.9816 ± 0.0022 | 0.9270 ± 0.0015 | 1.81M | 0.825 | -0.0010 to +0.0026 |
| Tab + Text | MedFuse-style fusion (adapted) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.9166 ± 0.0066 | 0.9166 (0.9072-0.9267) | 0.8088 ± 0.0217 | 0.7791 ± 0.0100 | 0.7261 ± 0.0130 | 0.8418 ± 0.0398 | 0.9486 ± 0.0038 | 0.9803 ± 0.0062 | 0.9270 ± 0.0011 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.9166 | 0.8833 | +0.0334 (+0.0261 to +0.0404) | <0.001 | 0.8088 | 0.7828 | +0.0260 (+0.0175 to +0.0341) |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | CatBoost | 0.9166 | 0.8303 | +0.0863 (+0.0761 to +0.0967) | <0.001 | 0.8088 | 0.4701 | +0.3387 (+0.3115 to +0.3645) |
| Main method vs best classical text + tabular model (validation) | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | 0.9166 | 0.9130 | +0.0036 (-0.0015 to +0.0089) | 0.256 | 0.8088 | 0.7787 | +0.0301 (+0.0203 to +0.0395) |
| Best joint fusion vs best late fusion (validation) | Cross-attention fusion (paper) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9158 | 0.9205 | -0.0047 (-0.0095 to -0.0001) | 0.233 | 0.8054 | 0.7971 | +0.0083 (+0.0013 to +0.0152) |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.9205 | 0.8833 | +0.0373 (+0.0299 to +0.0445) | <0.001 | 0.7971 | 0.7828 | +0.0143 (+0.0038 to +0.0238) |

## All finished models

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | CatBoost | 1 | 0.8303 | 0.8303 (0.8185-0.8422) | 0.4701 | 0.4765 | 0.4918 | 0.4621 | 0.8652 | 0.9184 | 0.8330 | - |
| Tabular | Strokeformer | 3 | 0.8216 ± 0.0005 | 0.8216 (0.8097-0.8334) | 0.4606 ± 0.0015 | 0.4600 ± 0.0036 | 0.4367 ± 0.0154 | 0.4867 ± 0.0157 | 0.8721 ± 0.0037 | 0.9342 ± 0.0063 | 0.8229 ± 0.0015 | 1.17M |
| Text | BioClinicalModernBERT | 3 | 0.8833 ± 0.0006 | 0.8833 (0.8714-0.8952) | 0.7828 ± 0.0044 | 0.7810 ± 0.0063 | 0.7081 ± 0.0154 | 0.8709 ± 0.0117 | 0.9505 ± 0.0010 | 0.9850 ± 0.0019 | 0.9057 ± 0.0021 | 592k |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9174 ± 0.0001 | 0.9174 (0.9084-0.9270) | 0.7980 ± 0.0100 | 0.7810 ± 0.0063 | 0.7090 ± 0.0137 | 0.8695 ± 0.0083 | 0.9504 ± 0.0010 | 0.9848 ± 0.0014 | 0.9256 ± 0.0009 | - |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9205 ± 0.0009 | 0.9205 (0.9113-0.9297) | 0.7971 ± 0.0077 | 0.7789 ± 0.0055 | 0.7024 ± 0.0068 | 0.8743 ± 0.0099 | 0.9503 ± 0.0013 | 0.9856 ± 0.0013 | 0.9255 ± 0.0008 | - |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9105 | 0.9105 (0.9006-0.9210) | 0.7927 | 0.7529 | 0.6960 | 0.8198 | 0.9430 | 0.9782 | 0.9238 | - |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9130 | 0.9130 (0.9033-0.9230) | 0.7787 | 0.7339 | 0.7158 | 0.7529 | 0.9352 | 0.9665 | 0.9305 | - |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9158 ± 0.0021 | 0.9158 (0.9060-0.9259) | 0.8054 ± 0.0077 | 0.7810 ± 0.0032 | 0.7234 ± 0.0089 | 0.8488 ± 0.0142 | 0.9494 ± 0.0011 | 0.9816 ± 0.0022 | 0.9270 ± 0.0015 | 1.81M |
| Tab + Text | MM-Trans (early fusion) | 3 | 0.9166 ± 0.0066 | 0.9166 (0.9072-0.9267) | 0.8088 ± 0.0217 | 0.7791 ± 0.0100 | 0.7261 ± 0.0130 | 0.8418 ± 0.0398 | 0.9486 ± 0.0038 | 0.9803 ± 0.0062 | 0.9270 ± 0.0011 | 3.11M |
