# Results (MIMIC-IV, temporal validation)

Temporal split (E7): training and validation rows from the anchor-year groups 2008-2016, test rows from 2017-2019; no patient on both sides. One split, so the pooled AUC is that of the one test set (seeds averaged).

A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one scale (this changes no fold's AUC), averaged over seeds; 95% CI from 2000 patient-level bootstrap resamples of that average. Val AUC: mean ± sd over runs on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: the paired bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. Classical and rule baselines are deterministic and have one seed.

## Table 3. Text encoders, text only

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalLongformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | **BioClinicalModernBERT** | 3 | 0.9408 ± 0.0024 | 0.9408 (0.9323-0.9494) | 0.8550 ± 0.0025 | 0.8149 ± 0.0051 | 0.7762 ± 0.0332 | 0.8597 ± 0.0313 | 0.9471 ± 0.0015 | reference | - |
| Text | ClinicalModernBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| BioClinicalModernBERT | 0.9471 ± 0.0015 | 0.8306 | yes | **yes** |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| MM-Trans (early fusion) | 0.9557 ± 0.0027 | 0.8301 | yes |  |
| Cross-attention fusion (paper) | 0.9546 ± 0.0004 | 0.8318 | yes | **yes** |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9490 ± 0.0017 | 0.8061 | no |  |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9478 ± 0.0005 | 0.8135 | no |  |

Main method: **Cross-attention fusion (paper)**. Not run in this setting, so not compared: Feature concatenation, MedFuse-style fusion (adapted). Reference of this setting: **MM-Trans (early fusion)**, the main method chosen in setting R.

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|---|
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0 | 0.05 | 0.9475 | 0.9320 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 1 | 0.05 | 0.9487 | 0.9375 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 2 | 0.05 | 0.9509 | 0.9377 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0 | 0.05 | 0.9472 | 0.9308 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 1 | 0.05 | 0.9481 | 0.9315 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 2 | 0.00 | 0.9480 | 0.9318 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | SVM (RBF, Nystroem) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Random Forest | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | XGBoost | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | LightGBM | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | CatBoost | 1 | 0.8342 | 0.8342 (0.8224-0.8457) | 0.4766 | 0.4809 | 0.4775 | 0.4844 | 0.8714 | 0.9276 | 0.8321 | - | <0.001 | +0.1046 to +0.1244 |
| Tabular | TabNet | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | TabTransformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | FT-Transformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Strokeformer | 3 | 0.8223 ± 0.0017 | 0.8223 (0.8104-0.8346) | 0.4701 ± 0.0014 | 0.4695 ± 0.0076 | 0.4524 ± 0.0225 | 0.4888 ± 0.0103 | 0.8725 ± 0.0025 | 0.9324 ± 0.0061 | 0.8242 ± 0.0017 | 1.17M | <0.001 | +0.1159 to +0.1365 |
| Availability | Neuro-imaging report present (flag alone) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular + flags | CatBoost + text-availability flags | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | BioClinicalModernBERT | 3 | 0.9408 ± 0.0024 | 0.9408 (0.9323-0.9494) | 0.8550 ± 0.0025 | 0.8149 ± 0.0051 | 0.7762 ± 0.0332 | 0.8597 ± 0.0313 | 0.9561 ± 0.0006 | 0.9817 ± 0.0053 | 0.9471 ± 0.0015 | 592k | 0.002 | +0.0041 to +0.0119 |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9444 | 0.9444 (0.9369-0.9520) | 0.8365 | 0.7717 | 0.7561 | 0.7879 | 0.9442 | 0.9710 | 0.9494 | - | 0.318 | +0.0009 to +0.0077 |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9413 | 0.9413 (0.9336-0.9490) | 0.8275 | 0.7629 | 0.7725 | 0.7535 | 0.9401 | 0.9640 | 0.9520 | - | 0.037 | +0.0033 to +0.0116 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9421 ± 0.0013 | 0.9421 (0.9340-0.9502) | 0.8449 ± 0.0039 | 0.8170 ± 0.0051 | 0.7746 ± 0.0264 | 0.8656 ± 0.0261 | 0.9567 ± 0.0012 | 0.9827 ± 0.0045 | 0.9490 ± 0.0017 | - | 0.006 | +0.0035 to +0.0100 |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9420 ± 0.0024 | 0.9420 (0.9341-0.9502) | 0.8490 ± 0.0064 | 0.8147 ± 0.0068 | 0.7910 ± 0.0103 | 0.8402 ± 0.0214 | 0.9551 ± 0.0023 | 0.9785 ± 0.0036 | 0.9478 ± 0.0005 | - | 0.046 | +0.0034 to +0.0102 |
| Tab + Text | Feature concatenation | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9507 ± 0.0004 | 0.9507 (0.9434-0.9578) | 0.8619 ± 0.0048 | 0.8175 ± 0.0063 | 0.7919 ± 0.0185 | 0.8460 ± 0.0336 | 0.9559 ± 0.0029 | 0.9792 ± 0.0060 | 0.9546 ± 0.0004 | 1.81M | 0.539 | -0.0039 to +0.0002 |
| Tab + Text | MedFuse-style fusion (adapted) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.9488 ± 0.0024 | 0.9488 (0.9410-0.9562) | 0.8563 ± 0.0110 | 0.8212 ± 0.0037 | 0.7776 ± 0.0052 | 0.8701 ± 0.0028 | 0.9578 ± 0.0008 | 0.9834 ± 0.0004 | 0.9557 ± 0.0027 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.9488 | 0.9408 | +0.0081 (+0.0041 to +0.0119) | 0.002 | 0.8563 | 0.8550 | +0.0013 (-0.0058 to +0.0085) |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | CatBoost | 0.9488 | 0.8342 | +0.1146 (+0.1046 to +0.1244) | <0.001 | 0.8563 | 0.4766 | +0.3797 (+0.3530 to +0.4052) |
| Main method vs best classical text + tabular model (validation) | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | 0.9488 | 0.9413 | +0.0075 (+0.0033 to +0.0116) | 0.037 | 0.8563 | 0.8275 | +0.0288 (+0.0196 to +0.0380) |
| Best joint fusion vs best late fusion (validation) | Cross-attention fusion (paper) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9507 | 0.9420 | +0.0086 (+0.0054 to +0.0119) | 0.002 | 0.8619 | 0.8490 | +0.0128 (+0.0059 to +0.0196) |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.9420 | 0.9408 | +0.0013 (-0.0002 to +0.0029) | 1.000 | 0.8490 | 0.8550 | -0.0060 (-0.0121 to +0.0000) |

## All finished models

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | CatBoost | 1 | 0.8342 | 0.8342 (0.8224-0.8457) | 0.4766 | 0.4809 | 0.4775 | 0.4844 | 0.8714 | 0.9276 | 0.8321 | - |
| Tabular | Strokeformer | 3 | 0.8223 ± 0.0017 | 0.8223 (0.8104-0.8346) | 0.4701 ± 0.0014 | 0.4695 ± 0.0076 | 0.4524 ± 0.0225 | 0.4888 ± 0.0103 | 0.8725 ± 0.0025 | 0.9324 ± 0.0061 | 0.8242 ± 0.0017 | 1.17M |
| Text | BioClinicalModernBERT | 3 | 0.9408 ± 0.0024 | 0.9408 (0.9323-0.9494) | 0.8550 ± 0.0025 | 0.8149 ± 0.0051 | 0.7762 ± 0.0332 | 0.8597 ± 0.0313 | 0.9561 ± 0.0006 | 0.9817 ± 0.0053 | 0.9471 ± 0.0015 | 592k |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9421 ± 0.0013 | 0.9421 (0.9340-0.9502) | 0.8449 ± 0.0039 | 0.8170 ± 0.0051 | 0.7746 ± 0.0264 | 0.8656 ± 0.0261 | 0.9567 ± 0.0012 | 0.9827 ± 0.0045 | 0.9490 ± 0.0017 | - |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9420 ± 0.0024 | 0.9420 (0.9341-0.9502) | 0.8490 ± 0.0064 | 0.8147 ± 0.0068 | 0.7910 ± 0.0103 | 0.8402 ± 0.0214 | 0.9551 ± 0.0023 | 0.9785 ± 0.0036 | 0.9478 ± 0.0005 | - |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9444 | 0.9444 (0.9369-0.9520) | 0.8365 | 0.7717 | 0.7561 | 0.7879 | 0.9442 | 0.9710 | 0.9494 | - |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9413 | 0.9413 (0.9336-0.9490) | 0.8275 | 0.7629 | 0.7725 | 0.7535 | 0.9401 | 0.9640 | 0.9520 | - |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9507 ± 0.0004 | 0.9507 (0.9434-0.9578) | 0.8619 ± 0.0048 | 0.8175 ± 0.0063 | 0.7919 ± 0.0185 | 0.8460 ± 0.0336 | 0.9559 ± 0.0029 | 0.9792 ± 0.0060 | 0.9546 ± 0.0004 | 1.81M |
| Tab + Text | MM-Trans (early fusion) | 3 | 0.9488 ± 0.0024 | 0.9488 (0.9410-0.9562) | 0.8563 ± 0.0110 | 0.8212 ± 0.0037 | 0.7776 ± 0.0052 | 0.8701 ± 0.0028 | 0.9578 ± 0.0008 | 0.9834 ± 0.0004 | 0.9557 ± 0.0027 | 3.11M |
