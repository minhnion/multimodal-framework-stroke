# Results (MIMIC-IV, strict setting at t0 + 6 h)

Only what is known at T0 + h: comorbidities from admissions discharged before this one, measurements and neuro-imaging reports done and stored by T0 + h, no clinical text (it comes from the discharge summary). Same rows, labels and folds as setting R.

A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one scale (this changes no fold's AUC), averaged over seeds; 95% CI from 2000 patient-level bootstrap resamples of that average. Val AUC: mean ± sd over runs on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: the paired bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. Classical and rule baselines are deterministic and have one seed.

## Table 3. Text encoders, text only

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalLongformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | **BioClinicalModernBERT** | 3 | 0.8119 ± 0.0081 | 0.8091 (0.8016-0.8169) | 0.6162 ± 0.0173 | 0.6582 ± 0.0200 | 0.5574 ± 0.0279 | 0.8068 ± 0.0395 | 0.8146 ± 0.0117 | reference | - |
| Text | ClinicalModernBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| BioClinicalModernBERT | 0.8146 ± 0.0117 | 0.6117 | yes | **yes** |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.8834 ± 0.0137 | 0.6677 | yes |  |
| MM-Trans (early fusion) | 0.8817 ± 0.0152 | 0.6853 | yes | **yes** |

Main method: **MM-Trans (early fusion)**. Not run in this setting, so not compared: Late fusion (Strokeformer + BioClinicalModernBERT), Feature concatenation, Cross-attention fusion (paper), MedFuse-style fusion (adapted).

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|---|
| Late fusion (CatBoost + BioClinicalModernBERT) | 0 | 0.30, 0.40, 0.15, 0.10, 0.25 | 0.8837 | 0.8813 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 1 | 0.40, 0.25, 0.15, 0.10, 0.10 | 0.8833 | 0.8814 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 2 | 0.05, 0.20, 0.20, 0.05, 0.15 | 0.8833 | 0.8783 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | SVM (RBF, Nystroem) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Random Forest | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | XGBoost | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | LightGBM | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | CatBoost | 1 | 0.8184 ± 0.0070 | 0.8181 (0.8118-0.8243) | 0.3708 ± 0.0232 | 0.4051 ± 0.0154 | 0.4856 ± 0.0751 | 0.3539 ± 0.0326 | 0.8801 ± 0.0175 | 0.9164 ± 0.0255 | 0.8186 ± 0.0133 | - | <0.001 | +0.0618 to +0.0714 |
| Tabular | TabNet | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | TabTransformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | FT-Transformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Strokeformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Availability | Neuro-imaging report present (flag alone) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular + flags | CatBoost + text-availability flags | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | TF-IDF + logistic regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | BioClinicalModernBERT | 3 | 0.8119 ± 0.0081 | 0.8091 (0.8016-0.8169) | 0.6162 ± 0.0173 | 0.6582 ± 0.0200 | 0.5574 ± 0.0279 | 0.8068 ± 0.0395 | 0.9513 ± 0.0033 | 0.9875 ± 0.0039 | 0.8146 ± 0.0117 | 592k | <0.001 | +0.0696 to +0.0817 |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.8744 ± 0.0041 | 0.8739 (0.8678-0.8802) | 0.6637 ± 0.0100 | 0.6343 ± 0.0119 | 0.5674 ± 0.0366 | 0.7246 ± 0.0484 | 0.9450 ± 0.0031 | 0.9797 ± 0.0062 | 0.8687 ± 0.0160 | - | <0.001 | +0.0077 to +0.0136 |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.8852 ± 0.0063 | 0.8847 (0.8789-0.8905) | 0.6546 ± 0.0130 | 0.6251 ± 0.0154 | 0.5637 ± 0.0239 | 0.7026 ± 0.0236 | 0.9431 ± 0.0023 | 0.9780 ± 0.0027 | 0.8819 ± 0.0142 | - | 0.953 | -0.0029 to +0.0027 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.8887 ± 0.0058 | 0.8812 (0.8756-0.8870) | 0.6747 ± 0.0233 | 0.6598 ± 0.0175 | 0.5605 ± 0.0262 | 0.8049 ± 0.0380 | 0.9514 ± 0.0029 | 0.9873 ± 0.0036 | 0.8834 ± 0.0137 | - | 0.717 | +0.0010 to +0.0059 |
| Tab + Text | Feature concatenation | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Cross-attention fusion (paper) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | MedFuse-style fusion (adapted) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.8865 ± 0.0054 | 0.8846 (0.8791-0.8904) | 0.6970 ± 0.0144 | 0.6673 ± 0.0155 | 0.5748 ± 0.0357 | 0.8001 ± 0.0384 | 0.9518 ± 0.0019 | 0.9865 ± 0.0040 | 0.8817 ± 0.0152 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.8846 | 0.8091 | +0.0756 (+0.0696 to +0.0817) | <0.001 | 0.6919 | 0.6188 | +0.0732 (+0.0666 to +0.0798) |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | CatBoost | 0.8846 | 0.8181 | +0.0665 (+0.0618 to +0.0714) | <0.001 | 0.6919 | 0.3681 | +0.3239 (+0.3099 to +0.3371) |
| Main method vs best classical text + tabular model (validation) | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | 0.8846 | 0.8847 | -0.0001 (-0.0029 to +0.0027) | 0.953 | 0.6919 | 0.6530 | +0.0389 (+0.0324 to +0.0458) |
| Best joint fusion vs best late fusion (validation) | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.8846 | 0.8812 | +0.0034 (+0.0010 to +0.0059) | 0.717 | 0.6919 | 0.6630 | +0.0290 (+0.0236 to +0.0345) |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.8812 | 0.8091 | +0.0721 (+0.0665 to +0.0778) | <0.001 | 0.6630 | 0.6188 | +0.0442 (+0.0386 to +0.0497) |

## All finished models

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | CatBoost | 1 | 0.8184 ± 0.0070 | 0.8181 (0.8118-0.8243) | 0.3708 ± 0.0232 | 0.4051 ± 0.0154 | 0.4856 ± 0.0751 | 0.3539 ± 0.0326 | 0.8801 ± 0.0175 | 0.9164 ± 0.0255 | 0.8186 ± 0.0133 | - |
| Text | BioClinicalModernBERT | 3 | 0.8119 ± 0.0081 | 0.8091 (0.8016-0.8169) | 0.6162 ± 0.0173 | 0.6582 ± 0.0200 | 0.5574 ± 0.0279 | 0.8068 ± 0.0395 | 0.9513 ± 0.0033 | 0.9875 ± 0.0039 | 0.8146 ± 0.0117 | 592k |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.8887 ± 0.0058 | 0.8812 (0.8756-0.8870) | 0.6747 ± 0.0233 | 0.6598 ± 0.0175 | 0.5605 ± 0.0262 | 0.8049 ± 0.0380 | 0.9514 ± 0.0029 | 0.9873 ± 0.0036 | 0.8834 ± 0.0137 | - |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.8744 ± 0.0041 | 0.8739 (0.8678-0.8802) | 0.6637 ± 0.0100 | 0.6343 ± 0.0119 | 0.5674 ± 0.0366 | 0.7246 ± 0.0484 | 0.9450 ± 0.0031 | 0.9797 ± 0.0062 | 0.8687 ± 0.0160 | - |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.8852 ± 0.0063 | 0.8847 (0.8789-0.8905) | 0.6546 ± 0.0130 | 0.6251 ± 0.0154 | 0.5637 ± 0.0239 | 0.7026 ± 0.0236 | 0.9431 ± 0.0023 | 0.9780 ± 0.0027 | 0.8819 ± 0.0142 | - |
| Tab + Text | MM-Trans (early fusion) | 3 | 0.8865 ± 0.0054 | 0.8846 (0.8791-0.8904) | 0.6970 ± 0.0144 | 0.6673 ± 0.0155 | 0.5748 ± 0.0357 | 0.8001 ± 0.0384 | 0.9518 ± 0.0019 | 0.9865 ± 0.0040 | 0.8817 ± 0.0152 | 3.11M |
