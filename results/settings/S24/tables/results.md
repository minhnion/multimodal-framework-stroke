# Results (MIMIC-IV, strict setting at t0 + 24 h)

Only what is known at T0 + h: comorbidities from admissions discharged before this one, measurements and neuro-imaging reports done and stored by T0 + h, no clinical text (it comes from the discharge summary). Same rows, labels and folds as setting R.

A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one scale (this changes no fold's AUC), averaged over seeds; 95% CI from 2000 patient-level bootstrap resamples of that average. Val AUC: mean ± sd over runs on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: the paired bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. Classical and rule baselines are deterministic and have one seed.

## Table 3. Text encoders, text only

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | TF-IDF + logistic regression | 1 | 0.8912 ± 0.0070 | 0.8905 (0.8842-0.8969) | 0.7509 ± 0.0056 | 0.7427 ± 0.0096 | 0.6931 ± 0.0273 | 0.8018 ± 0.0295 | 0.8877 ± 0.0077 | 0.564 | -0.0033 to +0.0040 |
| Text | ClinicalBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | ClinicalLongformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Text | **BioClinicalModernBERT** | 3 | 0.8918 ± 0.0056 | 0.8909 (0.8849-0.8973) | 0.7678 ± 0.0100 | 0.7666 ± 0.0119 | 0.7032 ± 0.0196 | 0.8435 ± 0.0222 | 0.8910 ± 0.0081 | reference | - |
| Text | ClinicalModernBERT | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| BioClinicalModernBERT | 0.8910 ± 0.0081 | 0.7596 | yes | **yes** |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| Cross-attention fusion (paper) | 0.9257 ± 0.0066 | 0.7940 | yes |  |
| MM-Trans (early fusion) | 0.9257 ± 0.0060 | 0.7942 | yes | **yes** |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9190 ± 0.0072 | 0.7713 | no |  |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9188 ± 0.0068 | 0.7699 | no |  |

Main method: **MM-Trans (early fusion)**. Not run in this setting, so not compared: Feature concatenation, MedFuse-style fusion (adapted).

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|---|
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0 | 0.20, 0.10, 0.10, 0.05, 0.05 | 0.9196 | 0.9145 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 1 | 0.05, 0.05, 0.15, 0.10, 0.10 | 0.9196 | 0.9141 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 2 | 0.20, 0.05, 0.15, 0.20, 0.15 | 0.9172 | 0.9131 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0 | 0.15, 0.15, 0.10, 0.10, 0.05 | 0.9189 | 0.9144 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 1 | 0.05, 0.10, 0.10, 0.10, 0.10 | 0.9197 | 0.9144 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 2 | 0.20, 0.10, 0.10, 0.15, 0.10 | 0.9185 | 0.9141 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | SVM (RBF, Nystroem) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Random Forest | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | XGBoost | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | LightGBM | 1 | 0.8358 ± 0.0104 | 0.8355 (0.8296-0.8413) | 0.4028 ± 0.0224 | 0.4271 ± 0.0253 | 0.5044 ± 0.0862 | 0.3778 ± 0.0307 | 0.8869 ± 0.0133 | 0.9220 ± 0.0216 | 0.8353 ± 0.0045 | - | <0.001 | +0.0838 to +0.0940 |
| Tabular | CatBoost | 1 | 0.8370 ± 0.0094 | 0.8366 (0.8309-0.8425) | 0.4051 ± 0.0191 | 0.4261 ± 0.0187 | 0.5242 ± 0.0975 | 0.3684 ± 0.0334 | 0.8820 ± 0.0159 | 0.9149 ± 0.0260 | 0.8337 ± 0.0055 | - | <0.001 | +0.0829 to +0.0926 |
| Tabular | TabNet | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | TabTransformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | FT-Transformer | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tabular | Strokeformer | 3 | 0.8291 ± 0.0067 | 0.8282 (0.8222-0.8343) | 0.3908 ± 0.0166 | 0.4245 ± 0.0170 | 0.4780 ± 0.0582 | 0.3881 ± 0.0351 | 0.8910 ± 0.0128 | 0.9289 ± 0.0187 | 0.8245 ± 0.0034 | 1.17M | <0.001 | +0.0909 to +0.1012 |
| Availability | Neuro-imaging report present (flag alone) | 1 | 0.8087 ± 0.0029 | 0.8078 (0.8018-0.8138) | 0.2308 ± 0.0024 | 0.3959 ± 0.0028 | 0.8374 ± 0.0063 | 0.2593 ± 0.0021 | 0.7849 ± 0.0025 | 0.7801 ± 0.0030 | 0.8028 ± 0.0076 | - | <0.001 | +0.1116 to +0.1215 |
| Tabular + flags | CatBoost + text-availability flags | 1 | 0.8877 ± 0.0026 | 0.8874 (0.8825-0.8924) | 0.4944 ± 0.0190 | 0.5143 ± 0.0207 | 0.5757 ± 0.0499 | 0.4660 ± 0.0034 | 0.9088 ± 0.0007 | 0.9394 ± 0.0052 | 0.8874 ± 0.0075 | - | <0.001 | +0.0342 to +0.0396 |
| Text | TF-IDF + logistic regression | 1 | 0.8912 ± 0.0070 | 0.8905 (0.8842-0.8969) | 0.7509 ± 0.0056 | 0.7427 ± 0.0096 | 0.6931 ± 0.0273 | 0.8018 ± 0.0295 | 0.9596 ± 0.0015 | 0.9841 ± 0.0034 | 0.8877 ± 0.0077 | - | <0.001 | +0.0290 to +0.0383 |
| Text | BioClinicalModernBERT | 3 | 0.8918 ± 0.0056 | 0.8909 (0.8849-0.8973) | 0.7678 ± 0.0100 | 0.7666 ± 0.0119 | 0.7032 ± 0.0196 | 0.8435 ± 0.0222 | 0.9640 ± 0.0019 | 0.9879 ± 0.0022 | 0.8910 ± 0.0081 | 592k | <0.001 | +0.0292 to +0.0376 |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9207 ± 0.0037 | 0.9204 (0.9153-0.9256) | 0.7759 ± 0.0083 | 0.7396 ± 0.0076 | 0.7011 ± 0.0119 | 0.7828 ± 0.0136 | 0.9584 ± 0.0014 | 0.9821 ± 0.0016 | 0.9169 ± 0.0055 | - | 0.363 | +0.0015 to +0.0061 |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9229 ± 0.0055 | 0.9227 (0.9181-0.9276) | 0.7599 ± 0.0125 | 0.7182 ± 0.0143 | 0.6796 ± 0.0395 | 0.7642 ± 0.0295 | 0.9552 ± 0.0021 | 0.9805 ± 0.0043 | 0.9207 ± 0.0062 | - | 0.444 | -0.0012 to +0.0039 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9231 ± 0.0029 | 0.9209 (0.9161-0.9258) | 0.7787 ± 0.0157 | 0.7678 ± 0.0122 | 0.7081 ± 0.0180 | 0.8393 ± 0.0228 | 0.9640 ± 0.0021 | 0.9875 ± 0.0023 | 0.9188 ± 0.0068 | - | 0.353 | +0.0013 to +0.0053 |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9230 ± 0.0044 | 0.9216 (0.9168-0.9264) | 0.7789 ± 0.0141 | 0.7675 ± 0.0128 | 0.7041 ± 0.0214 | 0.8448 ± 0.0287 | 0.9641 ± 0.0023 | 0.9880 ± 0.0030 | 0.9190 ± 0.0072 | - | 0.909 | +0.0004 to +0.0048 |
| Tab + Text | Feature concatenation | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9269 ± 0.0025 | 0.9259 (0.9212-0.9308) | 0.7951 ± 0.0073 | 0.7707 ± 0.0099 | 0.7022 ± 0.0244 | 0.8556 ± 0.0240 | 0.9649 ± 0.0014 | 0.9890 ± 0.0026 | 0.9257 ± 0.0066 | 1.81M | 0.867 | -0.0029 to -0.0004 |
| Tab + Text | MedFuse-style fusion (adapted) | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.9259 ± 0.0044 | 0.9242 (0.9196-0.9290) | 0.7967 ± 0.0086 | 0.7700 ± 0.0117 | 0.6980 ± 0.0278 | 0.8606 ± 0.0275 | 0.9649 ± 0.0017 | 0.9895 ± 0.0029 | 0.9257 ± 0.0060 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.9242 | 0.8909 | +0.0333 (+0.0292 to +0.0376) | <0.001 | 0.7905 | 0.7672 | +0.0233 (+0.0188 to +0.0278) |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | LightGBM | 0.9242 | 0.8355 | +0.0888 (+0.0838 to +0.0940) | <0.001 | 0.7905 | 0.4004 | +0.3901 (+0.3758 to +0.4030) |
| Main method vs best classical text + tabular model (validation) | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | 0.9242 | 0.9227 | +0.0015 (-0.0012 to +0.0039) | 0.444 | 0.7905 | 0.7588 | +0.0318 (+0.0256 to +0.0375) |
| Best joint fusion vs best late fusion (validation) | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9242 | 0.9216 | +0.0026 (+0.0004 to +0.0048) | 0.909 | 0.7905 | 0.7765 | +0.0141 (+0.0095 to +0.0186) |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.9216 | 0.8909 | +0.0307 (+0.0268 to +0.0348) | <0.001 | 0.7765 | 0.7672 | +0.0093 (+0.0050 to +0.0136) |
| Deep text encoder vs TF-IDF (text only) | BioClinicalModernBERT | TF-IDF + logistic regression | 0.8909 | 0.8905 | +0.0004 (-0.0033 to +0.0040) | 0.564 | 0.7672 | 0.7559 | +0.0114 (+0.0064 to +0.0162) |
| CatBoost with text-availability flags vs CatBoost | CatBoost + text-availability flags | CatBoost | 0.8874 | 0.8366 | +0.0508 (+0.0467 to +0.0548) | <0.001 | 0.4941 | 0.4040 | +0.0901 (+0.0822 to +0.0980) |

## All finished models

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | LightGBM | 1 | 0.8358 ± 0.0104 | 0.8355 (0.8296-0.8413) | 0.4028 ± 0.0224 | 0.4271 ± 0.0253 | 0.5044 ± 0.0862 | 0.3778 ± 0.0307 | 0.8869 ± 0.0133 | 0.9220 ± 0.0216 | 0.8353 ± 0.0045 | - |
| Tabular | CatBoost | 1 | 0.8370 ± 0.0094 | 0.8366 (0.8309-0.8425) | 0.4051 ± 0.0191 | 0.4261 ± 0.0187 | 0.5242 ± 0.0975 | 0.3684 ± 0.0334 | 0.8820 ± 0.0159 | 0.9149 ± 0.0260 | 0.8337 ± 0.0055 | - |
| Tabular | Strokeformer | 3 | 0.8291 ± 0.0067 | 0.8282 (0.8222-0.8343) | 0.3908 ± 0.0166 | 0.4245 ± 0.0170 | 0.4780 ± 0.0582 | 0.3881 ± 0.0351 | 0.8910 ± 0.0128 | 0.9289 ± 0.0187 | 0.8245 ± 0.0034 | 1.17M |
| Text | BioClinicalModernBERT | 3 | 0.8918 ± 0.0056 | 0.8909 (0.8849-0.8973) | 0.7678 ± 0.0100 | 0.7666 ± 0.0119 | 0.7032 ± 0.0196 | 0.8435 ± 0.0222 | 0.9640 ± 0.0019 | 0.9879 ± 0.0022 | 0.8910 ± 0.0081 | 592k |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9231 ± 0.0029 | 0.9209 (0.9161-0.9258) | 0.7787 ± 0.0157 | 0.7678 ± 0.0122 | 0.7081 ± 0.0180 | 0.8393 ± 0.0228 | 0.9640 ± 0.0021 | 0.9875 ± 0.0023 | 0.9188 ± 0.0068 | - |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9230 ± 0.0044 | 0.9216 (0.9168-0.9264) | 0.7789 ± 0.0141 | 0.7675 ± 0.0128 | 0.7041 ± 0.0214 | 0.8448 ± 0.0287 | 0.9641 ± 0.0023 | 0.9880 ± 0.0030 | 0.9190 ± 0.0072 | - |
| Availability | Neuro-imaging report present (flag alone) | 1 | 0.8087 ± 0.0029 | 0.8078 (0.8018-0.8138) | 0.2308 ± 0.0024 | 0.3959 ± 0.0028 | 0.8374 ± 0.0063 | 0.2593 ± 0.0021 | 0.7849 ± 0.0025 | 0.7801 ± 0.0030 | 0.8028 ± 0.0076 | - |
| Tabular + flags | CatBoost + text-availability flags | 1 | 0.8877 ± 0.0026 | 0.8874 (0.8825-0.8924) | 0.4944 ± 0.0190 | 0.5143 ± 0.0207 | 0.5757 ± 0.0499 | 0.4660 ± 0.0034 | 0.9088 ± 0.0007 | 0.9394 ± 0.0052 | 0.8874 ± 0.0075 | - |
| Text | TF-IDF + logistic regression | 1 | 0.8912 ± 0.0070 | 0.8905 (0.8842-0.8969) | 0.7509 ± 0.0056 | 0.7427 ± 0.0096 | 0.6931 ± 0.0273 | 0.8018 ± 0.0295 | 0.9596 ± 0.0015 | 0.9841 ± 0.0034 | 0.8877 ± 0.0077 | - |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9207 ± 0.0037 | 0.9204 (0.9153-0.9256) | 0.7759 ± 0.0083 | 0.7396 ± 0.0076 | 0.7011 ± 0.0119 | 0.7828 ± 0.0136 | 0.9584 ± 0.0014 | 0.9821 ± 0.0016 | 0.9169 ± 0.0055 | - |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9229 ± 0.0055 | 0.9227 (0.9181-0.9276) | 0.7599 ± 0.0125 | 0.7182 ± 0.0143 | 0.6796 ± 0.0395 | 0.7642 ± 0.0295 | 0.9552 ± 0.0021 | 0.9805 ± 0.0043 | 0.9207 ± 0.0062 | - |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9269 ± 0.0025 | 0.9259 (0.9212-0.9308) | 0.7951 ± 0.0073 | 0.7707 ± 0.0099 | 0.7022 ± 0.0244 | 0.8556 ± 0.0240 | 0.9649 ± 0.0014 | 0.9890 ± 0.0026 | 0.9257 ± 0.0066 | 1.81M |
| Tab + Text | MM-Trans (early fusion) | 3 | 0.9259 ± 0.0044 | 0.9242 (0.9196-0.9290) | 0.7967 ± 0.0086 | 0.7700 ± 0.0117 | 0.6980 ± 0.0278 | 0.8606 ± 0.0275 | 0.9649 ± 0.0017 | 0.9895 ± 0.0029 | 0.9257 ± 0.0060 | 3.11M |
