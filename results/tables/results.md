# Results (MIMIC-IV)

A run is one (seed, test fold) pair. Test metrics: mean ± sd over all runs at the F1-optimal threshold of each run's validation rows. Pooled AUC: AUC of each seed's out-of-fold test predictions, each run's scores first recalibrated (Platt) on its own validation rows so that the folds share one scale (this changes no fold's AUC), averaged over seeds; 95% CI from 2000 patient-level bootstrap resamples of that average. Val AUC: mean ± sd over runs on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: the paired bootstrap 95% CI of the AUC difference, the largest DeLong p over seed pairs, and the paired bootstrap 95% CI of the difference in pooled AUPRC (average precision; same resamples, recalibrated scores, seed average). Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen. Classical and rule baselines are deterministic and have one seed.

## Table 1. Cohorts

| Cohort | Admissions | Patients | Stroke | Stroke % | Clinical text % | Radiology text % | Radiology % (stroke) | Radiology % (non-stroke) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MIMIC-IV (development, 5-fold CV) | 65,391 | 50,294 | 5,503 | 8.42 | 98.87 | 27.18 | 83.74 | 21.99 |
| eICU-CRD (external test) | 155,986 | 131,419 | 10,018 | 6.42 | 0.00 | 0.00 | 0.00 | 0.00 |

Tabular features: 31 (23 numeric, 8 categorical).

## Table 3. Text encoders, text only

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | TF-IDF + logistic regression | 1 | 0.9439 ± 0.0043 | 0.9435 (0.9394-0.9474) | 0.8154 ± 0.0077 | 0.7622 ± 0.0106 | 0.7055 ± 0.0338 | 0.8318 ± 0.0385 | 0.9409 ± 0.0045 | 0.351 | -0.0051 to -0.0003 |
| Text | ClinicalBERT | 3 | 0.9373 ± 0.0057 | 0.9360 (0.9321-0.9403) | 0.7913 ± 0.0159 | 0.7566 ± 0.0141 | 0.7138 ± 0.0270 | 0.8064 ± 0.0255 | 0.9344 ± 0.0051 | 0.020 | +0.0027 to +0.0068 |
| Text | ClinicalLongformer | 3 | 0.9431 ± 0.0047 | 0.9415 (0.9375-0.9458) | 0.8255 ± 0.0106 | 0.7925 ± 0.0116 | 0.7421 ± 0.0225 | 0.8513 ± 0.0249 | 0.9424 ± 0.0042 | 0.857 | -0.0029 to +0.0012 |
| Text | **BioClinicalModernBERT** | 3 | 0.9424 ± 0.0058 | 0.9408 (0.9369-0.9450) | 0.8279 ± 0.0152 | 0.7924 ± 0.0166 | 0.7327 ± 0.0238 | 0.8632 ± 0.0174 | 0.9414 ± 0.0061 | reference | - |
| Text | ClinicalModernBERT | 3 | 0.9330 ± 0.0043 | 0.9313 (0.9272-0.9356) | 0.7837 ± 0.0130 | 0.7470 ± 0.0141 | 0.7042 ± 0.0303 | 0.7971 ± 0.0241 | 0.9311 ± 0.0063 | <0.001 | +0.0073 to +0.0116 |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| ClinicalLongformer | 0.9424 ± 0.0042 | 0.8200 | yes |  |
| BioClinicalModernBERT | 0.9414 ± 0.0061 | 0.8288 | yes | **yes** |
| ClinicalBERT | 0.9344 ± 0.0051 | 0.7887 | no |  |
| ClinicalModernBERT | 0.9311 ± 0.0063 | 0.7813 | no |  |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over runs) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| MM-Trans (early fusion) | 0.9502 ± 0.0038 | 0.8351 | yes | **yes** |
| Cross-attention fusion (paper) | 0.9494 ± 0.0038 | 0.8292 | yes |  |
| MedFuse-style fusion (adapted) | 0.9438 ± 0.0043 | 0.7810 | no |  |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9422 ± 0.0059 | 0.8212 | no |  |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9418 ± 0.0062 | 0.8225 | no |  |
| Feature concatenation | 0.9259 ± 0.0059 | 0.7065 | no |  |

Main method: **MM-Trans (early fusion)**.

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Seed | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|---|
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0 | 0.05, 0.00, 0.05, 0.05, 0.05 | 0.9422 | 0.9292 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 1 | 0.05, 0.00, 0.05, 0.00, 0.05 | 0.9421 | 0.9283 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 2 | 0.00, 0.00, 0.05, 0.05, 0.05 | 0.9424 | 0.9278 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0 | 0.00, 0.00, 0.05, 0.05, 0.05 | 0.9419 | 0.9268 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 1 | 0.05, 0.00, 0.00, 0.00, 0.05 | 0.9412 | 0.9254 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 2 | 0.00, 0.00, 0.05, 0.05, 0.05 | 0.9422 | 0.9248 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | 1 | 0.8006 ± 0.0101 | 0.8003 (0.7937-0.8072) | 0.3306 ± 0.0114 | 0.3824 ± 0.0204 | 0.4539 ± 0.0887 | 0.3386 ± 0.0250 | 0.8777 ± 0.0151 | 0.9166 ± 0.0245 | 0.7958 ± 0.0089 | - | <0.001 | +0.1429 to +0.1548 |
| Tabular | SVM (RBF, Nystroem) | 1 | 0.8286 ± 0.0051 | 0.8285 (0.8225-0.8346) | 0.3884 ± 0.0188 | 0.4224 ± 0.0155 | 0.4828 ± 0.0384 | 0.3771 ± 0.0213 | 0.8890 ± 0.0066 | 0.9263 ± 0.0098 | 0.8265 ± 0.0051 | - | <0.001 | +0.1152 to +0.1258 |
| Tabular | Random Forest | 1 | 0.8286 ± 0.0072 | 0.8283 (0.8225-0.8344) | 0.3821 ± 0.0165 | 0.4172 ± 0.0210 | 0.4975 ± 0.0801 | 0.3673 ± 0.0403 | 0.8831 ± 0.0182 | 0.9185 ± 0.0264 | 0.8269 ± 0.0052 | - | <0.001 | +0.1154 to +0.1263 |
| Tabular | XGBoost | 1 | 0.8347 ± 0.0084 | 0.8345 (0.8286-0.8405) | 0.3976 ± 0.0188 | 0.4262 ± 0.0242 | 0.4806 ± 0.0738 | 0.3882 ± 0.0169 | 0.8919 ± 0.0075 | 0.9297 ± 0.0147 | 0.8335 ± 0.0041 | - | <0.001 | +0.1095 to +0.1197 |
| Tabular | LightGBM | 1 | 0.8366 ± 0.0074 | 0.8364 (0.8308-0.8422) | 0.4008 ± 0.0185 | 0.4286 ± 0.0259 | 0.4848 ± 0.0775 | 0.3898 ± 0.0202 | 0.8920 ± 0.0094 | 0.9294 ± 0.0167 | 0.8361 ± 0.0042 | - | <0.001 | +0.1077 to +0.1178 |
| Tabular | CatBoost | 1 | 0.8347 ± 0.0079 | 0.8344 (0.8286-0.8404) | 0.4002 ± 0.0173 | 0.4274 ± 0.0224 | 0.4739 ± 0.0936 | 0.4028 ± 0.0487 | 0.8935 ± 0.0188 | 0.9320 ± 0.0285 | 0.8352 ± 0.0045 | - | <0.001 | +0.1095 to +0.1198 |
| Tabular | TabNet | 3 | 0.8052 ± 0.0102 | 0.8050 (0.7990-0.8114) | 0.3364 ± 0.0156 | 0.3889 ± 0.0211 | 0.4344 ± 0.0578 | 0.3571 ± 0.0268 | 0.8856 ± 0.0102 | 0.9270 ± 0.0156 | 0.8086 ± 0.0094 | - | <0.001 | +0.1387 to +0.1495 |
| Tabular | TabTransformer | 3 | 0.8175 ± 0.0069 | 0.8172 (0.8111-0.8238) | 0.3705 ± 0.0194 | 0.4068 ± 0.0173 | 0.4540 ± 0.0551 | 0.3718 ± 0.0132 | 0.8891 ± 0.0059 | 0.9292 ± 0.0114 | 0.8172 ± 0.0026 | 1.01M | <0.001 | +0.1263 to +0.1375 |
| Tabular | FT-Transformer | 3 | 0.8279 ± 0.0067 | 0.8266 (0.8205-0.8329) | 0.3879 ± 0.0161 | 0.4269 ± 0.0148 | 0.4682 ± 0.0482 | 0.3958 ± 0.0222 | 0.8944 ± 0.0074 | 0.9336 ± 0.0119 | 0.8249 ± 0.0036 | 906k | <0.001 | +0.1172 to +0.1280 |
| Tabular | Strokeformer | 3 | 0.8292 ± 0.0068 | 0.8285 (0.8225-0.8348) | 0.3899 ± 0.0165 | 0.4251 ± 0.0180 | 0.4815 ± 0.0688 | 0.3884 ± 0.0326 | 0.8909 ± 0.0112 | 0.9286 ± 0.0180 | 0.8255 ± 0.0031 | 1.17M | <0.001 | +0.1153 to +0.1258 |
| Availability | Neuro-imaging report present (flag alone) | 1 | 0.8087 ± 0.0029 | 0.8078 (0.8018-0.8138) | 0.2308 ± 0.0024 | 0.3959 ± 0.0028 | 0.8374 ± 0.0063 | 0.2593 ± 0.0021 | 0.7849 ± 0.0025 | 0.7801 ± 0.0030 | 0.8028 ± 0.0076 | - | <0.001 | +0.1361 to +0.1467 |
| Tabular + flags | CatBoost + text-availability flags | 1 | 0.8888 ± 0.0031 | 0.8886 (0.8837-0.8934) | 0.4951 ± 0.0151 | 0.5117 ± 0.0197 | 0.5499 ± 0.0491 | 0.4806 ± 0.0151 | 0.9119 ± 0.0032 | 0.9452 ± 0.0071 | 0.8880 ± 0.0066 | - | <0.001 | +0.0570 to +0.0641 |
| Text | TF-IDF + logistic regression | 1 | 0.9439 ± 0.0043 | 0.9435 (0.9394-0.9474) | 0.8154 ± 0.0077 | 0.7622 ± 0.0106 | 0.7055 ± 0.0338 | 0.8318 ± 0.0385 | 0.9630 ± 0.0021 | 0.9866 ± 0.0042 | 0.9409 ± 0.0045 | - | 0.002 | +0.0030 to +0.0083 |
| Text | BioClinicalModernBERT | 3 | 0.9424 ± 0.0058 | 0.9408 (0.9369-0.9450) | 0.8279 ± 0.0152 | 0.7924 ± 0.0166 | 0.7327 ± 0.0238 | 0.8632 ± 0.0174 | 0.9677 ± 0.0024 | 0.9893 ± 0.0016 | 0.9414 ± 0.0061 | 592k | <0.001 | +0.0062 to +0.0106 |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9483 ± 0.0028 | 0.9480 (0.9443-0.9517) | 0.8173 ± 0.0069 | 0.7619 ± 0.0160 | 0.7089 ± 0.0455 | 0.8274 ± 0.0345 | 0.9628 ± 0.0015 | 0.9862 ± 0.0039 | 0.9466 ± 0.0044 | - | 0.977 | -0.0008 to +0.0033 |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9466 ± 0.0028 | 0.9463 (0.9427-0.9502) | 0.8029 ± 0.0139 | 0.7496 ± 0.0125 | 0.7022 ± 0.0359 | 0.8064 ± 0.0341 | 0.9605 ± 0.0022 | 0.9843 ± 0.0043 | 0.9458 ± 0.0060 | - | 0.209 | +0.0006 to +0.0050 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9434 ± 0.0047 | 0.9423 (0.9385-0.9463) | 0.8235 ± 0.0176 | 0.7917 ± 0.0168 | 0.7320 ± 0.0173 | 0.8626 ± 0.0257 | 0.9676 ± 0.0029 | 0.9892 ± 0.0023 | 0.9422 ± 0.0059 | - | <0.001 | +0.0049 to +0.0088 |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9429 ± 0.0047 | 0.9419 (0.9380-0.9460) | 0.8240 ± 0.0177 | 0.7928 ± 0.0167 | 0.7365 ± 0.0161 | 0.8588 ± 0.0238 | 0.9676 ± 0.0029 | 0.9888 ± 0.0021 | 0.9418 ± 0.0062 | - | 0.001 | +0.0053 to +0.0093 |
| Tab + Text | Feature concatenation | 3 | 0.9272 ± 0.0021 | 0.9266 (0.9226-0.9309) | 0.7062 ± 0.0159 | 0.6721 ± 0.0183 | 0.6561 ± 0.0353 | 0.6919 ± 0.0383 | 0.9461 ± 0.0045 | 0.9727 ± 0.0065 | 0.9259 ± 0.0059 | 1.54M | <0.001 | +0.0201 to +0.0250 |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9499 ± 0.0024 | 0.9491 (0.9457-0.9527) | 0.8321 ± 0.0098 | 0.7961 ± 0.0105 | 0.7473 ± 0.0202 | 0.8527 ± 0.0246 | 0.9678 ± 0.0021 | 0.9880 ± 0.0028 | 0.9494 ± 0.0038 | 1.81M | 0.748 | -0.0012 to +0.0011 |
| Tab + Text | MedFuse-style fusion (adapted) | 3 | 0.9444 ± 0.0021 | 0.9431 (0.9397-0.9471) | 0.7865 ± 0.0145 | 0.7387 ± 0.0107 | 0.7084 ± 0.0277 | 0.7737 ± 0.0300 | 0.9578 ± 0.0023 | 0.9807 ± 0.0039 | 0.9438 ± 0.0043 | 2.20M | <0.001 | +0.0044 to +0.0077 |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.9505 ± 0.0015 | 0.9491 (0.9456-0.9528) | 0.8358 ± 0.0094 | 0.7971 ± 0.0111 | 0.7459 ± 0.0185 | 0.8564 ± 0.0180 | 0.9680 ± 0.0018 | 0.9885 ± 0.0018 | 0.9502 ± 0.0038 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p (max over seed pairs) | AUPRC A | AUPRC B | ΔAUPRC (A − B), 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.9491 | 0.9408 | +0.0083 (+0.0062 to +0.0106) | <0.001 | 0.8274 | 0.8218 | +0.0056 (+0.0019 to +0.0089) |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | CatBoost | 0.9491 | 0.8344 | +0.1147 (+0.1095 to +0.1198) | <0.001 | 0.8274 | 0.3993 | +0.4281 (+0.4142 to +0.4414) |
| Main method vs best classical text + tabular model (validation) | MM-Trans (early fusion) | TF-IDF + tabular, logistic regression | 0.9491 | 0.9480 | +0.0012 (-0.0008 to +0.0033) | 0.977 | 0.8274 | 0.8161 | +0.0113 (+0.0062 to +0.0162) |
| Best joint fusion vs best late fusion (validation) | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9491 | 0.9419 | +0.0072 (+0.0053 to +0.0093) | 0.001 | 0.8274 | 0.8197 | +0.0077 (+0.0040 to +0.0114) |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.9419 | 0.9408 | +0.0011 (+0.0000 to +0.0022) | 0.364 | 0.8197 | 0.8218 | -0.0022 (-0.0042 to -0.0001) |
| Deep text encoder vs TF-IDF (text only) | BioClinicalModernBERT | TF-IDF + logistic regression | 0.9408 | 0.9435 | -0.0027 (-0.0051 to -0.0003) | 0.351 | 0.8218 | 0.8142 | +0.0076 (+0.0025 to +0.0124) |
| CatBoost with text-availability flags vs CatBoost | CatBoost + text-availability flags | CatBoost | 0.8886 | 0.8344 | +0.0542 (+0.0502 to +0.0580) | <0.001 | 0.4942 | 0.3993 | +0.0949 (+0.0869 to +0.1029) |

## Table 5. Text streams (E5)

One stream at a time: the other stream is replaced by its placeholder, as for a row without it. Same encoder, rows, folds and seeds as the models with both streams.

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Text | BioClinicalModernBERT | 3 | 0.9424 ± 0.0058 | 0.9408 (0.9369-0.9450) | 0.8279 ± 0.0152 | 0.7924 ± 0.0166 | 0.7327 ± 0.0238 | 0.8632 ± 0.0174 | 0.9677 ± 0.0024 | 0.9893 ± 0.0016 | 0.9414 ± 0.0061 | 592k | <0.001 | +0.0062 to +0.0106 |
| Text | BioClinicalModernBERT, clinical text only | 3 | 0.9216 ± 0.0037 | 0.9203 (0.9156-0.9250) | 0.7599 ± 0.0148 | 0.7319 ± 0.0143 | 0.6663 ± 0.0281 | 0.8134 ± 0.0241 | 0.9589 ± 0.0021 | 0.9858 ± 0.0026 | 0.9187 ± 0.0051 | 592k | <0.001 | +0.0255 to +0.0323 |
| Text | BioClinicalModernBERT, radiology text only | 3 | 0.8921 ± 0.0061 | 0.8909 (0.8849-0.8974) | 0.7678 ± 0.0093 | 0.7673 ± 0.0122 | 0.6983 ± 0.0217 | 0.8524 ± 0.0180 | 0.9644 ± 0.0017 | 0.9888 ± 0.0018 | 0.8915 ± 0.0081 | 592k | <0.001 | +0.0535 to +0.0630 |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9499 ± 0.0024 | 0.9491 (0.9457-0.9527) | 0.8321 ± 0.0098 | 0.7961 ± 0.0105 | 0.7473 ± 0.0202 | 0.8527 ± 0.0246 | 0.9678 ± 0.0021 | 0.9880 ± 0.0028 | 0.9494 ± 0.0038 | 1.81M | 0.748 | -0.0012 to +0.0011 |
| Tab + Text | Cross-attention fusion (paper), clinical text only | 3 | 0.9327 ± 0.0029 | 0.9321 (0.9280-0.9364) | 0.7748 ± 0.0104 | 0.7368 ± 0.0136 | 0.6807 ± 0.0250 | 0.8044 ± 0.0230 | 0.9591 ± 0.0021 | 0.9847 ± 0.0025 | 0.9323 ± 0.0043 | 1.81M | <0.001 | +0.0144 to +0.0195 |
| Tab + Text | Cross-attention fusion (paper), radiology text only | 3 | 0.9260 ± 0.0024 | 0.9249 (0.9203-0.9297) | 0.7956 ± 0.0092 | 0.7728 ± 0.0114 | 0.6980 ± 0.0236 | 0.8667 ± 0.0198 | 0.9655 ± 0.0014 | 0.9901 ± 0.0019 | 0.9254 ± 0.0067 | 1.81M | <0.001 | +0.0210 to +0.0273 |
| Tab + Text | **MM-Trans (early fusion)** | 3 | 0.9505 ± 0.0015 | 0.9491 (0.9456-0.9528) | 0.8358 ± 0.0094 | 0.7971 ± 0.0111 | 0.7459 ± 0.0185 | 0.8564 ± 0.0180 | 0.9680 ± 0.0018 | 0.9885 ± 0.0018 | 0.9502 ± 0.0038 | 3.11M | reference | - |
| Tab + Text | MM-Trans (early fusion), clinical text only | 3 | 0.9330 ± 0.0031 | 0.9311 (0.9270-0.9353) | 0.7766 ± 0.0090 | 0.7345 ± 0.0118 | 0.6736 ± 0.0241 | 0.8091 ± 0.0260 | 0.9590 ± 0.0019 | 0.9853 ± 0.0027 | 0.9318 ± 0.0040 | 3.11M | <0.001 | +0.0156 to +0.0206 |
| Tab + Text | MM-Trans (early fusion), radiology text only | 3 | 0.9257 ± 0.0028 | 0.9247 (0.9199-0.9293) | 0.7977 ± 0.0071 | 0.7733 ± 0.0101 | 0.6975 ± 0.0187 | 0.8682 ± 0.0169 | 0.9656 ± 0.0014 | 0.9902 ± 0.0016 | 0.9265 ± 0.0056 | 3.11M | <0.001 | +0.0214 to +0.0276 |

| Model | Both vs | AUC both | AUC single | ΔAUC (both − single), 95% CI | DeLong p | ΔAUPRC (both − single), 95% CI |
|---|---|---|---|---|---|---|
| BioClinicalModernBERT | clinical only | 0.9408 | 0.9203 | +0.0205 (+0.0175 to +0.0235) | <0.001 | +0.0667 (+0.0598 to +0.0737) |
| BioClinicalModernBERT | radiology only | 0.9408 | 0.8909 | +0.0499 (+0.0454 to +0.0546) | <0.001 | +0.0527 (+0.0461 to +0.0594) |
| Cross-attention fusion (paper) | clinical only | 0.9491 | 0.9321 | +0.0170 (+0.0144 to +0.0196) | <0.001 | +0.0581 (+0.0516 to +0.0647) |
| Cross-attention fusion (paper) | radiology only | 0.9491 | 0.9249 | +0.0242 (+0.0210 to +0.0272) | <0.001 | +0.0363 (+0.0309 to +0.0419) |
| MM-Trans (early fusion) | clinical only | 0.9491 | 0.9311 | +0.0180 (+0.0156 to +0.0206) | <0.001 | +0.0623 (+0.0561 to +0.0690) |
| MM-Trans (early fusion) | radiology only | 0.9491 | 0.9247 | +0.0244 (+0.0214 to +0.0276) | <0.001 | +0.0357 (+0.0299 to +0.0417) |

## All finished models

| Modality | Model | Seeds | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | 1 | 0.8006 ± 0.0101 | 0.8003 (0.7937-0.8072) | 0.3306 ± 0.0114 | 0.3824 ± 0.0204 | 0.4539 ± 0.0887 | 0.3386 ± 0.0250 | 0.8777 ± 0.0151 | 0.9166 ± 0.0245 | 0.7958 ± 0.0089 | - |
| Tabular | SVM (RBF, Nystroem) | 1 | 0.8286 ± 0.0051 | 0.8285 (0.8225-0.8346) | 0.3884 ± 0.0188 | 0.4224 ± 0.0155 | 0.4828 ± 0.0384 | 0.3771 ± 0.0213 | 0.8890 ± 0.0066 | 0.9263 ± 0.0098 | 0.8265 ± 0.0051 | - |
| Tabular | Random Forest | 1 | 0.8286 ± 0.0072 | 0.8283 (0.8225-0.8344) | 0.3821 ± 0.0165 | 0.4172 ± 0.0210 | 0.4975 ± 0.0801 | 0.3673 ± 0.0403 | 0.8831 ± 0.0182 | 0.9185 ± 0.0264 | 0.8269 ± 0.0052 | - |
| Tabular | XGBoost | 1 | 0.8347 ± 0.0084 | 0.8345 (0.8286-0.8405) | 0.3976 ± 0.0188 | 0.4262 ± 0.0242 | 0.4806 ± 0.0738 | 0.3882 ± 0.0169 | 0.8919 ± 0.0075 | 0.9297 ± 0.0147 | 0.8335 ± 0.0041 | - |
| Tabular | LightGBM | 1 | 0.8366 ± 0.0074 | 0.8364 (0.8308-0.8422) | 0.4008 ± 0.0185 | 0.4286 ± 0.0259 | 0.4848 ± 0.0775 | 0.3898 ± 0.0202 | 0.8920 ± 0.0094 | 0.9294 ± 0.0167 | 0.8361 ± 0.0042 | - |
| Tabular | CatBoost | 1 | 0.8347 ± 0.0079 | 0.8344 (0.8286-0.8404) | 0.4002 ± 0.0173 | 0.4274 ± 0.0224 | 0.4739 ± 0.0936 | 0.4028 ± 0.0487 | 0.8935 ± 0.0188 | 0.9320 ± 0.0285 | 0.8352 ± 0.0045 | - |
| Tabular | TabNet | 3 | 0.8052 ± 0.0102 | 0.8050 (0.7990-0.8114) | 0.3364 ± 0.0156 | 0.3889 ± 0.0211 | 0.4344 ± 0.0578 | 0.3571 ± 0.0268 | 0.8856 ± 0.0102 | 0.9270 ± 0.0156 | 0.8086 ± 0.0094 | - |
| Tabular | TabTransformer | 3 | 0.8175 ± 0.0069 | 0.8172 (0.8111-0.8238) | 0.3705 ± 0.0194 | 0.4068 ± 0.0173 | 0.4540 ± 0.0551 | 0.3718 ± 0.0132 | 0.8891 ± 0.0059 | 0.9292 ± 0.0114 | 0.8172 ± 0.0026 | 1.01M |
| Tabular | FT-Transformer | 3 | 0.8279 ± 0.0067 | 0.8266 (0.8205-0.8329) | 0.3879 ± 0.0161 | 0.4269 ± 0.0148 | 0.4682 ± 0.0482 | 0.3958 ± 0.0222 | 0.8944 ± 0.0074 | 0.9336 ± 0.0119 | 0.8249 ± 0.0036 | 906k |
| Tabular | Strokeformer | 3 | 0.8292 ± 0.0068 | 0.8285 (0.8225-0.8348) | 0.3899 ± 0.0165 | 0.4251 ± 0.0180 | 0.4815 ± 0.0688 | 0.3884 ± 0.0326 | 0.8909 ± 0.0112 | 0.9286 ± 0.0180 | 0.8255 ± 0.0031 | 1.17M |
| Text | ClinicalBERT | 3 | 0.9373 ± 0.0057 | 0.9360 (0.9321-0.9403) | 0.7913 ± 0.0159 | 0.7566 ± 0.0141 | 0.7138 ± 0.0270 | 0.8064 ± 0.0255 | 0.9614 ± 0.0023 | 0.9841 ± 0.0030 | 0.9344 ± 0.0051 | 592k |
| Text | ClinicalLongformer | 3 | 0.9431 ± 0.0047 | 0.9415 (0.9375-0.9458) | 0.8255 ± 0.0106 | 0.7925 ± 0.0116 | 0.7421 ± 0.0225 | 0.8513 ± 0.0249 | 0.9673 ± 0.0020 | 0.9880 ± 0.0026 | 0.9424 ± 0.0042 | 592k |
| Text | BioClinicalModernBERT | 3 | 0.9424 ± 0.0058 | 0.9408 (0.9369-0.9450) | 0.8279 ± 0.0152 | 0.7924 ± 0.0166 | 0.7327 ± 0.0238 | 0.8632 ± 0.0174 | 0.9677 ± 0.0024 | 0.9893 ± 0.0016 | 0.9414 ± 0.0061 | 592k |
| Text | ClinicalModernBERT | 3 | 0.9330 ± 0.0043 | 0.9313 (0.9272-0.9356) | 0.7837 ± 0.0130 | 0.7470 ± 0.0141 | 0.7042 ± 0.0303 | 0.7971 ± 0.0241 | 0.9599 ± 0.0020 | 0.9834 ± 0.0029 | 0.9311 ± 0.0063 | 592k |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 3 | 0.9434 ± 0.0047 | 0.9423 (0.9385-0.9463) | 0.8235 ± 0.0176 | 0.7917 ± 0.0168 | 0.7320 ± 0.0173 | 0.8626 ± 0.0257 | 0.9676 ± 0.0029 | 0.9892 ± 0.0023 | 0.9422 ± 0.0059 | - |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 3 | 0.9429 ± 0.0047 | 0.9419 (0.9380-0.9460) | 0.8240 ± 0.0177 | 0.7928 ± 0.0167 | 0.7365 ± 0.0161 | 0.8588 ± 0.0238 | 0.9676 ± 0.0029 | 0.9888 ± 0.0021 | 0.9418 ± 0.0062 | - |
| Availability | Neuro-imaging report present (flag alone) | 1 | 0.8087 ± 0.0029 | 0.8078 (0.8018-0.8138) | 0.2308 ± 0.0024 | 0.3959 ± 0.0028 | 0.8374 ± 0.0063 | 0.2593 ± 0.0021 | 0.7849 ± 0.0025 | 0.7801 ± 0.0030 | 0.8028 ± 0.0076 | - |
| Tabular + flags | CatBoost + text-availability flags | 1 | 0.8888 ± 0.0031 | 0.8886 (0.8837-0.8934) | 0.4951 ± 0.0151 | 0.5117 ± 0.0197 | 0.5499 ± 0.0491 | 0.4806 ± 0.0151 | 0.9119 ± 0.0032 | 0.9452 ± 0.0071 | 0.8880 ± 0.0066 | - |
| Text | TF-IDF + logistic regression | 1 | 0.9439 ± 0.0043 | 0.9435 (0.9394-0.9474) | 0.8154 ± 0.0077 | 0.7622 ± 0.0106 | 0.7055 ± 0.0338 | 0.8318 ± 0.0385 | 0.9630 ± 0.0021 | 0.9866 ± 0.0042 | 0.9409 ± 0.0045 | - |
| Tab + Text | TF-IDF + tabular, logistic regression | 1 | 0.9483 ± 0.0028 | 0.9480 (0.9443-0.9517) | 0.8173 ± 0.0069 | 0.7619 ± 0.0160 | 0.7089 ± 0.0455 | 0.8274 ± 0.0345 | 0.9628 ± 0.0015 | 0.9862 ± 0.0039 | 0.9466 ± 0.0044 | - |
| Tab + Text | CatBoost, tabular + TF-IDF SVD | 1 | 0.9466 ± 0.0028 | 0.9463 (0.9427-0.9502) | 0.8029 ± 0.0139 | 0.7496 ± 0.0125 | 0.7022 ± 0.0359 | 0.8064 ± 0.0341 | 0.9605 ± 0.0022 | 0.9843 ± 0.0043 | 0.9458 ± 0.0060 | - |
| Tab + Text | Feature concatenation | 3 | 0.9272 ± 0.0021 | 0.9266 (0.9226-0.9309) | 0.7062 ± 0.0159 | 0.6721 ± 0.0183 | 0.6561 ± 0.0353 | 0.6919 ± 0.0383 | 0.9461 ± 0.0045 | 0.9727 ± 0.0065 | 0.9259 ± 0.0059 | 1.54M |
| Tab + Text | Cross-attention fusion (paper) | 3 | 0.9499 ± 0.0024 | 0.9491 (0.9457-0.9527) | 0.8321 ± 0.0098 | 0.7961 ± 0.0105 | 0.7473 ± 0.0202 | 0.8527 ± 0.0246 | 0.9678 ± 0.0021 | 0.9880 ± 0.0028 | 0.9494 ± 0.0038 | 1.81M |
| Tab + Text | MedFuse-style fusion (adapted) | 3 | 0.9444 ± 0.0021 | 0.9431 (0.9397-0.9471) | 0.7865 ± 0.0145 | 0.7387 ± 0.0107 | 0.7084 ± 0.0277 | 0.7737 ± 0.0300 | 0.9578 ± 0.0023 | 0.9807 ± 0.0039 | 0.9438 ± 0.0043 | 2.20M |
| Tab + Text | MM-Trans (early fusion) | 3 | 0.9505 ± 0.0015 | 0.9491 (0.9456-0.9528) | 0.8358 ± 0.0094 | 0.7971 ± 0.0111 | 0.7459 ± 0.0185 | 0.8564 ± 0.0180 | 0.9680 ± 0.0018 | 0.9885 ± 0.0018 | 0.9502 ± 0.0038 | 3.11M |
| Text | BioClinicalModernBERT, clinical text only | 3 | 0.9216 ± 0.0037 | 0.9203 (0.9156-0.9250) | 0.7599 ± 0.0148 | 0.7319 ± 0.0143 | 0.6663 ± 0.0281 | 0.8134 ± 0.0241 | 0.9589 ± 0.0021 | 0.9858 ± 0.0026 | 0.9187 ± 0.0051 | 592k |
| Text | BioClinicalModernBERT, radiology text only | 3 | 0.8921 ± 0.0061 | 0.8909 (0.8849-0.8974) | 0.7678 ± 0.0093 | 0.7673 ± 0.0122 | 0.6983 ± 0.0217 | 0.8524 ± 0.0180 | 0.9644 ± 0.0017 | 0.9888 ± 0.0018 | 0.8915 ± 0.0081 | 592k |
| Tab + Text | Cross-attention fusion (paper), clinical text only | 3 | 0.9327 ± 0.0029 | 0.9321 (0.9280-0.9364) | 0.7748 ± 0.0104 | 0.7368 ± 0.0136 | 0.6807 ± 0.0250 | 0.8044 ± 0.0230 | 0.9591 ± 0.0021 | 0.9847 ± 0.0025 | 0.9323 ± 0.0043 | 1.81M |
| Tab + Text | Cross-attention fusion (paper), radiology text only | 3 | 0.9260 ± 0.0024 | 0.9249 (0.9203-0.9297) | 0.7956 ± 0.0092 | 0.7728 ± 0.0114 | 0.6980 ± 0.0236 | 0.8667 ± 0.0198 | 0.9655 ± 0.0014 | 0.9901 ± 0.0019 | 0.9254 ± 0.0067 | 1.81M |
| Tab + Text | MM-Trans (early fusion), clinical text only | 3 | 0.9330 ± 0.0031 | 0.9311 (0.9270-0.9353) | 0.7766 ± 0.0090 | 0.7345 ± 0.0118 | 0.6736 ± 0.0241 | 0.8091 ± 0.0260 | 0.9590 ± 0.0019 | 0.9853 ± 0.0027 | 0.9318 ± 0.0040 | 3.11M |
| Tab + Text | MM-Trans (early fusion), radiology text only | 3 | 0.9257 ± 0.0028 | 0.9247 (0.9199-0.9293) | 0.7977 ± 0.0071 | 0.7733 ± 0.0101 | 0.6975 ± 0.0187 | 0.8682 ± 0.0169 | 0.9656 ± 0.0014 | 0.9902 ± 0.0016 | 0.9265 ± 0.0056 | 3.11M |
