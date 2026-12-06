# Results (MIMIC-IV)

Test metrics: mean ± sd over the 5 test folds at the F1-optimal threshold of each fold's validation rows. Pooled AUC: all out-of-fold test predictions together, 95% CI from 2000 patient-level bootstrap resamples. Val AUC: mean ± sd over folds on the validation rows, the only basis of model selection (ties within 0.002 broken by validation AUPRC). Comparisons on the pooled test predictions: DeLong p and the paired bootstrap 95% CI of the AUC difference. Text encoders are frozen; the Strokeformer is the official model and checkpoint with its pre-trained blocks frozen.

## Table 1. Cohorts

| Cohort | Admissions | Patients | Stroke | Stroke % | Clinical text % | Radiology text % | Radiology % (stroke) | Radiology % (non-stroke) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MIMIC-IV (development, 5-fold CV) | 65,391 | 50,294 | 5,503 | 8.42 | 98.87 | 27.18 | 83.74 | 21.99 |
| eICU-CRD (external test) | 155,986 | 131,419 | 10,018 | 6.42 | 0.00 | 0.00 | 0.00 | 0.00 |

Tabular features: 31 (23 numeric, 8 categorical).

## Table 3. Text encoders, text only

| Modality | Model | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Val AUC | DeLong p vs BioClinicalModernBERT | ΔAUC (BioClinicalModernBERT − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Text | ClinicalBERT | 0.9371 ± 0.0068 | 0.9357 (0.9317-0.9399) | 0.7916 ± 0.0177 | 0.7590 ± 0.0161 | 0.7138 ± 0.0203 | 0.8108 ± 0.0244 | 0.9345 ± 0.0054 | 0.329 | -0.0014 to +0.0039 |
| Text | ClinicalLongformer | 0.9428 ± 0.0054 | 0.9374 (0.9330-0.9419) | 0.8258 ± 0.0101 | 0.7944 ± 0.0131 | 0.7469 ± 0.0280 | 0.8498 ± 0.0269 | 0.9425 ± 0.0040 | 0.728 | -0.0025 to +0.0017 |
| Text | **BioClinicalModernBERT** | 0.9423 ± 0.0052 | 0.9370 (0.9327-0.9414) | 0.8289 ± 0.0133 | 0.7960 ± 0.0123 | 0.7409 ± 0.0183 | 0.8604 ± 0.0168 | 0.9414 ± 0.0058 | reference | - |
| Text | ClinicalModernBERT | 0.9324 ± 0.0053 | 0.9249 (0.9204-0.9297) | 0.7816 ± 0.0101 | 0.7463 ± 0.0155 | 0.6940 ± 0.0243 | 0.8082 ± 0.0272 | 0.9311 ± 0.0069 | <0.001 | +0.0097 to +0.0148 |

Encoder choice on validation:

| Candidate | Val AUC (mean ± sd over folds) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| ClinicalLongformer | 0.9425 ± 0.0040 | 0.8215 | yes |  |
| BioClinicalModernBERT | 0.9414 ± 0.0058 | 0.8307 | yes | **yes** |
| ClinicalBERT | 0.9345 ± 0.0054 | 0.7897 | no |  |
| ClinicalModernBERT | 0.9311 ± 0.0069 | 0.7815 | no |  |

## Model selection: main fusion method (validation only)

| Candidate | Val AUC (mean ± sd over folds) | Val AUPRC | Within tie of best | Chosen |
|---|---|---|---|---|
| MM-Trans (early fusion) | 0.9506 ± 0.0046 | 0.8382 | yes | **yes** |
| Cross-attention fusion (paper) | 0.9491 ± 0.0051 | 0.8294 | yes |  |
| MedFuse-style fusion (adapted) | 0.9440 ± 0.0052 | 0.7830 | no |  |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9422 ± 0.0060 | 0.8216 | no |  |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9419 ± 0.0060 | 0.8227 | no |  |
| Feature concatenation | 0.9251 ± 0.0063 | 0.7062 | no |  |

Main method: **MM-Trans (early fusion)**.

Late fusion weights (chosen per fold on validation AUC):

| Late fusion | Tabular weight per fold | Val AUC at chosen weight | Val AUC of the plain average |
|---|---|---|---|
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.05, 0.00, 0.05, 0.05, 0.05 | 0.9422 | 0.9292 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.00, 0.00, 0.05, 0.05, 0.05 | 0.9419 | 0.9268 |

## Table 2. Unimodal and multimodal models (text: BioClinicalModernBERT)

| Modality | Model | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params | DeLong p vs MM-Trans (early fusion) | ΔAUC (MM-Trans (early fusion) − row), 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | 0.8006 ± 0.0101 | 0.8005 (0.7940-0.8073) | 0.3306 ± 0.0114 | 0.3824 ± 0.0204 | 0.4539 ± 0.0887 | 0.3386 ± 0.0250 | 0.8777 ± 0.0151 | 0.9166 ± 0.0245 | 0.7958 ± 0.0089 | - | <0.001 | +0.1422 to +0.1545 |
| Tabular | SVM (RBF, Nystroem) | 0.8286 ± 0.0051 | 0.8285 (0.8226-0.8345) | 0.3884 ± 0.0188 | 0.4224 ± 0.0155 | 0.4828 ± 0.0384 | 0.3771 ± 0.0213 | 0.8890 ± 0.0066 | 0.9263 ± 0.0098 | 0.8265 ± 0.0051 | - | <0.001 | +0.1150 to +0.1259 |
| Tabular | Random Forest | 0.8286 ± 0.0072 | 0.8125 (0.8064-0.8189) | 0.3821 ± 0.0165 | 0.4172 ± 0.0210 | 0.4975 ± 0.0801 | 0.3673 ± 0.0403 | 0.8831 ± 0.0182 | 0.9185 ± 0.0264 | 0.8269 ± 0.0052 | - | <0.001 | +0.1308 to +0.1421 |
| Tabular | XGBoost | 0.8347 ± 0.0084 | 0.8346 (0.8287-0.8405) | 0.3976 ± 0.0188 | 0.4262 ± 0.0242 | 0.4806 ± 0.0738 | 0.3882 ± 0.0169 | 0.8919 ± 0.0075 | 0.9297 ± 0.0147 | 0.8335 ± 0.0041 | - | <0.001 | +0.1090 to +0.1196 |
| Tabular | LightGBM | 0.8366 ± 0.0074 | 0.8365 (0.8307-0.8423) | 0.4008 ± 0.0185 | 0.4286 ± 0.0259 | 0.4848 ± 0.0775 | 0.3898 ± 0.0202 | 0.8920 ± 0.0094 | 0.9294 ± 0.0167 | 0.8361 ± 0.0042 | - | <0.001 | +0.1072 to +0.1178 |
| Tabular | CatBoost | 0.8347 ± 0.0079 | 0.8344 (0.8285-0.8403) | 0.4002 ± 0.0173 | 0.4274 ± 0.0224 | 0.4739 ± 0.0936 | 0.4028 ± 0.0487 | 0.8935 ± 0.0188 | 0.9320 ± 0.0285 | 0.8352 ± 0.0045 | - | <0.001 | +0.1092 to +0.1198 |
| Tabular | TabNet | 0.8115 ± 0.0100 | 0.8112 (0.8051-0.8175) | 0.3441 ± 0.0137 | 0.3981 ± 0.0238 | 0.4394 ± 0.0673 | 0.3695 ± 0.0198 | 0.8890 ± 0.0087 | 0.9303 ± 0.0153 | 0.8146 ± 0.0073 | - | <0.001 | +0.1319 to +0.1437 |
| Tabular | TabTransformer | 0.8184 ± 0.0066 | 0.8176 (0.8115-0.8241) | 0.3710 ± 0.0196 | 0.4086 ± 0.0178 | 0.4614 ± 0.0602 | 0.3695 ± 0.0096 | 0.8881 ± 0.0058 | 0.9274 ± 0.0120 | 0.8176 ± 0.0024 | 1.01M | <0.001 | +0.1256 to +0.1373 |
| Tabular | FT-Transformer | 0.8278 ± 0.0057 | 0.8223 (0.8160-0.8288) | 0.3888 ± 0.0178 | 0.4261 ± 0.0133 | 0.4576 ± 0.0401 | 0.4013 ± 0.0237 | 0.8964 ± 0.0067 | 0.9367 ± 0.0103 | 0.8252 ± 0.0042 | 906k | <0.001 | +0.1209 to +0.1325 |
| Tabular | Strokeformer | 0.8281 ± 0.0070 | 0.8274 (0.8213-0.8338) | 0.3917 ± 0.0162 | 0.4264 ± 0.0170 | 0.4999 ± 0.0653 | 0.3768 ± 0.0312 | 0.8870 ± 0.0124 | 0.9226 ± 0.0189 | 0.8251 ± 0.0019 | 1.17M | <0.001 | +0.1160 to +0.1272 |
| Text | BioClinicalModernBERT | 0.9423 ± 0.0052 | 0.9370 (0.9327-0.9414) | 0.8289 ± 0.0133 | 0.7960 ± 0.0123 | 0.7409 ± 0.0183 | 0.8604 ± 0.0168 | 0.9680 ± 0.0020 | 0.9889 ± 0.0017 | 0.9414 ± 0.0058 | 592k | <0.001 | +0.0085 to +0.0153 |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9436 ± 0.0044 | 0.9381 (0.9337-0.9425) | 0.8246 ± 0.0185 | 0.7951 ± 0.0115 | 0.7334 ± 0.0152 | 0.8687 ± 0.0258 | 0.9682 ± 0.0022 | 0.9897 ± 0.0025 | 0.9422 ± 0.0060 | - | <0.001 | +0.0075 to +0.0141 |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9425 ± 0.0050 | 0.9370 (0.9326-0.9415) | 0.8244 ± 0.0177 | 0.7971 ± 0.0124 | 0.7436 ± 0.0133 | 0.8589 ± 0.0163 | 0.9681 ± 0.0022 | 0.9888 ± 0.0015 | 0.9419 ± 0.0060 | - | <0.001 | +0.0087 to +0.0156 |
| Tab + Text | Feature concatenation | 0.9277 ± 0.0022 | 0.9274 (0.9233-0.9315) | 0.7067 ± 0.0165 | 0.6702 ± 0.0229 | 0.6606 ± 0.0449 | 0.6855 ± 0.0573 | 0.9451 ± 0.0069 | 0.9713 ± 0.0102 | 0.9251 ± 0.0063 | 1.54M | <0.001 | +0.0186 to +0.0245 |
| Tab + Text | Cross-attention fusion (paper) | 0.9499 ± 0.0031 | 0.9461 (0.9423-0.9501) | 0.8301 ± 0.0116 | 0.7931 ± 0.0116 | 0.7592 ± 0.0200 | 0.8313 ± 0.0324 | 0.9666 ± 0.0027 | 0.9857 ± 0.0038 | 0.9491 ± 0.0051 | 1.81M | 0.010 | +0.0007 to +0.0049 |
| Tab + Text | MedFuse-style fusion (adapted) | 0.9443 ± 0.0025 | 0.9428 (0.9394-0.9467) | 0.7862 ± 0.0150 | 0.7396 ± 0.0131 | 0.7100 ± 0.0253 | 0.7735 ± 0.0355 | 0.9579 ± 0.0031 | 0.9807 ± 0.0044 | 0.9440 ± 0.0052 | 2.20M | <0.001 | +0.0038 to +0.0084 |
| Tab + Text | **MM-Trans (early fusion)** | 0.9513 ± 0.0004 | 0.9489 (0.9452-0.9529) | 0.8360 ± 0.0060 | 0.7985 ± 0.0090 | 0.7481 ± 0.0224 | 0.8574 ± 0.0284 | 0.9682 ± 0.0018 | 0.9884 ± 0.0030 | 0.9506 ± 0.0046 | 3.11M | reference | - |

### Key comparisons (pooled test)

| Question | A | B | AUC A | AUC B | ΔAUC (A − B), 95% CI | DeLong p |
|---|---|---|---|---|---|---|
| Main method vs text only | MM-Trans (early fusion) | BioClinicalModernBERT | 0.9489 | 0.9370 | +0.0119 (+0.0085 to +0.0153) | <0.001 |
| Main method vs best tabular model (validation) | MM-Trans (early fusion) | CatBoost | 0.9489 | 0.8344 | +0.1145 (+0.1092 to +0.1198) | <0.001 |
| Best joint fusion vs best late fusion (validation) | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9489 | 0.9370 | +0.0120 (+0.0087 to +0.0156) | <0.001 |
| Best late fusion vs text only | Late fusion (CatBoost + BioClinicalModernBERT) | BioClinicalModernBERT | 0.9370 | 0.9370 | -0.0001 (-0.0016 to +0.0015) | 0.930 |

## All finished models

| Modality | Model | AUC | Pooled AUC (95% CI) | AUPRC | F1 | Recall | Precision | Accuracy | Specificity | Val AUC | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tabular | Logistic Regression | 0.8006 ± 0.0101 | 0.8005 (0.7940-0.8073) | 0.3306 ± 0.0114 | 0.3824 ± 0.0204 | 0.4539 ± 0.0887 | 0.3386 ± 0.0250 | 0.8777 ± 0.0151 | 0.9166 ± 0.0245 | 0.7958 ± 0.0089 | - |
| Tabular | SVM (RBF, Nystroem) | 0.8286 ± 0.0051 | 0.8285 (0.8226-0.8345) | 0.3884 ± 0.0188 | 0.4224 ± 0.0155 | 0.4828 ± 0.0384 | 0.3771 ± 0.0213 | 0.8890 ± 0.0066 | 0.9263 ± 0.0098 | 0.8265 ± 0.0051 | - |
| Tabular | Random Forest | 0.8286 ± 0.0072 | 0.8125 (0.8064-0.8189) | 0.3821 ± 0.0165 | 0.4172 ± 0.0210 | 0.4975 ± 0.0801 | 0.3673 ± 0.0403 | 0.8831 ± 0.0182 | 0.9185 ± 0.0264 | 0.8269 ± 0.0052 | - |
| Tabular | XGBoost | 0.8347 ± 0.0084 | 0.8346 (0.8287-0.8405) | 0.3976 ± 0.0188 | 0.4262 ± 0.0242 | 0.4806 ± 0.0738 | 0.3882 ± 0.0169 | 0.8919 ± 0.0075 | 0.9297 ± 0.0147 | 0.8335 ± 0.0041 | - |
| Tabular | LightGBM | 0.8366 ± 0.0074 | 0.8365 (0.8307-0.8423) | 0.4008 ± 0.0185 | 0.4286 ± 0.0259 | 0.4848 ± 0.0775 | 0.3898 ± 0.0202 | 0.8920 ± 0.0094 | 0.9294 ± 0.0167 | 0.8361 ± 0.0042 | - |
| Tabular | CatBoost | 0.8347 ± 0.0079 | 0.8344 (0.8285-0.8403) | 0.4002 ± 0.0173 | 0.4274 ± 0.0224 | 0.4739 ± 0.0936 | 0.4028 ± 0.0487 | 0.8935 ± 0.0188 | 0.9320 ± 0.0285 | 0.8352 ± 0.0045 | - |
| Tabular | TabNet | 0.8115 ± 0.0100 | 0.8112 (0.8051-0.8175) | 0.3441 ± 0.0137 | 0.3981 ± 0.0238 | 0.4394 ± 0.0673 | 0.3695 ± 0.0198 | 0.8890 ± 0.0087 | 0.9303 ± 0.0153 | 0.8146 ± 0.0073 | - |
| Tabular | TabTransformer | 0.8184 ± 0.0066 | 0.8176 (0.8115-0.8241) | 0.3710 ± 0.0196 | 0.4086 ± 0.0178 | 0.4614 ± 0.0602 | 0.3695 ± 0.0096 | 0.8881 ± 0.0058 | 0.9274 ± 0.0120 | 0.8176 ± 0.0024 | 1.01M |
| Tabular | FT-Transformer | 0.8278 ± 0.0057 | 0.8223 (0.8160-0.8288) | 0.3888 ± 0.0178 | 0.4261 ± 0.0133 | 0.4576 ± 0.0401 | 0.4013 ± 0.0237 | 0.8964 ± 0.0067 | 0.9367 ± 0.0103 | 0.8252 ± 0.0042 | 906k |
| Tabular | Strokeformer | 0.8281 ± 0.0070 | 0.8274 (0.8213-0.8338) | 0.3917 ± 0.0162 | 0.4264 ± 0.0170 | 0.4999 ± 0.0653 | 0.3768 ± 0.0312 | 0.8870 ± 0.0124 | 0.9226 ± 0.0189 | 0.8251 ± 0.0019 | 1.17M |
| Text | ClinicalBERT | 0.9371 ± 0.0068 | 0.9357 (0.9317-0.9399) | 0.7916 ± 0.0177 | 0.7590 ± 0.0161 | 0.7138 ± 0.0203 | 0.8108 ± 0.0244 | 0.9618 ± 0.0028 | 0.9846 ± 0.0025 | 0.9345 ± 0.0054 | 592k |
| Text | ClinicalLongformer | 0.9428 ± 0.0054 | 0.9374 (0.9330-0.9419) | 0.8258 ± 0.0101 | 0.7944 ± 0.0131 | 0.7469 ± 0.0280 | 0.8498 ± 0.0269 | 0.9675 ± 0.0022 | 0.9878 ± 0.0029 | 0.9425 ± 0.0040 | 592k |
| Text | BioClinicalModernBERT | 0.9423 ± 0.0052 | 0.9370 (0.9327-0.9414) | 0.8289 ± 0.0133 | 0.7960 ± 0.0123 | 0.7409 ± 0.0183 | 0.8604 ± 0.0168 | 0.9680 ± 0.0020 | 0.9889 ± 0.0017 | 0.9414 ± 0.0058 | 592k |
| Text | ClinicalModernBERT | 0.9324 ± 0.0053 | 0.9249 (0.9204-0.9297) | 0.7816 ± 0.0101 | 0.7463 ± 0.0155 | 0.6940 ± 0.0243 | 0.8082 ± 0.0272 | 0.9603 ± 0.0027 | 0.9848 ± 0.0028 | 0.9311 ± 0.0069 | 592k |
| Tab + Text | Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9436 ± 0.0044 | 0.9381 (0.9337-0.9425) | 0.8246 ± 0.0185 | 0.7951 ± 0.0115 | 0.7334 ± 0.0152 | 0.8687 ± 0.0258 | 0.9682 ± 0.0022 | 0.9897 ± 0.0025 | 0.9422 ± 0.0060 | - |
| Tab + Text | Late fusion (CatBoost + BioClinicalModernBERT) | 0.9425 ± 0.0050 | 0.9370 (0.9326-0.9415) | 0.8244 ± 0.0177 | 0.7971 ± 0.0124 | 0.7436 ± 0.0133 | 0.8589 ± 0.0163 | 0.9681 ± 0.0022 | 0.9888 ± 0.0015 | 0.9419 ± 0.0060 | - |
| Tab + Text | Feature concatenation | 0.9277 ± 0.0022 | 0.9274 (0.9233-0.9315) | 0.7067 ± 0.0165 | 0.6702 ± 0.0229 | 0.6606 ± 0.0449 | 0.6855 ± 0.0573 | 0.9451 ± 0.0069 | 0.9713 ± 0.0102 | 0.9251 ± 0.0063 | 1.54M |
| Tab + Text | Cross-attention fusion (paper) | 0.9499 ± 0.0031 | 0.9461 (0.9423-0.9501) | 0.8301 ± 0.0116 | 0.7931 ± 0.0116 | 0.7592 ± 0.0200 | 0.8313 ± 0.0324 | 0.9666 ± 0.0027 | 0.9857 ± 0.0038 | 0.9491 ± 0.0051 | 1.81M |
| Tab + Text | MedFuse-style fusion (adapted) | 0.9443 ± 0.0025 | 0.9428 (0.9394-0.9467) | 0.7862 ± 0.0150 | 0.7396 ± 0.0131 | 0.7100 ± 0.0253 | 0.7735 ± 0.0355 | 0.9579 ± 0.0031 | 0.9807 ± 0.0044 | 0.9440 ± 0.0052 | 2.20M |
| Tab + Text | MM-Trans (early fusion) | 0.9513 ± 0.0004 | 0.9489 (0.9452-0.9529) | 0.8360 ± 0.0060 | 0.7985 ± 0.0090 | 0.7481 ± 0.0224 | 0.8574 ± 0.0284 | 0.9682 ± 0.0018 | 0.9884 ± 0.0030 | 0.9506 ± 0.0046 | 3.11M |
