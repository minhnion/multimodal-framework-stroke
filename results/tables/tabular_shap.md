# Tabular attribution (E11)

1000 fold-0 test rows (seed 42). MM-Trans (seed 0): SHAP GradientExplainer on the tabular inputs, each row's own text held fixed, 200 training rows as background, 200 samples per row; categorical features are one-hot and their values summed per feature. CatBoost and CatBoost + TF-IDF SVD (seed 0): exact TreeSHAP; the SVD columns of the latter are summed into one text value. Units: logit.

## Agreement of the feature rankings (mean |SHAP| over the 31 features)

| Pair | Spearman ρ | p | top-10 overlap |
|---|---:|---:|---:|
| MM-Trans vs CatBoost | +0.400 | 2.6e-02 | 6/10 |
| MM-Trans vs CatBoost + TF-IDF SVD | +0.655 | 6.4e-05 | 7/10 |
| CatBoost vs CatBoost + TF-IDF SVD | +0.393 | 2.9e-02 | 5/10 |

## Mean |SHAP| per feature (rank in brackets)

| Feature | MM-Trans | CatBoost | CatBoost + TF-IDF SVD |
|---|---:|---:|---:|
| gcs_motor_max | 0.1868 (1) | 0.1480 (7) | 0.0984 (2) |
| gcs_verbal_min | 0.1448 (2) | 0.1881 (4) | 0.0777 (4) |
| gcs_eye_min | 0.1420 (3) | 0.3626 (3) | 0.0875 (3) |
| sbp_max | 0.1021 (4) | 0.1012 (12) | 0.1134 (1) |
| hypertension | 0.0635 (5) | 0.0642 (23) | 0.0474 (6) |
| glucose_max | 0.0460 (6) | 0.1085 (11) | 0.0164 (13) |
| age | 0.0336 (7) | 0.1271 (9) | 0.0393 (7) |
| sbp_mean | 0.0323 (8) | 0.4158 (2) | 0.0370 (8) |
| ecg_af_24h | 0.0300 (9) | 0.0740 (19) | 0.0000 (27) |
| hemoglobin_min | 0.0208 (10) | 0.4227 (1) | 0.0176 (12) |
| gcs_motor_min | 0.0207 (11) | 0.0438 (28) | 0.0319 (10) |
| atrial_fibrillation | 0.0202 (12) | 0.0757 (18) | 0.0360 (9) |
| spo2_mean | 0.0173 (13) | 0.0924 (15) | 0.0000 (27) |
| pt_max | 0.0160 (14) | 0.1779 (5) | 0.0045 (17) |
| glucose_mean | 0.0139 (15) | 0.0466 (27) | 0.0028 (20) |
| spo2_min | 0.0123 (16) | 0.0688 (20) | 0.0019 (22) |
| smoking_history | 0.0116 (17) | 0.0338 (29) | 0.0000 (27) |
| inr_max | 0.0109 (18) | 0.0645 (22) | 0.0000 (27) |
| glucose_min | 0.0081 (19) | 0.0883 (16) | 0.0114 (14) |
| dbp_mean | 0.0079 (20) | 0.0480 (26) | 0.0040 (18) |
| dbp_max | 0.0065 (21) | 0.0569 (24) | 0.0063 (16) |
| hr_max | 0.0053 (22) | 0.0521 (25) | 0.0086 (15) |
| hr_min | 0.0050 (23) | 0.1665 (6) | 0.0022 (21) |
| hr_mean | 0.0036 (24) | 0.0984 (13) | 0.0034 (19) |
| platelet_min | 0.0034 (25) | 0.0969 (14) | 0.0231 (11) |
| bmi | 0.0031 (26) | 0.1465 (8) | 0.0000 (27) |
| troponin_t_max | 0.0025 (27) | 0.0666 (21) | 0.0569 (5) |
| diabetes | 0.0020 (28) | 0.0077 (31) | 0.0000 (27) |
| race | 0.0019 (29) | 0.0114 (30) | 0.0000 (27) |
| ischemic_heart_disease | 0.0019 (30) | 0.0822 (17) | 0.0000 (27) |
| gender | 0.0005 (31) | 0.1186 (10) | 0.0000 (27) |
| text (TF-IDF SVD columns) | - | - | 1.2403 |

CatBoost + TF-IDF SVD: share of mean |SHAP| on the text columns 0.630.

## Direction for MM-Trans (Spearman ρ between feature value and its SHAP value)

| Feature | ρ |
|---|---:|
| gcs_motor_max | -0.48 |
| gcs_verbal_min | -0.88 |
| gcs_eye_min | -0.90 |
| sbp_max | +0.89 |
| hypertension | +0.81 |
| glucose_max | +0.67 |
| age | +0.87 |
| sbp_mean | +0.76 |
| ecg_af_24h | +0.58 |
| hemoglobin_min | -0.66 |
