# SHAP feature attribution (fold 0 test sample)

1000 test rows; GradientExplainer with 200 training rows as background and 200 samples per row. For the cross-attention model each row's own text is held fixed, so the values attribute the logit to the tabular inputs given the text. Units: logit.

## Mean |SHAP| per feature

| feature                |   catboost |   crossattn |   strokeformer |
|:-----------------------|-----------:|------------:|---------------:|
| gcs_eye_min            |     0.3626 |      0.3012 |         0.3408 |
| gcs_verbal_min         |     0.1881 |      0.1433 |         0.3677 |
| gcs_motor_min          |     0.0438 |      0.074  |         0.0812 |
| sbp_mean               |     0.4158 |      0.0702 |         0.5655 |
| gcs_motor_max          |     0.148  |      0.0569 |         0.1078 |
| hypertension           |     0.0642 |      0.0464 |         0.161  |
| sbp_max                |     0.1012 |      0.0436 |         0.0449 |
| glucose_min            |     0.0883 |      0.0351 |         0.1161 |
| ischemic_heart_disease |     0.0822 |      0.0349 |         0.0548 |
| ecg_af_24h             |     0.074  |      0.0326 |         0.0989 |
| hemoglobin_min         |     0.4227 |      0.0278 |         0.3747 |
| glucose_mean           |     0.0466 |      0.0262 |         0.1091 |
| atrial_fibrillation    |     0.0757 |      0.0225 |         0.1009 |
| age                    |     0.1271 |      0.0217 |         0.0996 |
| troponin_t_max         |     0.0666 |      0.0194 |         0.0592 |
| inr_max                |     0.0645 |      0.0192 |         0.0878 |
| bmi                    |     0.1465 |      0.017  |         0.0704 |
| glucose_max            |     0.1085 |      0.0168 |         0.0398 |
| race                   |     0.0114 |      0.0134 |         0.0432 |
| hr_mean                |     0.0984 |      0.0127 |         0.1057 |
| diabetes               |     0.0077 |      0.0124 |         0.019  |
| dbp_mean               |     0.048  |      0.0122 |         0.0459 |
| pt_max                 |     0.1779 |      0.0113 |         0.0987 |
| spo2_min               |     0.0688 |      0.0111 |         0.1015 |
| spo2_mean              |     0.0924 |      0.0103 |         0.0759 |
| gender                 |     0.1186 |      0.0098 |         0.133  |
| platelet_min           |     0.0969 |      0.008  |         0.0649 |
| hr_min                 |     0.1665 |      0.0077 |         0.1117 |
| hr_max                 |     0.0521 |      0.0075 |         0.0497 |
| smoking_history        |     0.0338 |      0.0061 |         0.0234 |
| dbp_max                |     0.0569 |      0.0048 |         0.0284 |

## Mean over rows of |sum of the group's SHAP values| per clinical group

|              |   crossattn |   strokeformer |   catboost |
|:-------------|------------:|---------------:|-----------:|
| GCS          |      0.4984 |         0.6526 |     0.5262 |
| Age          |      0.0217 |         0.0996 |     0.1271 |
| Systolic BP  |      0.0999 |         0.5417 |     0.4859 |
| Diastolic BP |      0.0139 |         0.0541 |     0.0824 |
| Heart rate   |      0.0179 |         0.1802 |     0.2665 |
| Glucose      |      0.063  |         0.1325 |     0.167  |
| SpO2         |      0.0172 |         0.1483 |     0.1309 |

## Direction (Spearman correlation between feature value and its SHAP value, cross-attention model)

| Feature | rho |
|---|---:|
| gcs_eye_min | -0.86 |
| gcs_verbal_min | -0.89 |
| gcs_motor_min | -0.82 |
| sbp_mean | +0.73 |
| gcs_motor_max | -0.48 |
| hypertension | +0.81 |
| sbp_max | +0.88 |
| glucose_min | +0.79 |
| ischemic_heart_disease | +0.12 |
| ecg_af_24h | +0.59 |
| hemoglobin_min | -0.04 |
| glucose_mean | +0.61 |
