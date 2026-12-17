# Cohorts and predictors: MIMIC-IV (development) vs eICU (external)

Raw values as built (before per-fold preprocessing). SMD: standardised mean difference, eICU minus MIMIC-IV, over the pooled SD; |SMD| > 0.1 is marked as a shift. eICU has no free text.

## Characteristics

| Characteristic | MIMIC-IV | eICU |
|---|---|---|
| Admissions | 65,391 | 155,986 |
| Patients | 50,294 | 131,419 |
| Hospitals | 1 | 207 |
| Stroke, n (%) | 5,503 (8.42) | 10,018 (6.42) |
| Stroke subtype ischemic, % of strokes | 44.9 | 35.6 |
| Stroke subtype ich, % of strokes | 41.9 | 25.1 |
| Stroke subtype sah, % of strokes | 13.2 | 6.9 |
| Stroke subtype unspecified, % of strokes | 0.0 | 32.5 |
| Stroke code in first position, % of strokes | 68.9 | 63.5 |
| Age, median [IQR] | 66 [54, 78] | 65 [53, 76] |
| Female, % | 44.4 | 46.1 |
| Neuro ICU, % | 7.2 | 7.4 |
| Clinical text, % | 98.9 | 0.0 |
| Neuro-imaging report, % | 27.2 | 0.0 |
| Years | 2008 - 2010, 2011 - 2013, 2014 - 2016, 2017 - 2019 | 2014, 2015 |

## Numeric predictors

| Feature | MIMIC-IV median [IQR] | MIMIC-IV missing % | eICU median [IQR] | eICU missing % | SMD | shift |
|---|---|---:|---|---:|---:|---|
| age | 66.0 [54.0, 78.0] | 0.0 | 65.0 [53.0, 76.0] | 0.0 | -0.09 |  |
| bmi | 27.4 [23.7, 32.0] | 29.3 | 27.5 [23.5, 32.8] | 3.9 | +0.05 |  |
| sbp_max | 145.0 [132.0, 161.0] | 0.1 | 156.0 [138.0, 176.0] | 0.2 | +0.43 | yes |
| sbp_mean | 116.4 [106.8, 128.9] | 0.1 | 119.2 [107.5, 133.5] | 0.2 | +0.15 | yes |
| dbp_max | 86.0 [75.0, 99.0] | 0.1 | 95.0 [82.0, 111.0] | 0.2 | +0.46 | yes |
| dbp_mean | 62.5 [55.9, 70.6] | 0.1 | 64.1 [56.8, 72.5] | 0.2 | +0.11 | yes |
| hr_max | 100.0 [88.0, 115.0] | 0.0 | 106.0 [93.0, 122.0] | 0.1 | +0.27 | yes |
| hr_mean | 83.1 [73.4, 94.5] | 0.0 | 83.1 [72.4, 95.1] | 0.1 | -0.01 |  |
| hr_min | 69.0 [60.0, 80.0] | 0.0 | 67.0 [58.0, 78.0] | 0.1 | -0.14 | yes |
| spo2_min | 93.0 [90.0, 95.0] | 0.1 | 90.0 [84.0, 93.0] | 0.5 | -0.56 | yes |
| spo2_mean | 97.1 [95.7, 98.4] | 0.1 | 97.0 [95.5, 98.4] | 0.5 | -0.04 |  |
| gcs_motor_min | 6.0 [4.0, 6.0] | 0.4 | 6.0 [6.0, 6.0] | 1.1 | +0.45 | yes |
| gcs_verbal_min | 4.0 [1.0, 5.0] | 0.4 | 5.0 [4.0, 5.0] | 1.1 | +0.44 | yes |
| gcs_eye_min | 3.0 [1.0, 4.0] | 0.4 | 4.0 [3.0, 4.0] | 1.1 | +0.54 | yes |
| gcs_motor_max | 6.0 [6.0, 6.0] | 0.4 | 6.0 [6.0, 6.0] | 4.3 | +0.01 |  |
| glucose_max | 163.0 [129.0, 213.0] | 0.2 | 159.0 [124.0, 218.0] | 2.6 | +0.03 |  |
| glucose_min | 99.0 [86.0, 118.0] | 0.2 | 103.0 [88.0, 124.0] | 2.6 | +0.13 | yes |
| glucose_mean | 128.6 [110.0, 155.6] | 0.2 | 130.0 [109.0, 161.5] | 2.6 | +0.08 |  |
| inr_max | 1.3 [1.1, 1.6] | 7.9 | 1.2 [1.1, 1.5] | 40.5 | -0.02 |  |
| pt_max | 14.0 [12.4, 16.9] | 7.9 | 14.4 [12.6, 17.4] | 42.0 | +0.03 |  |
| hemoglobin_min | 10.1 [8.4, 11.8] | 0.4 | 11.0 [9.1, 12.7] | 4.6 | +0.32 | yes |
| platelet_min | 180.0 [128.0, 242.0] | 0.4 | 189.0 [139.0, 246.0] | 5.0 | +0.06 |  |
| troponin_t_max | 0.1 [0.0, 0.4] | 75.5 | 0.0 [0.0, 0.2] | 92.1 | -0.12 | yes |

## Categorical predictors (% of admissions; missing as its own level)

| Feature | Level | MIMIC-IV % | eICU % | SMD | shift |
|---|---|---:|---:|---:|---|
| race | ASIAN | 3.0 | 1.7 | -0.09 |  |
| race | BLACK | 10.9 | 11.1 | +0.01 |  |
| race | HISPANIC | 3.9 | 3.8 | -0.00 |  |
| race | OTHER | 3.7 | 0.7 | -0.20 | yes |
| race | UNKNOWN | 10.5 | 6.0 | -0.16 | yes |
| race | WHITE | 68.1 | 76.6 | +0.19 | yes |
| gender | F | 44.4 | 46.1 | +0.03 |  |
| gender | M | 55.6 | 53.8 | -0.04 |  |
| gender | missing | 0.0 | 0.0 | +0.03 |  |
| hypertension | 0 | 31.3 | 44.0 | +0.26 | yes |
| hypertension | 1 | 68.7 | 56.0 | -0.26 | yes |
| atrial_fibrillation | 0 | 70.1 | 83.2 | +0.31 | yes |
| atrial_fibrillation | 1 | 29.9 | 16.8 | -0.31 | yes |
| diabetes | 0 | 67.8 | 69.6 | +0.04 |  |
| diabetes | 1 | 32.2 | 30.4 | -0.04 |  |
| smoking_history | 0 | 58.3 | 100.0 | +1.19 | yes |
| smoking_history | 1 | 41.7 | 0.0 | -1.19 | yes |
| ischemic_heart_disease | 0 | 61.8 | 76.9 | +0.33 | yes |
| ischemic_heart_disease | 1 | 38.2 | 23.1 | -0.33 | yes |
| ecg_af_24h | 0 | 85.5 | 92.0 | +0.21 | yes |
| ecg_af_24h | 1 | 13.9 | 8.0 | -0.19 | yes |
| ecg_af_24h | missing | 0.6 | 0.0 | -0.11 | yes |

19 of 31 predictors have at least one |SMD| > 0.1: sbp_max, sbp_mean, dbp_max, dbp_mean, hr_max, hr_min, spo2_min, gcs_motor_min, gcs_verbal_min, gcs_eye_min, glucose_min, hemoglobin_min, troponin_t_max, race, hypertension, atrial_fibrillation, smoking_history, ischemic_heart_disease, ecg_af_24h.

