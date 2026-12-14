# Calibration and clinical utility (E4)

Pooled out-of-fold test predictions, averaged over seeds. Recalibration: Platt scaling fitted on each run's validation rows. ECE: 10 equal-width bins. Intercept: calibration-in-the-large (slope fixed at 1); slope: logistic recalibration slope. Ideal: intercept 0, slope 1.

| Model | Brier raw | Brier recal | ECE raw | ECE recal | Intercept raw | Slope raw | Intercept recal | Slope recal |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.1777 | 0.0660 | 0.3031 | 0.0071 | -2.36 | 1.02 | -0.00 | 1.02 |
| SVM (RBF, Nystroem) | 0.0628 | 0.0627 | 0.0057 | 0.0019 | 0.00 | 0.90 | 0.00 | 1.00 |
| Random Forest | 0.0665 | 0.0630 | 0.0270 | 0.0038 | -0.37 | 0.99 | 0.01 | 1.01 |
| XGBoost | 0.1364 | 0.0621 | 0.2348 | 0.0020 | -2.10 | 1.05 | 0.01 | 1.01 |
| LightGBM | 0.1395 | 0.0620 | 0.2363 | 0.0040 | -2.14 | 1.04 | 0.00 | 1.01 |
| CatBoost | 0.1426 | 0.0619 | 0.2443 | 0.0014 | -2.18 | 1.02 | 0.01 | 1.00 |
| TabNet | 0.1735 | 0.0655 | 0.2877 | 0.0028 | -2.39 | 0.93 | 0.01 | 0.99 |
| TabTransformer | 0.0935 | 0.0638 | 0.1111 | 0.0040 | -1.52 | 0.67 | 0.01 | 0.99 |
| FT-Transformer | 0.0837 | 0.0631 | 0.0922 | 0.0095 | -1.36 | 0.68 | 0.01 | 1.00 |
| Strokeformer | 0.0888 | 0.0626 | 0.1031 | 0.0057 | -1.50 | 0.68 | 0.01 | 1.01 |
| Neuro-imaging report present (flag alone) | - | 0.0657 | - | 0.0021 | - | - | 0.01 | 1.03 |
| CatBoost + text-availability flags | 0.1162 | 0.0553 | 0.1929 | 0.0028 | -2.17 | 1.02 | 0.00 | 1.00 |
| TF-IDF + logistic regression | 0.0439 | 0.0296 | 0.0790 | 0.0023 | -1.63 | 1.03 | -0.01 | 1.00 |
| BioClinicalModernBERT | 0.0301 | 0.0275 | 0.0169 | 0.0041 | -0.82 | 0.69 | 0.01 | 1.00 |
| TF-IDF + tabular, logistic regression | 0.0441 | 0.0296 | 0.0767 | 0.0022 | -1.64 | 1.01 | -0.01 | 1.00 |
| CatBoost, tabular + TF-IDF SVD | 0.0572 | 0.0312 | 0.1133 | 0.0043 | -1.96 | 1.10 | -0.00 | 1.00 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.0298 | 0.0276 | 0.0193 | 0.0031 | -0.80 | 0.80 | 0.01 | 1.00 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.0301 | 0.0276 | 0.0226 | 0.0034 | -0.91 | 0.79 | 0.01 | 1.00 |
| Feature concatenation | 0.0485 | 0.0405 | 0.0339 | 0.0092 | -1.17 | 0.62 | -0.01 | 1.00 |
| Cross-attention fusion (paper) | 0.0307 | 0.0272 | 0.0170 | 0.0047 | -0.98 | 0.65 | -0.00 | 1.00 |
| MedFuse-style fusion (adapted) | 0.0420 | 0.0331 | 0.0371 | 0.0040 | -1.55 | 0.64 | -0.01 | 1.00 |
| MM-Trans (early fusion) | 0.0311 | 0.0275 | 0.0186 | 0.0053 | -0.97 | 0.63 | -0.01 | 0.99 |

## Operating points (thresholds chosen on validation rows, applied to test rows; mean ± sd over runs)

| Model | Sens @ 90% spec | Sens @ 95% spec | Spec @ 90% sens | PPV @ 90% sens | Alerts / 100 @ 90% sens |
|---|---|---|---|---|---|
| Logistic Regression | 0.497 ± 0.017 | 0.344 ± 0.006 | 0.408 ± 0.034 | 0.123 ± 0.005 | 61.9 ± 3.2 |
| SVM (RBF, Nystroem) | 0.545 ± 0.024 | 0.400 ± 0.018 | 0.488 ± 0.036 | 0.140 ± 0.007 | 54.5 ± 3.5 |
| Random Forest | 0.549 ± 0.023 | 0.391 ± 0.021 | 0.480 ± 0.018 | 0.139 ± 0.004 | 55.2 ± 1.7 |
| XGBoost | 0.559 ± 0.020 | 0.413 ± 0.020 | 0.515 ± 0.029 | 0.146 ± 0.007 | 52.0 ± 2.7 |
| LightGBM | 0.566 ± 0.020 | 0.412 ± 0.022 | 0.531 ± 0.018 | 0.150 ± 0.004 | 50.5 ± 1.7 |
| CatBoost | 0.567 ± 0.029 | 0.415 ± 0.020 | 0.527 ± 0.016 | 0.148 ± 0.005 | 50.9 ± 1.4 |
| TabNet | 0.502 ± 0.026 | 0.356 ± 0.018 | 0.460 ± 0.025 | 0.132 ± 0.005 | 57.0 ± 2.3 |
| TabTransformer | 0.534 ± 0.023 | 0.390 ± 0.024 | 0.467 ± 0.022 | 0.135 ± 0.004 | 56.4 ± 2.1 |
| FT-Transformer | 0.551 ± 0.020 | 0.408 ± 0.015 | 0.483 ± 0.018 | 0.139 ± 0.003 | 55.0 ± 1.7 |
| Strokeformer | 0.554 ± 0.021 | 0.406 ± 0.016 | 0.486 ± 0.018 | 0.139 ± 0.004 | 54.7 ± 1.7 |
| Neuro-imaging report present (flag alone) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.084 ± 0.001 | 100.0 ± 0.0 |
| CatBoost + text-availability flags | 0.700 ± 0.026 | 0.535 ± 0.019 | 0.695 ± 0.017 | 0.214 ± 0.008 | 35.6 ± 1.7 |
| TF-IDF + logistic regression | 0.872 ± 0.010 | 0.820 ± 0.014 | 0.816 ± 0.043 | 0.318 ± 0.045 | 24.5 ± 4.1 |
| BioClinicalModernBERT | 0.870 ± 0.012 | 0.834 ± 0.016 | 0.806 ± 0.046 | 0.307 ± 0.046 | 25.4 ± 4.4 |
| TF-IDF + tabular, logistic regression | 0.876 ± 0.006 | 0.820 ± 0.012 | 0.834 ± 0.018 | 0.335 ± 0.024 | 22.8 ± 1.7 |
| CatBoost, tabular + TF-IDF SVD | 0.872 ± 0.011 | 0.814 ± 0.018 | 0.835 ± 0.028 | 0.339 ± 0.038 | 22.7 ± 2.6 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.871 ± 0.012 | 0.835 ± 0.016 | 0.806 ± 0.036 | 0.306 ± 0.038 | 25.4 ± 3.4 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.872 ± 0.012 | 0.834 ± 0.016 | 0.809 ± 0.041 | 0.310 ± 0.044 | 25.1 ± 3.9 |
| Feature concatenation | 0.826 ± 0.006 | 0.748 ± 0.008 | 0.778 ± 0.026 | 0.273 ± 0.021 | 27.9 ± 2.5 |
| Cross-attention fusion (paper) | 0.876 ± 0.008 | 0.835 ± 0.010 | 0.850 ± 0.020 | 0.359 ± 0.029 | 21.3 ± 1.9 |
| MedFuse-style fusion (adapted) | 0.861 ± 0.010 | 0.799 ± 0.010 | 0.833 ± 0.024 | 0.335 ± 0.032 | 22.8 ± 2.3 |
| MM-Trans (early fusion) | 0.878 ± 0.007 | 0.839 ± 0.011 | 0.855 ± 0.021 | 0.366 ± 0.033 | 20.9 ± 2.0 |

## Net benefit at selected thresholds (recalibrated, pooled test)

| Model | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Treat all | 0.0360 | -0.0176 | -0.1448 | -0.3083 |
| Logistic Regression | 0.0499 | 0.0361 | 0.0194 | 0.0097 |
| SVM (RBF, Nystroem) | 0.0531 | 0.0391 | 0.0240 | 0.0144 |
| Random Forest | 0.0530 | 0.0394 | 0.0239 | 0.0142 |
| XGBoost | 0.0541 | 0.0403 | 0.0249 | 0.0157 |
| LightGBM | 0.0540 | 0.0403 | 0.0252 | 0.0158 |
| CatBoost | 0.0537 | 0.0406 | 0.0252 | 0.0157 |
| TabNet | 0.0508 | 0.0356 | 0.0202 | 0.0106 |
| TabTransformer | 0.0518 | 0.0377 | 0.0222 | 0.0133 |
| FT-Transformer | 0.0528 | 0.0387 | 0.0235 | 0.0151 |
| Strokeformer | 0.0531 | 0.0391 | 0.0243 | 0.0152 |
| Neuro-imaging report present (flag alone) | 0.0599 | 0.0481 | 0.0201 | 0.0000 |
| CatBoost + text-availability flags | 0.0619 | 0.0511 | 0.0359 | 0.0250 |
| TF-IDF + logistic regression | 0.0687 | 0.0644 | 0.0588 | 0.0551 |
| BioClinicalModernBERT | 0.0682 | 0.0646 | 0.0608 | 0.0580 |
| TF-IDF + tabular, logistic regression | 0.0691 | 0.0643 | 0.0591 | 0.0551 |
| CatBoost, tabular + TF-IDF SVD | 0.0688 | 0.0641 | 0.0577 | 0.0532 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.0683 | 0.0648 | 0.0610 | 0.0580 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.0682 | 0.0647 | 0.0608 | 0.0580 |
| Feature concatenation | 0.0657 | 0.0591 | 0.0507 | 0.0447 |
| Cross-attention fusion (paper) | 0.0686 | 0.0647 | 0.0611 | 0.0583 |
| MedFuse-style fusion (adapted) | 0.0680 | 0.0622 | 0.0565 | 0.0521 |
| MM-Trans (early fusion) | 0.0689 | 0.0650 | 0.0611 | 0.0583 |

Figures: `figures/calibration.png`, `figures/decision_curve.png`.
