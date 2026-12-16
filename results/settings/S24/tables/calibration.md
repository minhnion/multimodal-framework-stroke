# Calibration and clinical utility (E4)

Pooled out-of-fold test predictions, averaged over seeds. Recalibration: Platt scaling fitted on each run's validation rows. ECE: 10 equal-width bins. Intercept: calibration-in-the-large (slope fixed at 1); slope: logistic recalibration slope. Ideal: intercept 0, slope 1.

| Model | Brier raw | Brier recal | ECE raw | ECE recal | Intercept raw | Slope raw | Intercept recal | Slope recal |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.1374 | 0.0620 | 0.2328 | 0.0050 | -2.12 | 1.04 | 0.00 | 1.00 |
| CatBoost | 0.1436 | 0.0617 | 0.2474 | 0.0017 | -2.20 | 1.04 | 0.01 | 1.01 |
| Strokeformer | 0.0917 | 0.0627 | 0.1087 | 0.0053 | -1.57 | 0.68 | 0.00 | 1.01 |
| Neuro-imaging report present (flag alone) | - | 0.0657 | - | 0.0021 | - | - | 0.01 | 1.03 |
| CatBoost + text-availability flags | 0.1169 | 0.0554 | 0.1935 | 0.0028 | -2.17 | 1.02 | 0.00 | 1.00 |
| TF-IDF + logistic regression | 0.0686 | 0.0332 | 0.1677 | 0.0048 | -2.05 | 1.21 | -0.01 | 1.01 |
| BioClinicalModernBERT | 0.0335 | 0.0312 | 0.0175 | 0.0037 | -0.70 | 0.70 | 0.00 | 1.01 |
| TF-IDF + tabular, logistic regression | 0.0683 | 0.0329 | 0.1562 | 0.0034 | -2.08 | 1.17 | -0.01 | 1.01 |
| CatBoost, tabular + TF-IDF SVD | 0.0677 | 0.0350 | 0.1458 | 0.0047 | -2.00 | 1.15 | 0.01 | 1.01 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.0328 | 0.0311 | 0.0272 | 0.0030 | -0.74 | 0.96 | -0.00 | 1.01 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.0341 | 0.0311 | 0.0426 | 0.0029 | -1.01 | 0.99 | -0.00 | 1.01 |
| Cross-attention fusion (paper) | 0.0328 | 0.0301 | 0.0183 | 0.0039 | -0.78 | 0.68 | -0.01 | 1.00 |
| MM-Trans (early fusion) | 0.0336 | 0.0304 | 0.0211 | 0.0043 | -0.89 | 0.66 | -0.00 | 1.00 |

## Operating points (thresholds chosen on validation rows, applied to test rows; mean ± sd over runs)

| Model | Sens @ 90% spec | Sens @ 95% spec | Spec @ 90% sens | PPV @ 90% sens | Alerts / 100 @ 90% sens |
|---|---|---|---|---|---|
| LightGBM | 0.568 ± 0.025 | 0.415 ± 0.024 | 0.524 ± 0.022 | 0.148 ± 0.006 | 51.2 ± 2.0 |
| CatBoost | 0.565 ± 0.028 | 0.417 ± 0.015 | 0.520 ± 0.027 | 0.147 ± 0.007 | 51.5 ± 2.6 |
| Strokeformer | 0.552 ± 0.022 | 0.406 ± 0.014 | 0.488 ± 0.023 | 0.140 ± 0.004 | 54.5 ± 2.2 |
| Neuro-imaging report present (flag alone) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.084 ± 0.001 | 100.0 ± 0.0 |
| CatBoost + text-availability flags | 0.697 ± 0.027 | 0.525 ± 0.024 | 0.696 ± 0.018 | 0.214 ± 0.007 | 35.4 ± 1.7 |
| TF-IDF + logistic regression | 0.810 ± 0.012 | 0.774 ± 0.013 | 0.081 ± 0.037 | 0.090 ± 0.003 | 92.4 ± 3.5 |
| BioClinicalModernBERT | 0.810 ± 0.011 | 0.779 ± 0.014 | 0.158 ± 0.140 | 0.097 ± 0.013 | 85.2 ± 13.1 |
| TF-IDF + tabular, logistic regression | 0.826 ± 0.011 | 0.777 ± 0.014 | 0.672 ± 0.022 | 0.203 ± 0.012 | 37.7 ± 2.0 |
| CatBoost, tabular + TF-IDF SVD | 0.830 ± 0.011 | 0.770 ± 0.011 | 0.733 ± 0.024 | 0.238 ± 0.016 | 32.1 ± 2.3 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.824 ± 0.013 | 0.780 ± 0.012 | 0.702 ± 0.031 | 0.220 ± 0.017 | 34.9 ± 2.9 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.824 ± 0.014 | 0.780 ± 0.013 | 0.699 ± 0.032 | 0.218 ± 0.018 | 35.1 ± 2.9 |
| Cross-attention fusion (paper) | 0.829 ± 0.009 | 0.789 ± 0.012 | 0.728 ± 0.037 | 0.235 ± 0.021 | 32.5 ± 3.5 |
| MM-Trans (early fusion) | 0.829 ± 0.008 | 0.784 ± 0.009 | 0.741 ± 0.020 | 0.242 ± 0.015 | 31.3 ± 1.9 |

## Net benefit at selected thresholds (recalibrated, pooled test)

| Model | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Treat all | 0.0360 | -0.0176 | -0.1448 | -0.3083 |
| LightGBM | 0.0539 | 0.0401 | 0.0249 | 0.0156 |
| CatBoost | 0.0542 | 0.0409 | 0.0255 | 0.0158 |
| Strokeformer | 0.0531 | 0.0392 | 0.0240 | 0.0149 |
| Neuro-imaging report present (flag alone) | 0.0599 | 0.0481 | 0.0201 | 0.0000 |
| CatBoost + text-availability flags | 0.0619 | 0.0512 | 0.0357 | 0.0247 |
| TF-IDF + logistic regression | 0.0634 | 0.0600 | 0.0553 | 0.0517 |
| BioClinicalModernBERT | 0.0633 | 0.0601 | 0.0567 | 0.0542 |
| TF-IDF + tabular, logistic regression | 0.0650 | 0.0605 | 0.0554 | 0.0518 |
| CatBoost, tabular + TF-IDF SVD | 0.0652 | 0.0602 | 0.0542 | 0.0492 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.0641 | 0.0605 | 0.0572 | 0.0545 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.0637 | 0.0604 | 0.0570 | 0.0544 |
| Cross-attention fusion (paper) | 0.0650 | 0.0608 | 0.0574 | 0.0550 |
| MM-Trans (early fusion) | 0.0649 | 0.0608 | 0.0572 | 0.0548 |

Figures: `figures/calibration.png`, `figures/decision_curve.png`.
