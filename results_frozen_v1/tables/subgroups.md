# Informative missingness and subgroups

## Stroke rate by text availability (MIMIC-IV cohort)

| Radiology report | Clinical text | Admissions | Stroke | Stroke % |
|---|---|---:|---:|---:|
| yes | yes | 17,033 | 4,461 | 26.19 |
| yes | no | 742 | 147 | 19.81 |
| no | yes | 47,616 | 895 | 1.88 |

## Pooled test performance by subgroup (all 5 folds, each fold's own threshold)

| Subgroup | n | stroke % | CatBoost | Strokeformer | ClinicalModernBERT | Feature concatenation | MedFuse-style fusion (adapted) | MM-Trans (early fusion) | Cross-Attention Fusion (proposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 65,391 | 8.42 | AUC 0.834 / R 0.474 / P 0.391 | AUC 0.819 / R 0.489 / P 0.378 | AUC 0.926 / R 0.686 / P 0.774 | AUC 0.929 / R 0.685 / P 0.702 | AUC 0.926 / R 0.662 / P 0.720 | AUC 0.940 / R 0.699 / P 0.806 | AUC 0.929 / R 0.696 / P 0.749 |
| radiology report present | 17,775 | 25.92 | AUC 0.763 / R 0.527 / P 0.521 | AUC 0.754 / R 0.541 / P 0.523 | AUC 0.926 / R 0.796 / P 0.779 | AUC 0.916 / R 0.802 / P 0.707 | AUC 0.905 / R 0.780 / P 0.723 | AUC 0.934 / R 0.803 / P 0.815 | AUC 0.925 / R 0.809 / P 0.751 |
| radiology report absent | 47,616 | 1.88 | AUC 0.697 / R 0.202 / P 0.090 | AUC 0.689 / R 0.225 / P 0.085 | AUC 0.737 / R 0.121 / P 0.621 | AUC 0.766 / R 0.085 / P 0.524 | AUC 0.766 / R 0.058 / P 0.536 | AUC 0.802 / R 0.163 / P 0.638 | AUC 0.754 / R 0.112 / P 0.680 |
| clinical text absent | 742 | 19.81 | AUC 0.791 / R 0.483 / P 0.555 | AUC 0.790 / R 0.510 / P 0.568 | AUC 0.939 / R 0.741 / P 0.762 | AUC 0.936 / R 0.707 / P 0.748 | AUC 0.925 / R 0.673 / P 0.762 | AUC 0.949 / R 0.810 / P 0.768 | AUC 0.949 / R 0.810 / P 0.692 |

AUC / recall / precision; recall and precision at each fold's validation-selected threshold.

## Recall by stroke subtype and by code position (pooled test)

| Subgroup | n | CatBoost | Strokeformer | ClinicalModernBERT | Feature concatenation | MedFuse-style fusion (adapted) | MM-Trans (early fusion) | Cross-Attention Fusion (proposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| subtype ich | 2,306 | 0.544 | 0.572 | 0.791 | 0.787 | 0.761 | 0.807 | 0.802 |
| subtype ischemic | 2,469 | 0.417 | 0.433 | 0.570 | 0.584 | 0.564 | 0.581 | 0.585 |
| subtype sah | 728 | 0.444 | 0.419 | 0.747 | 0.706 | 0.681 | 0.751 | 0.734 |
| stroke code first | 3,792 | 0.586 | 0.604 | 0.876 | 0.865 | 0.843 | 0.890 | 0.882 |
| stroke code secondary | 1,711 | 0.225 | 0.235 | 0.265 | 0.287 | 0.262 | 0.275 | 0.283 |

## Cross-attention model with text streams removed at test time (5 folds, mean ± sd)

The trained model is evaluated on the same test rows with a stream replaced by its placeholder. 'both removed' is the input every eICU row has.

| Test-time text | AUC | AUPRC | F1 | Recall | Precision |
|---|---|---|---|---|---|
| full text | 0.9306 ± 0.0073 | 0.7600 ± 0.0139 | 0.7216 ± 0.0088 | 0.6958 ± 0.0234 | 0.7515 ± 0.0372 |
| radiology removed | 0.8634 ± 0.0176 | 0.5667 ± 0.0360 | 0.3548 ± 0.0887 | 0.2276 ± 0.0715 | 0.8477 ± 0.0266 |
| clinical removed | 0.9081 ± 0.0030 | 0.7255 ± 0.0080 | 0.7016 ± 0.0082 | 0.6674 ± 0.0204 | 0.7409 ± 0.0295 |
| both removed | 0.6895 ± 0.0644 | 0.1752 ± 0.0746 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
