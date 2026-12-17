# eICU: heterogeneity across hospitals

Hospitals in the eICU cohort: 207. Included (at least 20 strokes and 20 non-strokes): 83, covering 121,745 admissions (78.0%) and 9,283 strokes (92.7%). Each model: averaged probability over its runs (as in Table 6). Per hospital: AUC with its DeLong variance; pooled by DerSimonian-Laird random effects on logit(AUC); 95% prediction interval with t on k − 2 df.

| Model | AUC, whole eICU | Pooled hospital AUC (95% CI) | 95% prediction interval | I² | τ² (logit) | Hospital AUC, median [IQR] |
|---|---:|---|---|---:|---:|---|
| CatBoost | 0.8048 | 0.8012 (0.7920-0.8101) | 0.730-0.857 | 67% | 0.039 | 0.803 [0.775, 0.827] |
| Strokeformer | 0.7971 | 0.7941 (0.7850-0.8028) | 0.727-0.848 | 63% | 0.034 | 0.797 [0.773, 0.819] |
| MM-Trans (early fusion), modality dropout | 0.7898 | 0.7860 (0.7773-0.7943) | 0.725-0.836 | 59% | 0.027 | 0.791 [0.762, 0.809] |
| CatBoost, tabular + TF-IDF SVD, modality dropout | 0.7924 | 0.7898 (0.7810-0.7985) | 0.725-0.843 | 62% | 0.031 | 0.789 [0.771, 0.816] |

Per hospital, AUC(MM-Trans (early fusion), modality dropout) − AUC(CatBoost): median -0.0145 [IQR -0.0251, -0.0091]; above 0 in 14 of 83 hospitals (17%).

