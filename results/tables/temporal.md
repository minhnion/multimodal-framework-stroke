# Temporal validation (E7)

Temporal split (E7): training and validation rows from the anchor-year groups 2008-2016, test rows from 2017-2019; no patient on both sides. One split, so the pooled AUC is that of the one test set (seeds averaged).

CV AUC: pooled AUC of the 5-fold cross-validation of the same setting. Temporal: pooled AUC with 95% patient-bootstrap CI and pooled AUPRC on the 2017-2019 test rows.

| Model | R CV AUC | R temporal AUC (95% CI) | R temporal AUPRC | S24 CV AUC | S24 temporal AUC (95% CI) | S24 temporal AUPRC |
|---|---|---|---|---|---|---|
| CatBoost | 0.8344 | 0.8342 (0.8224-0.8457) | 0.4766 | 0.8366 | 0.8303 (0.8185-0.8422) | 0.4701 |
| Strokeformer | 0.8285 | 0.8223 (0.8104-0.8346) | 0.4701 | 0.8282 | 0.8216 (0.8097-0.8334) | 0.4606 |
| BioClinicalModernBERT | 0.9408 | 0.9408 (0.9323-0.9494) | 0.8550 | 0.8909 | 0.8833 (0.8714-0.8952) | 0.7828 |
| TF-IDF + tabular, logistic regression | 0.9480 | 0.9444 (0.9369-0.9520) | 0.8365 | 0.9204 | 0.9105 (0.9006-0.9210) | 0.7927 |
| CatBoost, tabular + TF-IDF SVD | 0.9463 | 0.9413 (0.9336-0.9490) | 0.8275 | 0.9227 | 0.9130 (0.9033-0.9230) | 0.7787 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9423 | 0.9421 (0.9340-0.9502) | 0.8449 | 0.9209 | 0.9174 (0.9084-0.9270) | 0.7980 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9419 | 0.9420 (0.9341-0.9502) | 0.8490 | 0.9216 | 0.9205 (0.9113-0.9297) | 0.7971 |
| Cross-attention fusion (paper) | 0.9491 | 0.9507 (0.9434-0.9578) | 0.8619 | 0.9259 | 0.9158 (0.9060-0.9259) | 0.8054 |
| MM-Trans (early fusion) | 0.9491 | 0.9488 (0.9410-0.9562) | 0.8563 | 0.9242 | 0.9166 (0.9072-0.9267) | 0.8088 |

## Against the main method (temporal test rows)

| Setting | Reference | Row | ΔAUC (reference − row), 95% CI | DeLong p | ΔAUPRC, 95% CI |
|---|---|---|---|---|---|
| R | MM-Trans (early fusion) | CatBoost | +0.1146 (+0.1046 to +0.1244) | <0.001 | +0.3797 (+0.3530 to +0.4052) |
| R | MM-Trans (early fusion) | Strokeformer | +0.1265 (+0.1159 to +0.1365) | <0.001 | +0.3863 (+0.3598 to +0.4117) |
| R | MM-Trans (early fusion) | BioClinicalModernBERT | +0.0081 (+0.0041 to +0.0119) | 0.002 | +0.0013 (-0.0058 to +0.0085) |
| R | MM-Trans (early fusion) | TF-IDF + tabular, logistic regression | +0.0045 (+0.0009 to +0.0077) | 0.318 | +0.0199 (+0.0108 to +0.0288) |
| R | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | +0.0075 (+0.0033 to +0.0116) | 0.037 | +0.0288 (+0.0196 to +0.0380) |
| R | MM-Trans (early fusion) | Late fusion (Strokeformer + BioClinicalModernBERT) | +0.0068 (+0.0035 to +0.0100) | 0.006 | +0.0114 (+0.0022 to +0.0208) |
| R | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | +0.0068 (+0.0034 to +0.0102) | 0.046 | +0.0073 (+0.0002 to +0.0143) |
| R | MM-Trans (early fusion) | Cross-attention fusion (paper) | -0.0018 (-0.0039 to +0.0002) | 0.539 | -0.0055 (-0.0127 to +0.0017) |
| S24 | MM-Trans (early fusion) | CatBoost | +0.0863 (+0.0761 to +0.0967) | <0.001 | +0.3387 (+0.3115 to +0.3645) |
| S24 | MM-Trans (early fusion) | Strokeformer | +0.0951 (+0.0848 to +0.1058) | <0.001 | +0.3481 (+0.3219 to +0.3735) |
| S24 | MM-Trans (early fusion) | BioClinicalModernBERT | +0.0334 (+0.0261 to +0.0404) | <0.001 | +0.0260 (+0.0175 to +0.0341) |
| S24 | MM-Trans (early fusion) | TF-IDF + tabular, logistic regression | +0.0062 (+0.0020 to +0.0103) | 0.729 | +0.0161 (+0.0071 to +0.0246) |
| S24 | MM-Trans (early fusion) | CatBoost, tabular + TF-IDF SVD | +0.0036 (-0.0015 to +0.0089) | 0.256 | +0.0301 (+0.0203 to +0.0395) |
| S24 | MM-Trans (early fusion) | Late fusion (Strokeformer + BioClinicalModernBERT) | -0.0008 (-0.0046 to +0.0029) | 0.976 | +0.0108 (+0.0028 to +0.0188) |
| S24 | MM-Trans (early fusion) | Late fusion (CatBoost + BioClinicalModernBERT) | -0.0039 (-0.0083 to +0.0005) | 0.441 | +0.0117 (+0.0030 to +0.0207) |
| S24 | MM-Trans (early fusion) | Cross-attention fusion (paper) | +0.0008 (-0.0010 to +0.0026) | 0.825 | +0.0034 (-0.0026 to +0.0092) |
