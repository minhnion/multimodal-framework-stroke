# Horizons: what is known when (E2)

Only what is known at T0 + h: comorbidities from admissions discharged before this one, measurements and neuro-imaging reports done and stored by T0 + h, no clinical text (it comes from the discharge summary). Same rows, labels and folds as setting R.

Pooled AUC: recalibrated out-of-fold test predictions, averaged over seeds, 95% patient-bootstrap CI. R: the retrospective setting (clinical text from the discharge summary, comorbidity codes of the admission itself, reports up to T0 + 24 h).

| Model | R AUC (95% CI) | R AUPRC | S6 AUC (95% CI) | S6 AUPRC | S12 AUC (95% CI) | S12 AUPRC | S24 AUC (95% CI) | S24 AUPRC |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.8364 (0.8308-0.8422) | 0.4008 | - | - | - | - | 0.8355 (0.8296-0.8413) | 0.4028 |
| CatBoost | 0.8344 (0.8286-0.8404) | 0.4002 | 0.8181 (0.8118-0.8243) | 0.3708 | 0.8261 (0.8200-0.8322) | 0.3835 | 0.8366 (0.8309-0.8425) | 0.4051 |
| Strokeformer | 0.8285 (0.8225-0.8348) | 0.3899 | - | - | - | - | 0.8282 (0.8222-0.8343) | 0.3908 |
| BioClinicalModernBERT | 0.9408 (0.9369-0.9450) | 0.8279 | 0.8091 (0.8016-0.8169) | 0.6162 | 0.8426 (0.8361-0.8497) | 0.6758 | 0.8909 (0.8849-0.8973) | 0.7678 |
| Late fusion (Strokeformer + BioClinicalModernBERT) | 0.9423 (0.9385-0.9463) | 0.8235 | - | - | - | - | 0.9209 (0.9161-0.9258) | 0.7787 |
| Late fusion (CatBoost + BioClinicalModernBERT) | 0.9419 (0.9380-0.9460) | 0.8240 | 0.8812 (0.8756-0.8870) | 0.6747 | 0.8977 (0.8924-0.9033) | 0.7148 | 0.9216 (0.9168-0.9264) | 0.7789 |
| Neuro-imaging report present (flag alone) | 0.8078 (0.8018-0.8138) | 0.2308 | - | - | - | - | 0.8078 (0.8018-0.8138) | 0.2308 |
| CatBoost + text-availability flags | 0.8886 (0.8837-0.8934) | 0.4951 | - | - | - | - | 0.8874 (0.8825-0.8924) | 0.4944 |
| TF-IDF + logistic regression | 0.9435 (0.9394-0.9474) | 0.8154 | - | - | - | - | 0.8905 (0.8842-0.8969) | 0.7509 |
| TF-IDF + tabular, logistic regression | 0.9480 (0.9443-0.9517) | 0.8173 | 0.8739 (0.8678-0.8802) | 0.6637 | 0.8935 (0.8879-0.8991) | 0.7055 | 0.9204 (0.9153-0.9256) | 0.7759 |
| CatBoost, tabular + TF-IDF SVD | 0.9463 (0.9427-0.9502) | 0.8029 | 0.8847 (0.8789-0.8905) | 0.6546 | 0.8984 (0.8934-0.9040) | 0.6891 | 0.9227 (0.9181-0.9276) | 0.7599 |
| Cross-attention fusion (paper) | 0.9491 (0.9457-0.9527) | 0.8321 | - | - | - | - | 0.9259 (0.9212-0.9308) | 0.7951 |
| MM-Trans (early fusion) | 0.9491 (0.9456-0.9528) | 0.8358 | 0.8846 (0.8791-0.8904) | 0.6970 | 0.9016 (0.8964-0.9070) | 0.7345 | 0.9242 (0.9196-0.9290) | 0.7967 |

Figure: `figures/horizon.png`.
