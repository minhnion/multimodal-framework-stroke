# Error analysis (E13)

Pooled test rows of the 5 folds, seed 0, each model at its own validation threshold. Models: MM-Trans (early fusion), Strokeformer, CatBoost, BioClinicalModernBERT, CatBoost, tabular + TF-IDF SVD. Recalibrated probability: Platt on the run's validation rows.

| Group | n | radiology report % | clinical text % | age, median (IQR) | ischemic / ICH / SAH % | stroke code primary % |
|---|---:|---:|---:|---|---|---:|
| All strokes | 5,503 | 83.7 | 97.3 | 69 (57-80) | 45 / 42 / 13 | 69 |
| All non-strokes | 59,888 | 22.0 | 99.0 | 66 (54-77) | - | - |
| Strokes caught by MM-Trans and missed by both tabular models | 1,444 | 92.7 | 96.4 | 65 (52-78) | 37 / 45 / 18 | 76 |
| Text-only false alarms that MM-Trans does not raise | 181 | 87.8 | 96.7 | 67 (53-80) | - | - |
| Strokes missed by all five models | 898 | 39.6 | 98.9 | 67 (55-77) | 73 / 19 / 8 | 10 |
| MM-Trans false positives, recalibrated probability >= 0.5 | 648 | 86.4 | 97.1 | 70 (57-80) | - | - |
