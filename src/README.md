# Experiments (phase 2)

Models, training, evaluation and analyses for the reproduction of *A Cross-Attention Multimodal
Framework for Stroke Prediction*. The design and every deviation from the paper are in
[`../specs/02-experiments.md`](../specs/02-experiments.md). The data comes from `../data-builder`.

Environment: `PYTHONNOUSERSITE=1 /mnt/disk1/aiotlab/envs/mimiciv/bin/python` (torch, transformers,
scikit-learn, xgboost, lightgbm, catboost, shap, pytorch-tabnet). Hugging Face models are cached in
`data/hf_cache`. The official Strokeformer code and checkpoint are in `../third_party/Strokeformer`
(used unchanged).

```
python src/run.py encode --encoder bioclinicalmodernbert --variant both   # frozen encoder states -> data/text_cache (int8)
python src/run.py stage --encoder bioclinicalmodernbert --variant both    # copy to /dev/shm before training (--drop after)
python src/run.py train --group classic --device cuda                  # groups: classic, tabular_dl, text, fusion, late, all
python src/run.py train --exp crossattn --folds 0
python src/run.py report                                               # results/tables/results.md
python src/run.py analyze --what subgroups,shap,attention
cd src && python -m pytest                                             # tests (synthetic data, CPU)
```

| Module | Content |
|---|---|
| `stroke_exp/config.py` | paths, encoders, all hyperparameters |
| `stroke_exp/data.py` | cohort and fold loading, per-fold tabular preprocessing, class weights |
| `stroke_exp/textenc.py` | model text -> token ids (per-stream budget) -> frozen encoder states on disk |
| `stroke_exp/strokeformer.py` | official Strokeformer: import, checkpoint loading, frozen blocks, encoder wrapper |
| `stroke_exp/models.py` | FT-Transformer, TabTransformer, text-only head, fusion models (Strokeformer tabular branch) |
| `stroke_exp/train.py` | datasets, weighted-BCE training loop |
| `stroke_exp/classic.py` | LR, SVM, RF, XGBoost, LightGBM, CatBoost with grid search |
| `stroke_exp/runner.py` | experiment registry, per-fold runs, late fusion weights, prediction files |
| `stroke_exp/metrics.py` | metrics, threshold, cluster bootstrap, DeLong |
| `stroke_exp/report.py` | tables, validation-based model selection, DeLong and bootstrap comparisons |
| `stroke_exp/analysis.py` | subgroups and modality removal, SHAP, attention case studies |
