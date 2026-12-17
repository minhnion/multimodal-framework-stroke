# Hyperparameters and compute

## Configuration in force (`src/stroke_exp/config.py`)

- Seed: 42 (+ fold; seed s > 0 adds 1000 s). Selection tie on validation AUC: 0.002.
- FT-Transformer baseline: d_token = 192, n_blocks = 3, n_heads = 8, attention_dropout = 0.2, ffn_dropout = 0.1, residual_dropout = 0.0.
- Fusion models: d_model = 256, n_heads = 4, attention_dropout = 0.1, head_hidden = 256, head_dropout = 0.2, mmtrans_layers = 2, text_dropout = 0.1, mlp_hidden = 256, mlp_cat_embedding = 8, mlp_dropout = 0.1, mlp_out = 192.
- Neural training: lr = 0.0001, weight_decay = 0.01, batch_size = 12, max_epochs = 10, patience = 3, warmup_frac = 0.1, grad_clip = 1.0, num_workers = 6, eval_batch_size = 8.
- Modality dropout (E6): full = 0.55, no_clinical = 0.15, no_radiology = 0.15, no_text = 0.15.
- Late fusion weights searched: 0.0-1.0 in steps of 0.05.
- Text encoders (frozen): ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT, max 512 tokens); ClinicalLongformer (yikuan8/Clinical-Longformer, max 1024 tokens); BioClinicalModernBERT (thomas-sounack/BioClinical-ModernBERT-base, max 1024 tokens); ClinicalModernBERT (Simonlee711/Clinical_ModernBERT, max 1024 tokens). Fusion encoder: BioClinicalModernBERT.
- TF-IDF: min_df = 5, max_features = 200000, ngram_range = (1, 2), sublinear_tf = True; SVD dimensions: 256.

### Grids of the classical models

| Model | Grid |
|---|---|
| lr | C = [0.001, 0.01, 0.1, 1.0, 10.0] |
| svm | gamma = [0.005, 0.02, 0.05], C = [0.01, 0.1, 1.0] |
| rf | max_features = ['sqrt', 0.5], min_samples_leaf = [1, 5, 20] |
| xgboost | max_depth = [3, 5, 7], learning_rate = [0.03, 0.1], min_child_weight = [1, 5] |
| lightgbm | num_leaves = [15, 31, 63], learning_rate = [0.03, 0.1], min_child_samples = [20, 100] |
| catboost | depth = [4, 6, 8], learning_rate = [0.03, 0.1], l2_leaf_reg = [3, 10] |
| tfidf_lr | C = [0.25, 1.0, 4.0, 16.0] |
| tfidf_tab_lr | C = [0.25, 1.0, 4.0, 16.0], tab_weight = [0.1, 0.3, 1.0] |

## Selected grid point per fold (classical models, chosen on validation AUC)

| Experiment | Fold | Selected |
|---|---:|---|
| lr | 0 | C = 1.0 |
| lr | 1 | C = 0.01 |
| lr | 2 | C = 0.01 |
| lr | 3 | C = 0.01 |
| lr | 4 | C = 0.01 |
| svm | 0 | gamma = 0.02, C = 1.0 |
| svm | 1 | gamma = 0.02, C = 0.1 |
| svm | 2 | gamma = 0.05, C = 0.1 |
| svm | 3 | gamma = 0.005, C = 1.0 |
| svm | 4 | gamma = 0.05, C = 0.1 |
| rf | 0 | max_features = sqrt, min_samples_leaf = 1 |
| rf | 1 | max_features = 0.5, min_samples_leaf = 5 |
| rf | 2 | max_features = sqrt, min_samples_leaf = 1 |
| rf | 3 | max_features = sqrt, min_samples_leaf = 5 |
| rf | 4 | max_features = sqrt, min_samples_leaf = 1 |
| xgboost | 0 | max_depth = 5, learning_rate = 0.03, min_child_weight = 5 |
| xgboost | 1 | max_depth = 5, learning_rate = 0.1, min_child_weight = 1 |
| xgboost | 2 | max_depth = 7, learning_rate = 0.03, min_child_weight = 5 |
| xgboost | 3 | max_depth = 7, learning_rate = 0.03, min_child_weight = 5 |
| xgboost | 4 | max_depth = 5, learning_rate = 0.03, min_child_weight = 1 |
| lightgbm | 0 | num_leaves = 31, learning_rate = 0.1, min_child_samples = 100 |
| lightgbm | 1 | num_leaves = 63, learning_rate = 0.03, min_child_samples = 100 |
| lightgbm | 2 | num_leaves = 31, learning_rate = 0.03, min_child_samples = 100 |
| lightgbm | 3 | num_leaves = 31, learning_rate = 0.03, min_child_samples = 100 |
| lightgbm | 4 | num_leaves = 15, learning_rate = 0.1, min_child_samples = 100 |
| catboost | 0 | depth = 4, learning_rate = 0.1, l2_leaf_reg = 10 |
| catboost | 1 | depth = 8, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost | 2 | depth = 6, learning_rate = 0.1, l2_leaf_reg = 10 |
| catboost | 3 | depth = 8, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost | 4 | depth = 4, learning_rate = 0.1, l2_leaf_reg = 10 |
| catboost_flags | 0 | depth = 6, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost_flags | 1 | depth = 8, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost_flags | 2 | depth = 6, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost_flags | 3 | depth = 8, learning_rate = 0.03, l2_leaf_reg = 3 |
| catboost_flags | 4 | depth = 8, learning_rate = 0.03, l2_leaf_reg = 10 |
| tfidf_lr | 0 | C = 4.0 |
| tfidf_lr | 1 | C = 4.0 |
| tfidf_lr | 2 | C = 1.0 |
| tfidf_lr | 3 | C = 1.0 |
| tfidf_lr | 4 | C = 1.0 |
| tfidf_tab_lr | 0 | C = 4.0, tab_weight = 1.0 |
| tfidf_tab_lr | 1 | C = 4.0, tab_weight = 0.1 |
| tfidf_tab_lr | 2 | C = 1.0, tab_weight = 1.0 |
| tfidf_tab_lr | 3 | C = 1.0, tab_weight = 0.1 |
| tfidf_tab_lr | 4 | C = 1.0, tab_weight = 1.0 |
| catboost_tfidf | 0 | depth = 4, learning_rate = 0.1, l2_leaf_reg = 10 |
| catboost_tfidf | 1 | depth = 4, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost_tfidf | 2 | depth = 6, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost_tfidf | 3 | depth = 4, learning_rate = 0.03, l2_leaf_reg = 3 |
| catboost_tfidf | 4 | depth = 4, learning_rate = 0.03, l2_leaf_reg = 3 |
| catboost_tfidf_mdrop | 0 | depth = 4, learning_rate = 0.1, l2_leaf_reg = 3 |
| catboost_tfidf_mdrop | 1 | depth = 4, learning_rate = 0.03, l2_leaf_reg = 3 |
| catboost_tfidf_mdrop | 2 | depth = 4, learning_rate = 0.03, l2_leaf_reg = 10 |
| catboost_tfidf_mdrop | 3 | depth = 6, learning_rate = 0.03, l2_leaf_reg = 3 |
| catboost_tfidf_mdrop | 4 | depth = 4, learning_rate = 0.03, l2_leaf_reg = 3 |

## Best epoch per run (neural models, highest validation AUC)

| Experiment | Runs | Mean best epoch | Range |
|---|---:|---:|---|
| tabnet | 15 | 45.9 | 11-95 |
| tabtransformer | 15 | 8.0 | 4-10 |
| ft_transformer | 15 | 7.2 | 3-10 |
| strokeformer | 15 | 9.3 | 8-10 |
| text_clinicalbert | 15 | 7.9 | 5-10 |
| text_longformer | 15 | 4.8 | 3-7 |
| text_bioclinicalmodernbert | 15 | 5.9 | 1-9 |
| text_clinicalmodernbert | 15 | 6.7 | 3-10 |
| concat | 15 | 8.9 | 6-10 |
| crossattn | 15 | 5.6 | 3-9 |
| medfuse | 15 | 8.1 | 4-10 |
| mmtrans | 15 | 5.5 | 2-8 |
| text_bioclinicalmodernbert_clinical | 15 | 5.7 | 3-10 |
| text_bioclinicalmodernbert_radiology | 15 | 6.2 | 2-10 |
| crossattn_clinical | 15 | 5.5 | 3-7 |
| crossattn_radiology | 15 | 7.6 | 5-10 |
| mmtrans_clinical | 15 | 4.9 | 3-7 |
| mmtrans_radiology | 15 | 7.1 | 4-9 |
| crossattn_mdrop | 15 | 7.6 | 5-10 |
| mmtrans_mdrop | 15 | 8.1 | 5-10 |
| mmtrans_tabrand | 5 | 4.8 | 4-6 |
| mmtrans_tabmlp | 5 | 5.6 | 4-8 |
| concat_attnpool | 5 | 5.8 | 4-9 |

## Training time

Sum of the runs' wall-clock seconds (training, selection and prediction). Neural models ran on shared A30 GPUs next to other users' jobs, so times are upper bounds; classical models ran on the CPU.

| Experiment | Family | Runs | Total hours | Minutes per run |
|---|---|---:|---:|---:|
| lr | classic | 5 | 0.0 | 0.1 |
| svm | classic | 5 | 0.7 | 8.3 |
| rf | classic | 5 | 0.1 | 1.0 |
| xgboost | classic | 5 | 0.0 | 0.2 |
| lightgbm | classic | 5 | 0.0 | 0.2 |
| catboost | classic | 5 | 0.2 | 2.2 |
| tabnet | tabnet | 15 | 1.1 | 4.5 |
| tabtransformer | tabular_nn | 15 | 3.0 | 12.1 |
| ft_transformer | tabular_nn | 15 | 2.2 | 8.8 |
| strokeformer | tabular_nn | 15 | 4.3 | 17.4 |
| text_clinicalbert | text_nn | 15 | 2.5 | 10.1 |
| text_longformer | text_nn | 15 | 3.0 | 12.2 |
| text_bioclinicalmodernbert | text_nn | 15 | 3.9 | 15.5 |
| text_clinicalmodernbert | text_nn | 15 | 4.4 | 17.6 |
| catboost_flags | classic_text | 5 | 0.3 | 3.8 |
| tfidf_lr | classic_text | 5 | 0.4 | 4.6 |
| tfidf_tab_lr | classic_text | 5 | 1.5 | 18.4 |
| catboost_tfidf | classic_text | 5 | 1.0 | 12.1 |
| concat | fusion_nn | 15 | 7.8 | 31.4 |
| crossattn | fusion_nn | 15 | 6.6 | 26.4 |
| medfuse | fusion_nn | 15 | 8.0 | 31.9 |
| mmtrans | fusion_nn | 15 | 18.6 | 74.5 |
| text_bioclinicalmodernbert_clinical | text_nn | 15 | 4.5 | 18.2 |
| text_bioclinicalmodernbert_radiology | text_nn | 15 | 3.8 | 15.3 |
| crossattn_clinical | fusion_nn | 15 | 6.7 | 26.7 |
| crossattn_radiology | fusion_nn | 15 | 7.2 | 28.8 |
| mmtrans_clinical | fusion_nn | 15 | 17.2 | 68.7 |
| mmtrans_radiology | fusion_nn | 15 | 14.3 | 57.0 |
| crossattn_mdrop | fusion_nn | 15 | 10.9 | 43.6 |
| mmtrans_mdrop | fusion_nn | 15 | 17.6 | 70.6 |
| mmtrans_tabrand | fusion_nn | 5 | 5.7 | 68.5 |
| mmtrans_tabmlp | fusion_nn | 5 | 5.0 | 59.5 |
| concat_attnpool | fusion_nn | 5 | 2.9 | 35.1 |
| catboost_tfidf_mdrop | classic_text | 5 | 2.1 | 24.6 |

Total: 168 hours, of which neural (GPU) 161 hours.

