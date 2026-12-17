# Modality attribution (E10)

Two-player Shapley values of the text streams, the tabular input always present (specs/03, Step 7 protocol). v(S) is the model's logit with the streams in S; the four coalitions are the E6 predictions (full text, radiology removed, clinical removed, both removed) of the dropout-trained models, all test rows of the 5 folds, averaged over seeds. φ_clinical + φ_radiology = v(full) − v(no text); v(no text) is the prediction from the tabular input alone. Units: logit.

## Mean values by class and text availability

| Model | Class | Text | n | v(no text) | v(full) | φ clinical | φ radiology | share of \|φ\| on radiology |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MM-Trans (early fusion), modality dropout | stroke | all | 5,503 | -0.780 | +3.596 | +1.797 | +2.578 | 0.531 |
| MM-Trans (early fusion), modality dropout | stroke | both streams | 4,461 | -0.543 | +4.474 | +1.997 | +3.019 | 0.568 |
| MM-Trans (early fusion), modality dropout | stroke | no radiology report | 895 | -2.033 | -0.938 | +1.095 | -0.000 | 0.000 |
| MM-Trans (early fusion), modality dropout | stroke | no clinical text | 147 | -0.339 | +4.543 | -0.000 | +4.882 | 1.000 |
| MM-Trans (early fusion), modality dropout | non-stroke | all | 59,888 | -2.975 | -4.293 | -1.243 | -0.076 | 0.147 |
| MM-Trans (early fusion), modality dropout | non-stroke | both streams | 12,572 | -2.211 | -3.167 | -0.635 | -0.321 | 0.496 |
| MM-Trans (early fusion), modality dropout | non-stroke | no radiology report | 46,721 | -3.187 | -4.608 | -1.422 | +0.000 | 0.000 |
| MM-Trans (early fusion), modality dropout | non-stroke | no clinical text | 595 | -2.490 | -3.350 | -0.000 | -0.860 | 1.000 |
| Cross-attention fusion (paper), modality dropout | stroke | all | 5,503 | -1.079 | +3.576 | +1.885 | +2.771 | 0.539 |
| Cross-attention fusion (paper), modality dropout | stroke | both streams | 4,461 | -0.867 | +4.457 | +2.075 | +3.249 | 0.574 |
| Cross-attention fusion (paper), modality dropout | stroke | no radiology report | 895 | -2.211 | -0.965 | +1.248 | -0.002 | 0.001 |
| Cross-attention fusion (paper), modality dropout | stroke | no clinical text | 147 | -0.647 | +4.504 | -0.002 | +5.153 | 1.000 |
| Cross-attention fusion (paper), modality dropout | non-stroke | all | 59,888 | -3.093 | -4.167 | -1.051 | -0.023 | 0.140 |
| Cross-attention fusion (paper), modality dropout | non-stroke | both streams | 12,572 | -2.430 | -3.062 | -0.552 | -0.080 | 0.463 |
| Cross-attention fusion (paper), modality dropout | non-stroke | no radiology report | 46,721 | -3.277 | -4.477 | -1.198 | -0.002 | 0.001 |
| Cross-attention fusion (paper), modality dropout | non-stroke | no clinical text | 595 | -2.665 | -3.174 | -0.002 | -0.507 | 0.998 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | stroke | all | 5,503 | +0.348 | +2.531 | +0.703 | +1.479 | 0.588 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | stroke | both streams | 4,461 | +0.494 | +3.083 | +0.845 | +1.744 | 0.627 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | stroke | no radiology report | 895 | -0.414 | -0.298 | +0.116 | +0.000 | 0.000 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | stroke | no clinical text | 147 | +0.570 | +3.000 | +0.000 | +2.430 | 1.000 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | non-stroke | all | 59,888 | -1.005 | -2.143 | -1.107 | -0.031 | 0.145 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | non-stroke | both streams | 12,572 | -0.430 | -0.948 | -0.400 | -0.118 | 0.563 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | non-stroke | no radiology report | 46,721 | -1.164 | -2.476 | -1.312 | +0.000 | 0.000 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | non-stroke | no clinical text | 595 | -0.649 | -1.246 | +0.000 | -0.597 | 1.000 |

## Strokes by subtype

| Model | Subtype | n | v(no text) | φ clinical | φ radiology |
|---|---|---:|---:|---:|---:|
| MM-Trans (early fusion), modality dropout | ich | 2,306 | -0.406 | +2.220 | +2.911 |
| MM-Trans (early fusion), modality dropout | ischemic | 2,469 | -1.060 | +1.245 | +2.184 |
| MM-Trans (early fusion), modality dropout | sah | 728 | -1.013 | +2.330 | +2.856 |
| Cross-attention fusion (paper), modality dropout | ich | 2,306 | -0.731 | +2.331 | +3.143 |
| Cross-attention fusion (paper), modality dropout | ischemic | 2,469 | -1.317 | +1.304 | +2.345 |
| Cross-attention fusion (paper), modality dropout | sah | 728 | -1.375 | +2.442 | +3.036 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | ich | 2,306 | +0.559 | +0.814 | +1.721 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | ischemic | 2,469 | +0.160 | +0.641 | +1.164 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | sah | 728 | +0.318 | +0.566 | +1.781 |

## Check: an absent stream adds nothing

A row without a radiology report has the same input with and without the radiology stream, so its φ radiology is 0 up to the encoder's batch arithmetic; likewise φ clinical without clinical text.

| Model | max \|φ radiology\|, no report | max \|φ clinical\|, no clinical text |
|---|---:|---:|
| MM-Trans (early fusion), modality dropout | 3.68e-02 | 2.29e-02 |
| Cross-attention fusion (paper), modality dropout | 2.93e-02 | 1.39e-02 |
| CatBoost, tabular + TF-IDF SVD, modality dropout | 0.00e+00 | 0.00e+00 |
