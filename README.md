# Multimodal framework for stroke prediction: a reproduction

This repository reproduces *A Cross-Attention Multimodal Framework for Stroke Prediction*
(paper: [docs/](docs/A_Cross_Attention_Multimodal_Framework_for_Stroke_Prediction.pdf)). The task is to
predict stroke in ICU admissions from tabular data (31 features) and free text (clinical and radiology
notes). Tabular models, text models and several fusion methods are compared under one validation-only
protocol.

The reproduction does not take the paper's numbers or its original code on trust. The data is rebuilt
from the raw PhysioNet files. Each design choice is made on validation data. The paper is followed where
it is explicit and workable, and every deviation is written down with its reason:

- [specs/01-data-build.md](specs/01-data-build.md): cohort, label, features, text, splits.
- [specs/02-experiments.md](specs/02-experiments.md): models, training, evaluation, analyses.

## Status (2026-12-06)

| Part | State |
|---|---|
| Data build (MIMIC-IV cohort, eICU external cohort) | done |
| Table 3: text-only models, choice of the fusion text encoder | done: BioClinical-ModernBERT |
| Table 2: tabular, text and fusion models, choice of the main method | done: MM-Trans (early fusion) |
| Tables 4-5 (ablations, text streams), analyses (SHAP, attention) | not yet run on the main method |
| Table 6 (eICU external validation) | opened 2026-12-16 (`PREDICT_EICU = True`), E6 in specs/03 |

The current results are in [results/tables/results.md](results/tables/results.md). An earlier, superseded run
is archived in [results_frozen_v1/](results_frozen_v1/README.md) for reference only.

## Repository layout

```
data-builder/        phase 1: builds the cohorts from raw PhysioNet files (own README)
src/                 phase 2: models, training, evaluation, analyses (own README)
  run.py             command line for phase 2
  stroke_exp/        library code; all hyperparameters in stroke_exp/config.py
specs/               design documents, one per phase
third_party/         the official Strokeformer code and checkpoint (not committed, see below)
results/             metric files (.json) and tables are committed; weights and predictions are not
results_frozen_v1/   archived first run
docs/                the paper
data/                not committed: raw-derived data, caches, logs
```

## Requirements

- Access to the PhysioNet databases. Each needs credentialed access and a signed data use agreement:
  - [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) (`hosp`, `icu`)
  - [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/) (`discharge`, `radiology`, `radiology_detail`)
  - [eICU-CRD 2.0](https://physionet.org/content/eicu-crd/2.0/)
- Python 3.10 and the packages in [requirements.txt](requirements.txt). The versions listed there are the tested ones.
- One CUDA GPU for the text encoders and the neural models. The runs used NVIDIA A30 (24 GB) cards.
- Disk: about 20-27 GB per text-state store, one store per (encoder, text variant). Table 3 needs the four
  encoders. Training is much faster with the store copied to RAM (`/dev/shm`), so RAM must hold one store.

## Setup

1. Create the environment:

   ```bash
   conda create -n stroke python=3.10
   conda activate stroke
   pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
   pip install -r requirements.txt
   export PYTHONNOUSERSITE=1    # keep packages in ~/.local out of the environment
   ```

   On the lab server, the environment already exists: use
   `PYTHONNOUSERSITE=1 /mnt/disk1/aiotlab/envs/mimiciv/bin/python` in place of `python` below.

2. Get the official Strokeformer code and checkpoint (Cao et al., PLOS ONE 2025). It is used unchanged:

   ```bash
   git clone https://github.com/jhc050998/Strokeformer.git third_party/Strokeformer
   git -C third_party/Strokeformer checkout 55cc3a8
   md5sum third_party/Strokeformer/modelBest/selected_layers.pth   # expected ab0abdd3a58ba7a0d7cab256e318476c
   ```

3. Download the raw PhysioNet files. The builder expects this layout under one root folder:

   ```
   <raw-root>/mimiciv/3.1/{hosp,icu}/
   <raw-root>/mimic-iv-note/2.2/note/
   <raw-root>/eicu-crd/2.0/
   ```

Hugging Face models download on first use to `data/hf_cache/`.

## How to run

Run all commands from the repository root. Each step writes its output to disk, so a step can be rerun on
its own.

### 1. Build the data (phase 1)

```bash
python data-builder/build.py all --raw-root /path/to/physionet.org/files   # about 30 min the first time
```

Outputs, in `data/processed/{mimic_stroke,eicu_stroke}/`:
- `cohort.pkl` (or `cohort.csv`): one row per admission, with label, features, text and fold;
- `splits.json`: the 5 folds;
- `feature_spec.json`: the role of each column;
- `build_report.md`: cohort flow and statistics.

The command exits non-zero if an automatic check in `build_report.md` fails. Slow extractions are cached in
`data/cache/`; pass `--no-cache` to rebuild from raw. To build a single source, use
`build.py mimic` or `build.py eicu`.

### 2. Encode the text (phase 2)

Every text encoder is frozen. Its last-layer states are therefore computed once and stored as int8
in `data/text_cache/`:

```bash
python src/run.py encode --encoder bioclinicalmodernbert --variant both
```

- Encoders: `clinicalbert`, `longformer`, `bioclinicalmodernbert`, `clinicalmodernbert`.
- Variants: `both`, `clinical`, `radiology`. Table 2 and Table 3 only need `both`.
- `text_<encoder>` experiments need the store of their own encoder. Fusion and late-fusion experiments need
  the store of the main encoder (`MAIN_ENCODER` in `src/stroke_exp/config.py`).

### 3. Train

Before training on a store, copy it to RAM. From the shared HDD an epoch takes about 100 min; from RAM it
takes about 2.5 min.

```bash
python src/run.py stage --encoder bioclinicalmodernbert --variant both   # copy to /dev/shm/stroke_text_cache
python src/run.py train --group classic                    # groups: classic, tabular_dl, text, fusion, late, all
python src/run.py train --exp crossattn --folds 0,1        # one experiment, some folds
python src/run.py stage --encoder bioclinicalmodernbert --variant both --drop   # free the RAM afterwards
```

- The staging folder can be changed with `STROKE_STAGE_DIR`.
- Train the four `text_*` models before the fusion models: the fusion encoder is chosen from them (Table 3).
  The `report` step warns if the encoder chosen on validation differs from `MAIN_ENCODER`.
- Late-fusion experiments reuse the predictions of their two members, so they run after them.
- Folds that already have a result are skipped; `--force` reruns them. Do not give the same fold to two
  processes at once.
- `--device` (default `cuda`) applies to the neural models and TabNet. The classic models always run on CPU.

Experiment names (the groups expand to these):

| Group | Experiments |
|---|---|
| `classic` | `lr`, `svm`, `rf`, `xgboost`, `lightgbm`, `catboost` |
| `tabular_dl` | `tabnet`, `tabtransformer`, `ft_transformer`, `strokeformer` |
| `text` | `text_clinicalbert`, `text_longformer`, `text_bioclinicalmodernbert`, `text_clinicalmodernbert` |
| `fusion` | `concat`, `crossattn`, `medfuse`, `mmtrans` |
| `late` | `late_strokeformer_bioclinicalmodernbert`, `late_catboost_bioclinicalmodernbert` |

Outputs, per experiment and fold:
- `results/predictions/<exp>/fold<k>.json`: threshold, metrics, training history, hyperparameters;
- `results/predictions/<exp>/fold<k>.pkl`: per-row probabilities (seed s > 0 in `<exp>/seed<s>/`, from
  `train --seed s`);
- `results/checkpoints/<exp>/fold<k>.pt`: weights.

### 4. Report and analyses

```bash
python src/run.py report                                    # results/tables/results.md and summary.json
python src/run.py evaluate                                  # calibration, operating points, decision curves, subgroups
python src/run.py analyze --what subgroups,shap,attention   # results/tables/*.md, results/figures/*.png
python src/run.py explain --what modality,tabular,text,cases   # step 7 (E10-E13, specs/03); per-row files in results/analysis/
python src/run.py supplement   # supplement material (CPU): predictors, flow diagram, analysis sets, eICU hospitals, hyperparameters
```

The report gives the following:
- Tables 1-3;
- the choice of the text encoder and of the main method, made on validation only;
- DeLong tests and bootstrap CIs against the reference model;
- every finished model.

### 5. Tests

Both test suites run on synthetic data, on CPU:

```bash
(cd data-builder && python -m pytest)
(cd src && python -m pytest)
```

## Evaluation protocol in brief

- 5 patient-grouped folds. In each fold, training uses the train part. Hyperparameters, checkpoints and
  thresholds are chosen on the val part. The test part is used only for reporting.
- The data keeps the natural stroke rate (8.4%). Class imbalance is handled with balanced class weights.
- The decision threshold is the one that maximises F1 on validation.
- Metrics: AUC (primary), AUPRC, F1, recall, precision, accuracy, specificity. Each is given as mean ± sd
  over the test folds. A pooled AUC with a patient-level bootstrap CI is also given.
- Model selection uses the mean validation AUC. Differences below 0.002 count as ties, broken by
  validation AUPRC.

## Data privacy

MIMIC-IV and eICU are under the PhysioNet credentialed data use agreement. The following must not be
committed or shared, and `.gitignore` excludes them:
- anything under `data/`;
- model weights;
- per-patient predictions (`*.pkl`);
- per-patient analysis files.

Do not paste patient-level data or note text into issues or external services.
