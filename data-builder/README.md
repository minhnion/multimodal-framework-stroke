# data-builder

Builds the two datasets of the reproduction from raw PhysioNet files:

- `data/processed/mimic_stroke/`: MIMIC-IV 3.1 + MIMIC-IV-Note 2.2 ICU admissions, stroke vs non-stroke,
  31 tabular features, clinical and radiology text, 5 patient-grouped CV folds.
- `data/processed/eicu_stroke/`: eICU-CRD 2.0 external test cohort, same features, no text.

Every rule and the reason for it is in [specs/01-data-build.md](../specs/01-data-build.md).

## Run

Use the `mimiciv` conda env with user site-packages off (only pandas, numpy and scikit-learn are needed):

```bash
export PYTHONNOUSERSITE=1
PY=/mnt/disk1/aiotlab/envs/mimiciv/bin/python

$PY data-builder/build.py all                 # MIMIC then eICU, about 30 minutes the first time
$PY data-builder/build.py mimic               # or one source
$PY data-builder/build.py eicu --raw-root /path/to/physionet.org/files
```

Slow extractions (chartevents, labevents, notes, eICU vitals) are cached in `data/cache/`; a rerun with
the same cohort reuses them. `--no-cache` ignores the cache. The command exits non-zero if an automatic
check in `build_report.md` fails.

## Test

```bash
cd data-builder && $PY -m pytest
```

Unit tests cover the ICD rules, text cleaning and section extraction, the neuro-imaging filter, feature
aggregation and the splits. End-to-end tests build both cohorts from a small synthetic raw tree
(`tests/synthetic_raw.py`) whose rows each exercise one rule: time-window edges, results stored after
the cutoff, later admissions, addenda, second ICU stays, exclusions.

## Layout

```
build.py                 command line, writes outputs and reports
stroke_data/config.py    windows, item ids, feature list, ranges
stroke_data/codes.py     stroke label and comorbidity ICD rules
stroke_data/text.py      cleaning, discharge sections, neuro-imaging filter, model input string
stroke_data/features.py  aggregation, plausibility filter, BMI, race groups
stroke_data/mimic.py     MIMIC-IV pipeline
stroke_data/eicu.py      eICU pipeline
stroke_data/splits.py    patient-grouped stratified folds
stroke_data/report.py    statistics and checks
```
