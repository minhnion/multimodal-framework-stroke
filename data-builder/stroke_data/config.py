"""Constants shared by the MIMIC-IV and eICU builders.

Every choice the paper leaves open is fixed here, so the two builders and the
tests read the same values. specs/01-data-build.md explains each choice.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_RAW_ROOT = Path(
    "/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/raw/physionet.org/files"
)

# Observation window: features and text must exist by ICU admission + 24 h.
OBSERVATION_HOURS = 24
# Labs and radiology may also come from the ED / ward period before the ICU,
# at most this many hours before ICU admission and never before hospital arrival.
PRE_ICU_LOOKBACK_HOURS = 24

# A text stream counts as present only with at least this many words of content.
MIN_TEXT_WORDS = 3

CLINICAL_PLACEHOLDER = "no clinical history"
RADIOLOGY_PLACEHOLDER = "no radiology report"
MASK_TOKEN = "[MASK]"
SEP_TOKEN = "[SEP]"

N_FOLDS = 5
VAL_FRACTION = 0.125
SPLIT_SEED = 42

# Strict views (specs/03, E2): what is known at T0 + h, for each horizon h in hours.
STRICT_HORIZONS = (6, 12, 24)
# Temporal split (specs/03, E7): train and validate on earlier anchor-year groups, test on these.
TEMPORAL_TEST_PERIODS = ("2017 - 2019",)

# The 31 tabular features of the paper: 23 continuous and 8 categorical.
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "sbp_max",
    "sbp_mean",
    "dbp_max",
    "dbp_mean",
    "hr_max",
    "hr_mean",
    "hr_min",
    "spo2_min",
    "spo2_mean",
    "gcs_motor_min",
    "gcs_verbal_min",
    "gcs_eye_min",
    "gcs_motor_max",
    "glucose_max",
    "glucose_min",
    "glucose_mean",
    "inr_max",
    "pt_max",
    "hemoglobin_min",
    "platelet_min",
    "troponin_t_max",
]
CATEGORICAL_FEATURES = [
    "race",
    "gender",
    "hypertension",
    "atrial_fibrillation",
    "diabetes",
    "smoking_history",
    "ischemic_heart_disease",
    "ecg_af_24h",
]
COMORBIDITIES = [
    "hypertension",
    "atrial_fibrillation",
    "diabetes",
    "smoking_history",
    "ischemic_heart_disease",
]

# Which aggregate of which measurement makes each numeric feature.
AGGREGATES = {
    "sbp": ["max", "mean"],
    "dbp": ["max", "mean"],
    "hr": ["max", "mean", "min"],
    "spo2": ["min", "mean"],
    "gcs_motor": ["min", "max"],
    "gcs_verbal": ["min"],
    "gcs_eye": ["min"],
    "glucose": ["max", "min", "mean"],
    "inr": ["max"],
    "pt": ["max"],
    "hemoglobin": ["min"],
    "platelet": ["min"],
    "troponin_t": ["max"],
}

# Physiologically plausible ranges; values outside are treated as entry errors.
PLAUSIBLE_RANGES = {
    "hr": (1, 300),
    "sbp": (20, 300),
    "dbp": (5, 250),
    "spo2": (10, 100),
    "gcs_eye": (1, 4),
    "gcs_verbal": (1, 5),
    "gcs_motor": (1, 6),
    "glucose": (10, 2000),
    "inr": (0.2, 25),
    "pt": (5, 250),
    "hemoglobin": (1, 25),
    "platelet": (1, 2500),
    "troponin_t": (0, 100),
    "weight_kg": (20, 400),
    "height_cm": (100, 250),
    "bmi": (10, 80),
    "age": (18, 120),
}

RACE_GROUPS = ["WHITE", "BLACK", "HISPANIC", "ASIAN", "OTHER", "UNKNOWN"]


@dataclass(frozen=True)
class RawPaths:
    root: Path = DEFAULT_RAW_ROOT

    @property
    def mimic_hosp(self) -> Path:
        return self.root / "mimiciv" / "3.1" / "hosp"

    @property
    def mimic_icu(self) -> Path:
        return self.root / "mimiciv" / "3.1" / "icu"

    @property
    def mimic_note(self) -> Path:
        return self.root / "mimic-iv-note" / "2.2" / "note"

    @property
    def eicu(self) -> Path:
        return self.root / "eicu-crd" / "2.0"


# ---------------------------------------------------------------- MIMIC-IV items
MIMIC_CHART_ITEMS = {
    "hr": [220045],
    "sbp": [220050, 220179, 225309],
    "dbp": [220051, 220180, 225310],
    "spo2": [220277],
    "gcs_eye": [220739],
    "gcs_verbal": [223900],
    "gcs_motor": [223901],
    "glucose": [220621, 225664, 226537],
    "weight_kg": [226512, 224639],
    "height_cm": [226730],
    "height_in": [226707],
    "rhythm": [220048],
}
MIMIC_LAB_ITEMS = {
    "glucose": [50931, 50809],
    "inr": [51237],
    "pt": [51274],
    "hemoglobin": [51222, 50811],
    "platelet": [51265],
    "troponin_t": [51003],
}
# Rhythm values that mean atrial fibrillation on the bedside monitor.
MIMIC_AF_RHYTHM_PREFIX = "AF"

# ---------------------------------------------------------------- eICU names
EICU_LAB_NAMES = {
    "glucose": ["glucose", "bedside glucose"],
    "inr": ["PT - INR"],
    "pt": ["PT"],
    "hemoglobin": ["Hgb"],
    "platelet": ["platelets x 1000"],
    "troponin_t": ["troponin - T"],
}
EICU_PERIODIC_COLUMNS = {
    "heartrate": "hr",
    "sao2": "spo2",
    "systemicsystolic": "sbp",
    "systemicdiastolic": "dbp",
}
EICU_APERIODIC_COLUMNS = {
    "noninvasivesystolic": "sbp",
    "noninvasivediastolic": "dbp",
}
EICU_NURSE_LABELS = {
    ("Heart Rate", "Heart Rate"): "hr",
    ("O2 Saturation", "O2 Saturation"): "spo2",
    ("Non-Invasive BP", "Non-Invasive BP Systolic"): "sbp",
    ("Non-Invasive BP", "Non-Invasive BP Diastolic"): "dbp",
    ("Invasive BP", "Invasive BP Systolic"): "sbp",
    ("Invasive BP", "Invasive BP Diastolic"): "dbp",
    ("Glasgow coma score", "Eyes"): "gcs_eye",
    ("Glasgow coma score", "Verbal"): "gcs_verbal",
    ("Glasgow coma score", "Motor"): "gcs_motor",
}
EICU_STROKE_DX_PREFIX = "neurologic|disorders of vasculature|stroke"
EICU_AF_DX_PATTERN = r"arrhythmias\|atrial fibrillation"
