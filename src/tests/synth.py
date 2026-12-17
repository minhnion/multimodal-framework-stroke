"""A small synthetic processed-data tree with the same files and columns as the real build, plus
token stores made with a tiny random BERT, so the whole pipeline runs in seconds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["age", "bmi", "sbp_max", "sbp_mean", "dbp_max", "dbp_mean", "hr_max", "hr_mean", "hr_min", "spo2_min",
           "spo2_mean", "gcs_motor_min", "gcs_verbal_min", "gcs_eye_min", "gcs_motor_max", "glucose_max",
           "glucose_min", "glucose_mean", "inr_max", "pt_max", "hemoglobin_min", "platelet_min", "troponin_t_max"]
CATEGORICAL = ["race", "gender", "hypertension", "atrial_fibrillation", "diabetes", "smoking_history",
               "ischemic_heart_disease", "ecg_af_24h"]


def _cohort(n: int, rng, with_text: bool, id0: int) -> pd.DataFrame:
    n_pat = int(n * 0.8)
    subject = rng.integers(0, n_pat, n) + id0
    stroke = (rng.random(n) < 0.25).astype(int)
    df = pd.DataFrame({"subject_id": subject, "hadm_id": np.arange(n) + id0 * 10, "stroke": stroke})
    df["stroke_subtype"] = np.where(stroke == 1, rng.choice(["ischemic", "ich", "sah"], n), "none")
    df["stroke_primary"] = np.where(stroke == 1, (rng.random(n) < 0.7).astype(int), 0)
    for c in NUMERIC:
        df[c] = rng.normal(0, 1, n) + (0.9 * stroke if c in ("sbp_max", "age", "glucose_max") else 0)
    df["gcs_verbal_min"] -= 1.2 * stroke
    for c in ("bmi", "troponin_t_max"):
        df.loc[rng.random(n) < 0.4, c] = np.nan
    df["race"] = rng.choice(["WHITE", "BLACK", "ASIAN", "OTHER", "UNKNOWN", "HISPANIC"], n)
    df["gender"] = rng.choice(["M", "F"], n)
    for c in CATEGORICAL[2:]:
        df[c] = (rng.random(n) < 0.3 + 0.3 * stroke).astype(int)
    df["ecg_af_24h"] = df["ecg_af_24h"].astype(float)
    df.loc[rng.random(n) < 0.05, "ecg_af_24h"] = np.nan
    if with_text:
        pos = ["sudden right sided weakness and aphasia, code stroke called", "acute left facial droop and slurred speech"]
        neg = ["chest pain radiating to the left arm", "fever cough and shortness of breath", "abdominal pain and vomiting"]
        clin = [f"chief complaint: {rng.choice(pos if s else neg)} history of present illness: [MASK] presents"
                for s in stroke]
        has_rad = rng.random(n) < np.where(stroke == 1, 0.7, 0.15)
        rad = [("examination: ct head impression: " + ("acute infarct in the left mca territory" if s
               else "no acute intracranial process")) if h else "" for s, h in zip(stroke, has_rad)]
        df["clinical_text"] = clin
        df["rad_text"] = rad
        df["has_clinical"] = 1
        df.loc[rng.random(n) < 0.03, ["clinical_text", "has_clinical"]] = ["", 0]
        df["has_radiology"] = has_rad.astype(int)
    else:
        df["clinical_text"], df["rad_text"], df["has_clinical"], df["has_radiology"] = "", "", 0, 0
        # eICU hospitals (own generator, so the draws above stay as they were)
        df["hospitalid"] = np.random.default_rng(id0).integers(0, 3, n)
    df["text"] = [f"clinical: {c if hc else 'no clinical history'} [SEP] radiology: {r if hr else 'no radiology report'}"
                  for c, r, hc, hr in zip(df.clinical_text, df.rad_text, df.has_clinical, df.has_radiology)]
    return df


def _splits(df: pd.DataFrame, rng) -> dict:
    patients = np.array(sorted(df.subject_id.unique()))
    rng.shuffle(patients)
    fold_of = {p: i % 5 for i, p in enumerate(patients)}
    f = df.subject_id.map(fold_of).to_numpy()
    folds = {}
    for k in range(5):
        test = df.hadm_id[f == k].tolist()
        pool = [p for p in patients if fold_of[p] != k]
        val_p = set(pool[: max(1, len(pool) // 8)])
        val = df.hadm_id[(f != k) & df.subject_id.isin(val_p)].tolist()
        train = df.hadm_id[(f != k) & ~df.subject_id.isin(val_p)].tolist()
        folds[str(k)] = {"train": train, "val": val, "test": test}
    return {"n_folds": 5, "val_fraction": 0.125, "seed": 0, "grouped_by": "subject_id", "folds": folds}


def make_processed(root: Path, n_mimic: int = 400, n_eicu: int = 120, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    spec = {"id": "hadm_id", "group": "subject_id", "label": "stroke", "numeric": NUMERIC,
            "categorical": CATEGORICAL, "text": "text"}
    for name, n, text, id0 in (("mimic_stroke", n_mimic, True, 1000), ("eicu_stroke", n_eicu, False, 900000)):
        d = Path(root) / name
        d.mkdir(parents=True, exist_ok=True)
        df = _cohort(n, rng, text, id0)
        (d / "feature_spec.json").write_text(json.dumps(spec))
        if name == "mimic_stroke":
            (d / "splits.json").write_text(json.dumps(_splits(df, rng)))
            (d / "splits_temporal.json").write_text(json.dumps(_temporal(df, rng)))
        df.to_pickle(d / "cohort.pkl")
    return Path(root)


def _temporal(df: pd.DataFrame, rng) -> dict:
    """Anchor-year group per patient (as in MIMIC) and the temporal split of E7: the last group is
    the test part, a patient-grouped eighth of the rest is the validation part. Adds the column."""
    patients = np.array(sorted(df.subject_id.unique()))
    late = set(rng.choice(patients, len(patients) // 4, replace=False).tolist())
    df["anchor_year_group"] = np.where(df.subject_id.isin(late), "2017 - 2019", "2008 - 2010")
    early = [p for p in patients if p not in late]
    val_p = set(early[: max(1, len(early) // 8)])
    test = df.subject_id.isin(late)
    val = ~test & df.subject_id.isin(val_p)
    part = {"train": df.hadm_id[~test & ~val].tolist(), "val": df.hadm_id[val].tolist(), "test": df.hadm_id[test].tolist()}
    return {"kind": "temporal", "test_periods": ["2017 - 2019"], "folds": {"0": part}}


def tiny_encoder():
    import torch
    from transformers import AutoTokenizer, BertConfig, BertModel

    from stroke_exp.config import ENCODERS

    tok = AutoTokenizer.from_pretrained(ENCODERS["clinicalbert"].hf_id)
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=512)
    return tok, BertModel(cfg).eval()


def make_stores(processed: Path, text_root: Path, encoders=None, variants=("both", "clinical", "radiology")) -> None:
    from stroke_exp.config import ENCODERS, MAIN_ENCODER, Encoder
    from stroke_exp.data import load_cohort
    from stroke_exp.textenc import encode_cohort, store_dir

    tok, model = tiny_encoder()
    for key in encoders or (MAIN_ENCODER, "clinicalbert"):
        enc = Encoder(key, key, ENCODERS["clinicalbert"].hf_id, 128)  # tokenizer id recorded in the store
        for v in variants:
            for name in ("mimic_stroke", "eicu_stroke"):
                c = load_cohort(name, processed)
                encode_cohort(c.df, c.ids, enc, v, store_dir(key, v, name, text_root), device="cpu",
                              tokenizer=tok, model=model, log=lambda *_: None)
