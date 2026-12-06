"""ICD code rules: the stroke label, its subtype, and comorbidity flags."""
from __future__ import annotations

import re
from typing import Iterable, Optional

import pandas as pd

# Acute stroke. ICD-10: I60 subarachnoid, I61 intracerebral, I63 infarction.
# ICD-9: 430, 431, 433.x1 and 434.x1 (occlusion *with* infarction), 436.
# Left out on purpose: TIA (G45 / 435), sequelae (I69 / 438), I62 / 432
# (mostly subdural haematoma), 433.x0 / 434.x0 (occlusion without infarction).
_STROKE_RULES = {
    10: [(re.compile(r"^I60"), "sah"), (re.compile(r"^I61"), "ich"), (re.compile(r"^I63"), "ischemic")],
    9: [
        (re.compile(r"^430$"), "sah"),
        (re.compile(r"^431$"), "ich"),
        (re.compile(r"^433\d1$"), "ischemic"),
        (re.compile(r"^434\d1$"), "ischemic"),
        (re.compile(r"^436$"), "unspecified"),
    ],
}

COMORBIDITY_RULES = {
    "hypertension": {9: r"^40[1-5]", 10: r"^I1[0-6]"},
    "atrial_fibrillation": {9: r"^42731", 10: r"^I48"},
    "diabetes": {9: r"^250", 10: r"^E(?:0[89]|1[0-3])"},
    "smoking_history": {9: r"^(?:3051|V1582)", 10: r"^(?:F17|Z720|Z87891)"},
    "ischemic_heart_disease": {9: r"^41[0-4]", 10: r"^I2[0-5]"},
}
_COMORBIDITY_COMPILED = {
    name: {v: re.compile(p) for v, p in rules.items()} for name, rules in COMORBIDITY_RULES.items()
}

# When one admission has several stroke codes, report the most specific subtype.
SUBTYPE_PRIORITY = ["ich", "sah", "ischemic", "unspecified"]


def normalize_icd(code: object) -> str:
    """'434.91 ' -> '43491', 'i63.9' -> 'I639'."""
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return ""
    return re.sub(r"[^0-9A-Z]", "", str(code).upper())


def stroke_subtype(code: object, version: int) -> Optional[str]:
    """Subtype if the code is an acute-stroke code, else None."""
    c = normalize_icd(code)
    for pattern, subtype in _STROKE_RULES.get(int(version), []):
        if pattern.match(c):
            return subtype
    return None


def comorbidity_flags(code: object, version: int) -> dict:
    c = normalize_icd(code)
    return {
        name: bool(rules[int(version)].match(c)) if int(version) in rules else False
        for name, rules in _COMORBIDITY_COMPILED.items()
    }


def pick_subtype(subtypes: Iterable[Optional[str]]) -> Optional[str]:
    present = {s for s in subtypes if s}
    for s in SUBTYPE_PRIORITY:
        if s in present:
            return s
    return None


def guess_icd_version(code: object) -> int:
    """For eICU, where ICD-9 and ICD-10 codes sit in the same field.

    ICD-9 codes are numeric, or E + 3 digits (external cause, 'E849.7'), or
    V + 2 digits with only digits after ('V15.82'). Everything else is ICD-10.
    The dotted form is read first: without the dot 'E11.9' and 'E119' look alike.
    """
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return 0
    raw = str(code).strip().upper()
    c = normalize_icd(raw)
    if not c:
        return 0
    if c[0].isdigit():
        return 9
    if re.match(r"^E\d{3}", raw):
        return 9
    if re.match(r"^V\d{2}(?:\.\d{0,2})?$", raw):
        return 9
    return 10


def split_eicu_codes(field: object) -> list:
    """'427.31, I48.0' -> ['427.31', 'I48.0']."""
    if field is None or (isinstance(field, float) and pd.isna(field)):
        return []
    return [p.strip() for p in str(field).split(",") if p.strip()]


def label_diagnoses(dx: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Per-id stroke label from rows with columns [id_col, icd_code, icd_version, seq_num].

    Returns id_col, stroke (0/1), stroke_subtype, stroke_primary (stroke code at seq_num 1).
    Ids without any stroke code are absent: the caller fills 0.
    """
    d = dx[[id_col, "icd_code", "icd_version", "seq_num"]].copy()
    d["subtype"] = [stroke_subtype(c, v) for c, v in zip(d.icd_code, d.icd_version)]
    d = d[d.subtype.notna()]
    if d.empty:
        return pd.DataFrame(columns=[id_col, "stroke", "stroke_subtype", "stroke_primary"])
    g = d.groupby(id_col)
    out = pd.DataFrame(
        {
            "stroke": 1,
            "stroke_subtype": g.subtype.agg(pick_subtype),
            "stroke_primary": g.seq_num.agg(lambda s: int((pd.to_numeric(s, errors="coerce") == 1).any())),
        }
    ).reset_index()
    return out


def comorbidity_table(dx: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Per-id 0/1 comorbidity flags from rows with [id_col, icd_code, icd_version]."""
    d = dx[[id_col, "icd_code", "icd_version"]].drop_duplicates()
    codes = d.icd_code.map(normalize_icd)
    versions = d.icd_version.astype(int)
    out = pd.DataFrame({id_col: d[id_col].values})
    for name, rules in _COMORBIDITY_COMPILED.items():
        hit = pd.Series(False, index=d.index)
        for version, pattern in rules.items():
            hit |= (versions == version) & codes.str.match(pattern)
        out[name] = hit.values.astype(int)
    return out.groupby(id_col).max().reset_index()
