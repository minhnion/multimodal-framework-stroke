import pandas as pd
import pytest

from stroke_data import codes


@pytest.mark.parametrize(
    "code,version,expected",
    [
        ("I639", 10, "ischemic"),
        ("I63.9", 10, "ischemic"),
        ("I610", 10, "ich"),
        ("I6000", 10, "sah"),
        ("I629", 10, None),  # subdural / other: excluded
        ("I69398", 10, None),  # sequelae
        ("G459", 10, None),  # TIA
        ("I64", 10, None),
        ("430", 9, "sah"),
        ("431", 9, "ich"),
        ("43491", 9, "ischemic"),
        ("434.11", 9, "ischemic"),
        ("43301", 9, "ischemic"),
        ("43490", 9, None),  # occlusion without infarction
        ("43310", 9, None),
        ("4340", 9, None),
        ("436", 9, "unspecified"),
        ("4360", 9, None),
        ("435", 9, None),
        ("438", 9, None),
        ("I639", 9, None),  # wrong version never matches
        ("43491", 10, None),
        ("", 10, None),
        (None, 9, None),
    ],
)
def test_stroke_subtype(code, version, expected):
    assert codes.stroke_subtype(code, version) == expected


@pytest.mark.parametrize(
    "code,version,flag",
    [
        ("4019", 9, "hypertension"),
        ("40391", 9, "hypertension"),
        ("I10", 10, "hypertension"),
        ("I160", 10, "hypertension"),
        ("42731", 9, "atrial_fibrillation"),
        ("I480", 10, "atrial_fibrillation"),
        ("25000", 9, "diabetes"),
        ("E119", 10, "diabetes"),
        ("E0800", 10, "diabetes"),
        ("3051", 9, "smoking_history"),
        ("V1582", 9, "smoking_history"),
        ("F17210", 10, "smoking_history"),
        ("Z87891", 10, "smoking_history"),
        ("Z720", 10, "smoking_history"),
        ("41401", 9, "ischemic_heart_disease"),
        ("I2510", 10, "ischemic_heart_disease"),
        ("I214", 10, "ischemic_heart_disease"),
    ],
)
def test_comorbidity_positive(code, version, flag):
    flags = codes.comorbidity_flags(code, version)
    assert flags[flag]
    assert sum(flags.values()) == 1


@pytest.mark.parametrize("code,version", [("42732", 9), ("I49", 10), ("E15", 10), ("Z87892", 10), ("406", 9),
                                          ("I17", 10), ("415", 9), ("I26", 10), ("E8497", 9)])
def test_comorbidity_negative(code, version):
    assert not any(codes.comorbidity_flags(code, version).values())


@pytest.mark.parametrize("code,version", [("427.31", 9), ("I48.0", 10), ("E849.7", 9), ("E11.9", 10),
                                          ("V15.82", 9), ("Z87.891", 10), ("", 0)])
def test_guess_icd_version(code, version):
    assert codes.guess_icd_version(code) == version


def test_split_eicu_codes():
    assert codes.split_eicu_codes("427.31, I48.0") == ["427.31", "I48.0"]
    assert codes.split_eicu_codes(None) == []
    assert codes.split_eicu_codes(float("nan")) == []


def test_label_diagnoses_picks_subtype_and_primary():
    dx = pd.DataFrame({
        "hadm_id": [1, 1, 2, 2, 3],
        "icd_code": ["I639", "I610", "4019", "43491", "4019"],
        "icd_version": [10, 10, 9, 9, 9],
        "seq_num": [3, 1, 1, 2, 1],
    })
    out = codes.label_diagnoses(dx, "hadm_id").set_index("hadm_id")
    assert set(out.index) == {1, 2}
    assert out.loc[1, "stroke_subtype"] == "ich"  # ich outranks ischemic
    assert out.loc[1, "stroke_primary"] == 1
    assert out.loc[2, "stroke_subtype"] == "ischemic"
    assert out.loc[2, "stroke_primary"] == 0


def test_comorbidity_table():
    dx = pd.DataFrame({"hadm_id": [1, 1, 2], "icd_code": ["4019", "42731", "E119"], "icd_version": [9, 9, 10]})
    out = codes.comorbidity_table(dx, "hadm_id").set_index("hadm_id")
    assert out.loc[1, "hypertension"] == 1 and out.loc[1, "atrial_fibrillation"] == 1 and out.loc[1, "diabetes"] == 0
    assert out.loc[2, "diabetes"] == 1 and out.loc[2, "hypertension"] == 0
