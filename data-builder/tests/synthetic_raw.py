"""A tiny raw-data tree with the real MIMIC-IV / MIMIC-IV-Note / eICU schemas.

Every row exists to exercise one rule; the comments say which.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from test_text import NOTE


def _w(path: Path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, compression="gzip")


def make_mimic(root: Path) -> None:
    hosp = root / "mimiciv" / "3.1" / "hosp"
    icu = root / "mimiciv" / "3.1" / "icu"
    note = root / "mimic-iv-note" / "2.2" / "note"

    _w(hosp / "patients.csv.gz", [
        (1, "M", 60, 2150, "2008 - 2010"),
        (2, "F", 70, 2150, "2011 - 2013"),
        (3, "M", 50, 2150, "2008 - 2010"),
        (4, "F", 40, 2150, "2008 - 2010"),
        (5, "M", 17, 2150, "2008 - 2010"),  # under 18 -> excluded
    ], ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"])

    adm_cols = ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type", "edregtime",
                "edouttime", "race"]
    _w(hosp / "admissions.csv.gz", [
        (1, 101, "2150-01-01 10:00:00", "2150-01-10 10:00:00", None, "EW EMER.", "2150-01-01 08:00:00",
         "2150-01-01 11:00:00", "WHITE - RUSSIAN"),
        (1, 102, "2149-01-01 10:00:00", "2149-01-05 10:00:00", None, "ELECTIVE", None, None, "WHITE"),  # earlier
        (1, 103, "2151-01-01 10:00:00", "2151-01-05 10:00:00", None, "ELECTIVE", None, None, "WHITE"),  # later
        (2, 201, "2150-03-01 10:00:00", "2150-03-09 10:00:00", None, "URGENT", None, None, "BLACK/AFRICAN AMERICAN"),
        (3, 301, "2150-05-01 10:00:00", "2150-05-09 10:00:00", None, "URGENT", None, None, "UNKNOWN"),
        (4, 401, "2150-06-01 10:00:00", "2150-06-09 10:00:00", None, "URGENT", None, None, "ASIAN - CHINESE"),
        (5, 501, "2150-07-01 10:00:00", "2150-07-09 10:00:00", None, "URGENT", None, None, "WHITE"),
    ], adm_cols)

    _w(icu / "icustays.csv.gz", [
        (1, 101, 1001, "MICU", "MICU", "2150-01-01 12:00:00", "2150-01-04 12:00:00", 3.0),
        (2, 201, 2001, "MICU", "MICU", "2150-03-01 12:00:00", "2150-03-04 12:00:00", 3.0),
        (3, 301, 3001, "SICU", "SICU", "2150-05-03 12:00:00", "2150-05-04 12:00:00", 1.0),
        (3, 301, 3002, "MICU", "MICU", "2150-05-01 12:00:00", "2150-05-02 12:00:00", 1.0),  # first stay of 301
        (4, 401, 4001, "MICU", "MICU", "2150-06-01 12:00:00", "2150-06-02 12:00:00", 1.0),
        (5, 501, 5001, "MICU", "MICU", "2150-07-01 12:00:00", "2150-07-02 12:00:00", 1.0),
    ], ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime", "los"])

    _w(hosp / "diagnoses_icd.csv.gz", [
        (1, 101, 1, "I639", 10),
        (1, 101, 3, "E119", 10),
        (1, 102, 1, "4019", 9),  # hypertension on an earlier admission -> counts
        (1, 103, 1, "I480", 10),  # AF only on a later admission -> must not count
        (2, 201, 1, "486", 9),
        (2, 201, 2, "Z87891", 10),
        (3, 301, 1, "43490", 9),  # occlusion without infarction -> not stroke
        (4, 401, 1, "4019", 9),
    ], ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"])

    ce = []

    def c(stay, t, item, value, valuenum):
        ce.append((None, None, stay, None, t, t, item, value, valuenum, None, 0))

    c(1001, "2150-01-01 11:59:00", 220045, "30", 30)  # before ICU -> excluded
    c(1001, "2150-01-01 13:00:00", 220045, "80", 80)
    c(1001, "2150-01-01 13:30:00", 220045, "0", 0)  # implausible -> excluded
    c(1001, "2150-01-02 11:00:00", 220045, "120", 120)
    c(1001, "2150-01-02 13:00:00", 220045, "200", 200)  # after cutoff -> excluded
    c(1001, "2150-01-01 13:00:00", 220179, "175", 175)
    c(1001, "2150-01-01 14:00:00", 220050, "150", 150)
    c(1001, "2150-01-01 13:00:00", 220180, "90", 90)
    c(1001, "2150-01-01 13:00:00", 220277, "95", 95)
    c(1001, "2150-01-01 15:00:00", 220277, "97", 97)
    c(1001, "2150-01-01 13:00:00", 220739, "To Speech", 3)
    c(1001, "2150-01-01 13:00:00", 223900, "Confused", 4)
    c(1001, "2150-01-01 13:00:00", 223901, "Localizes Pain", 5)
    c(1001, "2150-01-01 20:00:00", 223901, "Obeys Commands", 6)
    c(1001, "2150-01-01 13:00:00", 220048, "SR (Sinus Rhythm)", None)
    c(1001, "2150-01-01 18:00:00", 220048, "AF (Atrial Fibrillation)", None)
    c(1001, "2150-01-01 11:58:00", 226512, "80", 80)  # admission weight charted just before intime -> used
    c(1001, "2150-01-01 11:58:00", 226730, "180", 180)
    c(1001, "2150-01-01 14:00:00", 225664, "140", 140)
    c(2001, "2150-03-01 13:00:00", 220045, "90", 90)
    c(2001, "2150-03-01 13:00:00", 220179, "120", 120)
    c(2001, "2150-03-01 13:00:00", 220277, "99", 99)
    c(2001, "2150-03-01 13:00:00", 220048, "SR (Sinus Rhythm)", None)
    c(2001, "2150-03-02 13:00:00", 226512, "60", 60)  # weight after cutoff -> not used
    c(2001, "2150-03-02 13:00:00", 226730, "160", 160)
    c(3002, "2150-05-01 13:00:00", 220045, "70", 70)
    c(3001, "2150-05-03 13:00:00", 220045, "150", 150)  # second ICU stay -> not used
    c(4001, "2150-06-01 13:00:00", 220048, "SR (Sinus Rhythm)", None)  # no vital signs at all
    c(5001, "2150-07-01 13:00:00", 220045, "88", 88)
    _w(icu / "chartevents.csv.gz", ce, ["subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime",
                                        "itemid", "value", "valuenum", "valueuom", "warning"])

    le = []

    def l(subject, item, t, store, value, valuenum):
        le.append((len(le) + 1, subject, None, None, item, None, t, store, value, valuenum, None, None, None, None,
                   None, None))

    l(1, 50931, "2150-01-01 07:00:00", "2150-01-01 07:30:00", "300", 300)  # before ED arrival -> excluded
    l(1, 50931, "2150-01-01 09:00:00", "2150-01-01 09:30:00", "200", 200)  # in ED -> included
    l(1, 51003, "2150-01-01 10:00:00", "2150-01-01 11:00:00", "<0.01", None)  # censored -> 0.01
    l(1, 51237, "2150-01-01 09:00:00", "2150-01-01 09:30:00", "1.2", 1.2)
    l(1, 51274, "2150-01-01 09:00:00", "2150-01-01 09:30:00", "13", 13)
    l(1, 51222, "2150-01-01 09:00:00", "2150-01-02 13:00:00", "13", 13)  # resulted after cutoff -> excluded
    l(1, 51222, "2150-01-02 10:00:00", "2150-01-02 10:30:00", "12", 12)
    l(1, 51265, "2150-01-01 09:00:00", "2150-01-01 09:30:00", "220", 220)
    # drawn before T0 + 6 h but resulted after it -> in the cohort and S12/S24, not in S6
    l(1, 51265, "2150-01-01 17:00:00", "2150-01-01 19:00:00", "100", 100)
    l(1, 50931, "2150-01-02 14:00:00", "2150-01-02 14:30:00", "110", 110)  # after cutoff -> excluded
    l(2, 51265, "2150-03-01 11:00:00", "2150-03-01 11:30:00", "150", 150)
    _w(hosp / "labevents.csv.gz", le, ["labevent_id", "subject_id", "hadm_id", "specimen_id", "itemid",
                                       "order_provider_id", "charttime", "storetime", "value", "valuenum", "valueuom",
                                       "ref_range_lower", "ref_range_upper", "flag", "priority", "comments"])

    _w(hosp / "omr.csv.gz", [
        (2, "2149-06-01", 1, "BMI (kg/m2)", "31.5"),
        (2, "2150-03-05", 1, "BMI (kg/m2)", "40.0"),  # after admission -> excluded
        (2, "2140-01-01", 1, "BMI (kg/m2)", "25.0"),  # too old -> excluded
        (2, "2149-06-01", 1, "Weight (Lbs)", "200"),
    ], ["subject_id", "chartdate", "seq_num", "result_name", "result_value"])

    resp_note = ("Chief Complaint:\nShortness of breath\n\nHistory of Present Illness:\n___ yo woman with COPD "
                 "presenting with dyspnea for two days.\n\nPast Medical History:\nCOPD, CHF\n\nBrief Hospital "
                 "Course:\nTreated for pneumonia.\n")
    _w(note / "discharge.csv.gz", [
        ("1-DS-1", 1, 101, "DS", 1, "2150-01-10 00:00:00", "2150-01-11 00:00:00", NOTE),
        ("2-DS-1", 2, 201, "DS", 1, "2150-03-09 00:00:00", "2150-03-10 00:00:00", resp_note),
        ("4-DS-1", 4, 401, "DS", 1, "2150-06-09 00:00:00", "2150-06-10 00:00:00", resp_note),
    ], ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"])

    _w(note / "radiology.csv.gz", [
        ("1-RR-1", 1, None, "RR", 1, "2150-01-01 09:30:00", "2150-01-01 10:00:00",
         "EXAMINATION: CT HEAD W/O CONTRAST\nINDICATION: ___ with right sided weakness\nTECHNIQUE: Axial MDCT images.\nDOSE: Acquisition sequence 1.\nDLP: 954 mGy-cm\nIMPRESSION: No hemorrhage."),
        ("1-RR-2", 1, 101, "RR", 2, "2150-01-01 13:00:00", "2150-01-01 13:30:00",
         "EXAMINATION: CHEST (PORTABLE AP)\nIMPRESSION: Clear lungs."),  # not neuro -> excluded
        ("1-RR-3", 1, 101, "RR", 3, "2150-01-02 11:00:00", "2150-01-02 13:00:00",
         "EXAMINATION: MR HEAD\nIMPRESSION: Acute left MCA infarct."),  # stored after cutoff -> excluded
        ("1-RR-4", 1, 101, "RR", 4, "2150-01-01 14:00:00", "2150-01-01 15:00:00",
         "EXAMINATION: CTA NECK\nIMPRESSION: Patent carotids."),
        ("1-AR-5", 1, 101, "AR", 5, "2150-01-01 16:00:00", "2150-01-01 16:30:00",
         "ADDENDUM: subtle hypodensity in left insula."),  # addendum, inherits CT HEAD from parent
        ("1-RR-6", 1, 101, "RR", 6, "2150-01-01 17:00:00", "2150-01-01 19:00:00",
         "EXAMINATION: CT HEAD W/O CONTRAST\nIMPRESSION: Evolving left insular infarct."),  # stored after T0 + 6 h
        ("3-RR-1", 3, 301, "RR", 1, "2150-05-05 09:00:00", "2150-05-05 10:00:00",
         "EXAMINATION: CT HEAD W/O CONTRAST\nIMPRESSION: Normal."),  # outside 301's window -> excluded
    ], ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"])

    _w(note / "radiology_detail.csv.gz", [
        ("1-RR-1", 1, "exam_name", "CT HEAD W/O CONTRAST", 1),
        ("1-RR-1", 1, "exam_code", "CHEAD", 1),
        ("1-RR-2", 1, "exam_name", "CHEST (PORTABLE AP)", 1),
        ("1-RR-3", 1, "exam_name", "MR HEAD W/O CONTRAST", 1),
        ("1-RR-4", 1, "exam_name", "CTA NECK W&W/OC & RECONS", 1),
        ("1-AR-5", 1, "parent_note_id", "1-RR-1", 1),
        ("1-RR-1", 1, "addendum_note_id", "1-AR-5", 1),
        ("1-RR-6", 1, "exam_name", "CT HEAD W/O CONTRAST", 1),
        ("3-RR-1", 3, "exam_name", "CT HEAD W/O CONTRAST", 1),
    ], ["note_id", "subject_id", "field_name", "field_value", "field_ordinal"])


def make_eicu(root: Path) -> None:
    e = root / "eicu-crd" / "2.0"
    pcols = ["patientunitstayid", "patienthealthsystemstayid", "gender", "age", "ethnicity", "hospitalid", "wardid",
             "apacheadmissiondx", "admissionheight", "hospitaladmittime24", "hospitaladmitoffset",
             "hospitaladmitsource", "hospitaldischargeyear", "hospitaldischargetime24", "hospitaldischargeoffset",
             "hospitaldischargelocation", "hospitaldischargestatus", "unittype", "unitadmittime24", "unitadmitsource",
             "unitvisitnumber", "unitstaytype", "admissionweight", "dischargeweight", "unitdischargetime24",
             "unitdischargeoffset", "unitdischargelocation", "unitdischargestatus", "uniquepid"]

    def p(unit, hosp, gender, age, eth, adx, h, w, offset, visit, pid):
        return (unit, hosp, gender, age, eth, 7, 1, adx, h, "08:00:00", offset, "ED", 2014, "10:00:00", 9000,
                "Home", "Alive", "Neuro ICU", "10:00:00", "Emergency Department", visit, "admit", w, w, "10:00:00",
                3000, "Floor", "Alive", pid)

    _w(e / "patient.csv.gz", [
        p(11, 1, "Male", "> 89", "Caucasian", "CVA, cerebrovascular accident/stroke", 170, 70, -100, 1, "p1"),
        p(12, 1, "Male", "> 89", "Caucasian", "CVA, cerebrovascular accident/stroke", 170, 70, -3000, 2, "p1"),
        p(21, 2, "Female", "45", "African American", "Sepsis, pulmonary", 160, 0, -50, 1, "p2"),
        p(31, 3, "Female", "16", "Hispanic", "Overdose", 160, 60, -50, 1, "p3"),  # under 18
        p(41, 4, "Male", "60", "Asian", "Sepsis, renal/UTI", 175, 80, -50, 1, "p4"),  # no diagnosis rows
        p(51, 5, "Male", "70", None, "Sepsis, renal/UTI", 175, 80, -50, 1, "p5"),  # no vital signs
    ], pcols)

    _w(e / "diagnosis.csv.gz", [
        (1, 11, False, 30, "neurologic|disorders of vasculature|stroke|ischemic stroke", "434.91, I63.9", "Primary"),
        (2, 11, True, 100, "cardiovascular|arrhythmias|atrial fibrillation", "427.31, I48.0", "Major"),
        (3, 12, True, 4000, "neurologic|disorders of vasculature|stroke|hemorrhagic stroke", None, "Major"),
        (4, 21, True, 10, "pulmonary|respiratory failure|acute respiratory failure", "518.81, J96.00", "Primary"),
        (5, 21, True, 2000, "cardiovascular|arrhythmias|atrial fibrillation", "427.31, I48.0", "Other"),  # >24 h
        (6, 21, True, 20, "neurologic|trauma - CNS|intracranial injury|with subarachnoid hemorrhage", "852.00, S06.6",
         "Other"),  # traumatic SAH -> not stroke
        (8, 21, True, 25, "neurologic|disorders of vasculature|stroke|hemorrhagic stroke|subarachnoid hemorrhage|traumatic", None, "Other"),  # filed under stroke but traumatic -> not stroke
        (7, 51, True, 10, "renal|disorder of kidney|acute renal failure", "584.9, N17.9", "Primary"),
    ], ["diagnosisid", "patientunitstayid", "activeupondischarge", "diagnosisoffset", "diagnosisstring", "icd9code",
        "diagnosispriority"])

    _w(e / "pastHistory.csv.gz", [
        (1, 11, 10, 10, "Admit", "notes/Progress Notes/Past History/Organ Systems/Cardiovascular (R)/Hypertension "
                                 "Requiring Treatment/hypertension requiring treatment", "x", "x"),
        (2, 21, 10, 10, "Admit", "notes/Progress Notes/Past History/Organ Systems/Endocrine (R)/Insulin Dependent "
                                 "Diabetes/insulin dependent diabetes", "x", "x"),
    ], ["pasthistoryid", "patientunitstayid", "pasthistoryoffset", "pasthistoryenteredoffset", "pasthistorynotetype",
        "pasthistorypath", "pasthistoryvalue", "pasthistoryvaluetext"])

    vp_cols = ["vitalperiodicid", "patientunitstayid", "observationoffset", "temperature", "sao2", "heartrate",
               "respiration", "cvp", "etco2", "systemicsystolic", "systemicdiastolic", "systemicmean", "pasystolic",
               "padiastolic", "pamean", "st1", "st2", "st3", "icp"]

    def vp(i, unit, off, sao2, hr, sbp):
        row = dict.fromkeys(vp_cols, np.nan)
        row.update(vitalperiodicid=i, patientunitstayid=unit, observationoffset=off, sao2=sao2, heartrate=hr,
                   systemicsystolic=sbp)
        return [row[c] for c in vp_cols]

    _w(e / "vitalPeriodic.csv.gz", [
        vp(1, 11, 10, 96, 80, 160),
        vp(2, 11, 1500, 90, 150, None),  # after 24 h -> excluded
        vp(3, 11, -5, 90, 40, None),  # before unit admission -> excluded
        vp(4, 21, 30, None, 100, None),
        vp(5, 12, 10, 99, 200, None),  # second unit stay -> not used
    ], vp_cols)
    _w(e / "vitalAperiodic.csv.gz", [
        (1, 11, 60, 180, 95, 120, None, None, None, None, None, None, None),
    ], ["vitalaperiodicid", "patientunitstayid", "observationoffset", "noninvasivesystolic", "noninvasivediastolic",
        "noninvasivemean", "paop", "cardiacoutput", "cardiacinput", "svr", "svri", "pvr", "pvri"])
    _w(e / "nurseCharting.csv.gz", [
        (1, 21, 20, 20, "Vital Signs", "Non-Invasive BP", "Non-Invasive BP Systolic", "130"),
        (2, 21, 30, 30, "Scores", "Glasgow coma score", "Eyes", "3"),
        (3, 21, 30, 30, "Scores", "Glasgow coma score", "GCS Total", "14"),
    ], ["nursingchartid", "patientunitstayid", "nursingchartoffset", "nursingchartentryoffset",
        "nursingchartcelltypecat", "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue"])
    gcs = "notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/"
    _w(e / "physicalExam.csv.gz", [
        (1, 11, 15, gcs + "Eyes Score/2", "2", "2"),
        (2, 11, 15, gcs + "Motor Score/5", "5", "5"),
        (3, 11, 400, gcs + "Motor Score/6", "6", "6"),
        (4, 11, 15, gcs + "Verbal Score/3", "3", "3"),
        (5, 11, 15, gcs + "Score/scored", "scored", "scored"),
    ], ["physicalexamid", "patientunitstayid", "physicalexamoffset", "physicalexampath", "physicalexamvalue",
        "physicalexamtext"])
    _w(e / "apacheApsVar.csv.gz", [
        (1, 11, 0, 0, 0, -1, -1, -1, 0),
        (2, 21, 0, 0, 0, 4, 6, 5, 0),
    ], ["apacheapsvarid", "patientunitstayid", "intubated", "vent", "dialysis", "eyes", "motor", "verbal", "meds"])
    _w(e / "lab.csv.gz", [
        (1, 11, -200, 1, "glucose", 250, "250", "mg/dL", "mg/dL", -150),
        (2, 11, 100, 1, "bedside glucose", 180, "180", "mg/dL", "mg/dL", 100),
        (3, 11, 50, 1, "troponin - T", None, "<0.01", "ng/mL", "ng/mL", 60),
        (4, 11, 2000, 1, "Hgb", 14, "14", "g/dL", "g/dL", 2000),  # after 24 h -> excluded
        (5, 11, 50, 1, "PT - INR", 1.1, "1.1", "ratio", "ratio", 50),
        (6, 11, 50, 1, "PT", 12, "12", "sec", "sec", 50),
        (7, 11, 50, 1, "platelets x 1000", 250, "250", "K/mcL", "K/mcL", 50),
        (8, 11, -2000, 1, "glucose", 400, "400", "mg/dL", "mg/dL", -2000),  # more than 24 h before -> excluded
        (9, 21, 10, 1, "glucose", 90, "90", "mg/dL", "mg/dL", 10),
    ], ["labid", "patientunitstayid", "labresultoffset", "labtypeid", "labname", "labresult", "labresulttext",
        "labmeasurenamesystem", "labmeasurenameinterface", "labresultrevisedoffset"])
