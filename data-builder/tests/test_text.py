import pytest

from stroke_data import text as T

NOTE = """
Name:  ___                     Unit No:   ___

Admission Date:  ___              Discharge Date:   ___

Date of Birth:  ___             Sex:   M

Service: NEUROLOGY

Allergies:
No Known Allergies / Adverse Drug Reactions

Attending: ___.

Chief Complaint:
Right sided weakness, aphasia

Major Surgical or Invasive Procedure:
None


History of Present Illness:
Mr. ___ is a ___ year old man with HTN who presents with
sudden onset right sided weakness. Code stroke was called.
ED Course: initial vitals 175/90, HR 85.
Review of Systems:
Positive for headache.

Past Medical History:
- Hypertension
- Atrial fibrillation
PSH: appendectomy

Social History:
___
Family History:
Non-contributory

Physical Exam:
ADMISSION EXAM: NIHSS 12

Pertinent Results:
CT head: acute left MCA infarct

Brief Hospital Course:
Patient was found to have left MCA stroke.

Discharge Diagnosis:
Acute ischemic stroke
"""


def test_extract_sections_keeps_admission_parts_only():
    s = T.extract_sections(NOTE)
    assert s["chief_complaint"] == "Right sided weakness, aphasia"
    assert "sudden onset right sided weakness" in s["hpi"]
    assert "ED Course" in s["hpi"] and "Positive for headache" in s["hpi"]  # sub-headers stay inside HPI
    assert "Hypertension" in s["pmh"] and "appendectomy" in s["pmh"]
    for part in s.values():
        assert "Non-contributory" not in part
        assert "MCA infarct" not in part and "found to have" not in part
        assert "Acute ischemic stroke" not in part


def test_extract_sections_missing_and_non_string():
    assert T.extract_sections(None) == {"chief_complaint": "", "hpi": "", "pmh": ""}
    s = T.extract_sections("Chief Complaint:\nfall\nDischarge Diagnosis:\nhip fracture\n")
    assert s == {"chief_complaint": "fall", "hpi": "", "pmh": ""}


def test_kept_header_after_hospital_course_is_ignored():
    note = "Chief Complaint:\nchest pain\nBrief Hospital Course:\nstay text\nPMH:\nleaky part\n"
    s = T.extract_sections(note)
    assert s["chief_complaint"] == "chest pain"
    assert s["pmh"] == ""


def test_discharge_date_line_does_not_stop_parsing():
    note = "Admission Date: ___\nDischarge Date: ___\nChief Complaint:\nheadache\nHistory of Present Illness:\nbad\n"
    s = T.extract_sections(note)
    assert s["chief_complaint"] == "headache"
    assert s["hpi"] == "bad"


def test_header_variants():
    note = "CHIEF COMPLAINT: dizziness\nHPI: two days of vertigo\nPAST MEDICAL HISTORY: DM2\nSOCIAL HISTORY: none\n"
    s = T.extract_sections(note)
    assert s == {"chief_complaint": "dizziness", "hpi": "two days of vertigo", "pmh": "DM2"}


def test_clean_text():
    assert T.clean_text("Pt ___ is a ___ yo\n\n  MAN [**Name 123**]") == "pt [MASK] is a [MASK] yo man [MASK]"
    assert T.clean_text("___ ___ ___ fell") == "[MASK] fell"
    assert T.clean_text("a ====== b ------ c") == "a b c"
    assert T.clean_text(None) == ""
    assert T.clean_text(float("nan")) == ""


def test_has_content_ignores_masks_and_punctuation():
    assert not T.has_content("[MASK] [MASK] .")
    assert not T.has_content("weakness")
    assert T.has_content("left sided weakness")


def test_build_clinical_text():
    s = T.extract_sections(NOTE)
    out = T.build_clinical_text(s)
    assert out.startswith("chief complaint: right sided weakness, aphasia history of present illness: mr. [MASK]")
    assert "past medical history: - hypertension" in out
    assert T.build_clinical_text({"chief_complaint": "___", "hpi": "", "pmh": ""}) == ""


@pytest.mark.parametrize("name", [
    "CT HEAD W/O CONTRAST", "MR HEAD W & W/O CONTRAST", "CTA HEAD W&W/O C & RECONS", "CTA NECK W&W/OC & RECONS",
    "MRA BRAIN W/O CONTRAST", "CTA HEAD AND CTA NECK", "MRA NECK W&W/O CONTRAST", "CT BRAIN PERFUSION",
    "CT HEAD W/ & W/O CONTRAST", "MRV HEAD W/O CONTRAST", "PORTABLE HEAD CT W/O CONTRAST",
    "STROKE PROTOCOL (BRAIN W/O)", "ED CODE STROKE ONLY CT", "ED STROKE CTA HEAD & NECK WITH PERFUSION",
    "MRI ORBITS & BRAIN W&W/O CONTRAST", "ct head w/o contrast",
])
def test_neuro_exam_included(name):
    assert T.is_neuro_exam(name)


@pytest.mark.parametrize("name", [
    "CHEST (PA AND LAT)", "CAROTID SERIES COMPLETE", "CT NECK W/CONTRAST (EG:PAROTIDS)", "MR PITUITARY W&W/O CONTRAST",
    "PLACE CATH CAROTID ART", "CT ORBIT, SELLA & IAC W/O CONTRAST", "MR CARDIAC VELOCITY FLOW MAP, ADD-ON",
    "US NECK, SOFT TISSUE", "CT C-SPINE W/O CONTRAST", "MR FUNCTIONAL BRAIN BY PHYS/PSYCH",
    "MR NEURO SCOUTS ONLY, NO CHARGE", "SKULL (AP, TOWNES & LAT) TRAUMA", "CTA AORTA/BIFEM/ILIAC RUNOFF", None, "",
])
def test_neuro_exam_excluded(name):
    assert not T.is_neuro_exam(name)


def test_build_radiology_text_adds_exam_when_missing():
    out = T.build_radiology_text(["EXAMINATION: CT HEAD\nIMPRESSION: no bleed", "FINDINGS: infarct"],
                                 ["CT HEAD W/O CONTRAST", "MR HEAD W/O CONTRAST"])
    assert out == "examination: ct head impression: no bleed examination: mr head w/o contrast findings: infarct"
    # exam names can themselves be de-identified
    out = T.build_radiology_text(["HISTORY: weakness"], ["CTA HEAD; ___"])
    assert out == "examination: cta head; [MASK] history: weakness"


def test_model_text_placeholders():
    assert T.build_model_text("", "") == "clinical: no clinical history [SEP] radiology: no radiology report"
    assert T.build_model_text("left arm weakness", "") == \
        "clinical: left arm weakness [SEP] radiology: no radiology report"
    assert T.build_model_text("[MASK]", "ct head shows bleed") == \
        "clinical: no clinical history [SEP] radiology: ct head shows bleed"


def test_strip_radiology_boilerplate():
    report = ("EXAMINATION: CT HEAD\nINDICATION: weakness\nTECHNIQUE: Contiguous axial images\nwere obtained.\n"
              "DOSE: Acquisition sequence:\n1) Sequenced 5.4 s\nCTDIvol = 51 mGy\nDLP: 954\n"
              "FINDINGS: No hemorrhage.\nIMPRESSION: Normal.")
    out = T.strip_radiology_boilerplate(report)
    assert "Contiguous" not in out and "Sequenced" not in out and "954" not in out
    assert "INDICATION: weakness" in out and "FINDINGS: No hemorrhage." in out and "IMPRESSION: Normal." in out
    assert T.strip_radiology_boilerplate("no headers at all") == "no headers at all"
    assert T.strip_radiology_boilerplate(None) == ""
    # lower-case "technique:" inside prose is not a header
    assert T.strip_radiology_boilerplate("FINDINGS: technique: fine") == "FINDINGS: technique: fine"
