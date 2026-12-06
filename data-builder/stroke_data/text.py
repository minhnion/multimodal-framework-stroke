"""Text rules: cleaning, discharge-summary sections, neuro-imaging filter, model input."""
from __future__ import annotations

import re
from typing import Dict, Iterable, Optional

from .config import (
    CLINICAL_PLACEHOLDER,
    MASK_TOKEN,
    MIN_TEXT_WORDS,
    RADIOLOGY_PLACEHOLDER,
    SEP_TOKEN,
)

# ------------------------------------------------------------------ cleaning
_DEID_MIMIC3 = re.compile(r"\[\*\*[^\]]*\*\*\]")
_DEID_MIMIC4 = re.compile(r"_{3,}")
_MASK_RUN = re.compile(r"(?:\[MASK\]\s*){2,}")
_RULE_LINES = re.compile(r"[-=*~#]{3,}")
_SPACES = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Lowercase, mask de-identification markers, normalise whitespace.

    The paper masks MIMIC-III style ``[** ... **]``. MIMIC-IV writes ``___``
    instead, so both are replaced with ``[MASK]``; runs of masks become one.
    """
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _DEID_MIMIC3.sub(f" {MASK_TOKEN} ", t)
    t = _DEID_MIMIC4.sub(f" {MASK_TOKEN} ", t)
    t = _RULE_LINES.sub(" ", t)
    t = _SPACES.sub(" ", t).strip()
    t = _MASK_RUN.sub(f"{MASK_TOKEN} ", t).strip()
    return t


def content_words(text: str) -> int:
    """Words that are not the mask token or punctuation."""
    return sum(1 for w in text.split() if w != MASK_TOKEN and re.search(r"[a-z0-9]", w))


def has_content(text: str, min_words: int = MIN_TEXT_WORDS) -> bool:
    return content_words(text) >= min_words


# ------------------------------------------------- discharge-summary sections
# The admission-time sections we keep. They describe symptoms, the triage /
# ED picture and the medical history, which is what the paper calls clinical
# notes. Everything written about the stay itself (hospital course, results,
# discharge diagnosis, medications, instructions) is dropped.
KEEP_SECTIONS = {
    "chief_complaint": r"chief complaints?",
    "hpi": r"history of (?:the )?present(?:ing)? illness|hpi",
    "pmh": r"past medical history|past medical/surgical history|pmh",
}
# Top-level headers that end a kept section. Sub-headers inside a kept section
# (review of systems, past surgical history, "ED course") are deliberately not
# here, so they stay inside the section they belong to.
STOP_SECTIONS = [
    r"name",
    r"unit no",
    r"admission date",
    r"discharge date",
    r"date of birth",
    r"sex",
    r"service",
    r"allergies",
    r"attending",
    r"major surgical (?:or|and) invasive procedures?",
    r"major surgical procedures?",
    r"invasive procedures?",
    r"social history",
    r"family history",
    r"physical exam(?:ination)?",
    r"admission (?:physical )?exam(?:ination)?",
    r"discharge (?:physical )?exam(?:ination)?",
    r"pertinent results",
    r"brief hospital course",
    r"hospital course",
    r"medications on admission",
    r"admission medications",
    r"discharge medications",
    r"discharge disposition",
    r"facility",
    r"discharge diagnos[ie]s",
    r"discharge condition",
    r"discharge instructions",
    r"followup instructions",
    r"follow-up instructions",
]
_HEADER = re.compile(
    r"^[ \t]*(?P<h>"
    + "|".join(f"(?:{p})" for p in list(KEEP_SECTIONS.values()) + STOP_SECTIONS)
    + r")[ \t]*:",
    re.IGNORECASE | re.MULTILINE,
)
_KEEP_MATCHERS = {k: re.compile(rf"^(?:{p})$", re.IGNORECASE) for k, p in KEEP_SECTIONS.items()}
# Sections written about the stay itself. A kept header found after the first
# of these (say a "PMH:" line inside the hospital course) is ignored.
_RETROSPECTIVE = re.compile(
    r"^(?:pertinent results|brief hospital course|hospital course|discharge (?!date).*)$", re.IGNORECASE
)


def extract_sections(note: object) -> Dict[str, str]:
    """Raw text of the kept sections; first occurrence of each, '' if missing."""
    out = {k: "" for k in KEEP_SECTIONS}
    if not isinstance(note, str):
        return out
    headers = list(_HEADER.finditer(note))
    names = [re.sub(r"\s+", " ", m.group("h").strip()) for m in headers]
    for i, (m, name) in enumerate(zip(headers, names)):
        if _RETROSPECTIVE.match(name):
            break
        for key, matcher in _KEEP_MATCHERS.items():
            if out[key] == "" and matcher.match(name):
                end = headers[i + 1].start() if i + 1 < len(headers) else len(note)
                out[key] = note[m.end():end].strip()
    return out


SECTION_TITLES = {
    "chief_complaint": "chief complaint",
    "hpi": "history of present illness",
    "pmh": "past medical history",
}


def build_clinical_text(sections: Dict[str, str]) -> str:
    """'chief complaint: ... history of present illness: ... past medical history: ...'."""
    parts = []
    for key, title in SECTION_TITLES.items():
        body = clean_text(sections.get(key, ""))
        if has_content(body, 1):
            parts.append(f"{title}: {body}")
    return " ".join(parts)


# ------------------------------------------------------- radiology selection
# Diagnostic neuro-imaging: CT / CTA / MR / MRA / MRV of the head or brain,
# angiography of the neck vessels, perfusion and stroke-protocol studies.
# Not included: spine, orbits / sella / IAC, soft-tissue neck, carotid
# ultrasound, catheter angiography and other procedures.
_NEURO_EXAM = re.compile(
    r"""^(?:
        (?:PORTABLE\s+)?(?:CT|CTA|MR|MRA|MRV|MRI)\b.*\b(?:HEAD|BRAIN)\b
      | PORTABLE\s+HEAD\s+CT\b
      | (?:CTA|MRA)\s+NECK\b
      | CT\s+BRAIN\s+PERFUSION\b
      | ED\s+(?:CODE\s+)?STROKE\b
      | STROKE\s+PROTOCOL\b
    )""",
    re.VERBOSE,
)
_NOT_NEURO = re.compile(r"FUNCTIONAL|SCOUTS? ONLY|MS CLINIC")


def is_neuro_exam(exam_name: object) -> bool:
    if not isinstance(exam_name, str):
        return False
    name = re.sub(r"\s+", " ", exam_name.strip().upper())
    return bool(_NEURO_EXAM.match(name)) and not _NOT_NEURO.search(name)


# Report sections about how the scan was acquired; no clinical content.
_RAD_HEADER = re.compile(r"^[ \t]*([A-Z][A-Z0-9 /()&,\-]{1,40}):", re.MULTILINE)
_RAD_DROP = re.compile(r"^(?:TECHNIQUE|DOSE|DLP|TOTAL DLP|CTDI|CTDIVOL|CTDI ?VOL)$")


def strip_radiology_boilerplate(report: object) -> str:
    """Remove TECHNIQUE and DOSE sections; each runs to the next upper-case header line."""
    if not isinstance(report, str):
        return ""
    headers = list(_RAD_HEADER.finditer(report))
    if not headers:
        return report
    pieces, pos = [], 0
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(report)
        if _RAD_DROP.match(m.group(1).strip()):
            pieces.append(report[pos:m.start()])
            pos = end
    pieces.append(report[pos:])
    return "".join(pieces)


def build_radiology_text(reports: Iterable[str], exam_names: Iterable[Optional[str]]) -> str:
    """Join reports in the order given, each starting with its examination line."""
    parts = []
    for report, exam in zip(reports, exam_names):
        body = clean_text(strip_radiology_boilerplate(report))
        if not body:
            continue
        exam_clean = clean_text(exam)
        if not body.startswith("examination:") and exam_clean:
            body = f"examination: {exam_clean} {body}"
        parts.append(body)
    return " ".join(parts)


def build_model_text(clinical: str, radiology: str) -> str:
    """The paper's input string (Eq. 8), with its placeholders for a missing stream."""
    cli = clinical if has_content(clinical) else CLINICAL_PLACEHOLDER
    rad = radiology if has_content(radiology) else RADIOLOGY_PLACEHOLDER
    return f"clinical: {cli} {SEP_TOKEN} radiology: {rad}"
