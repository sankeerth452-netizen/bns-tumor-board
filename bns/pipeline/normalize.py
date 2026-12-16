"""Deterministic normalisation of extracted values (units, synonyms, enum spelling).

The design PDF asks for "deterministic rules for numbers/units": the LLM proposes a
value, these rules turn "3.2 cm" into 32 (mm), "shortness of breath" into "dyspnoea", "Ex-smoker"
into "former", and reject values outside the schema.
"""

from __future__ import annotations

import re

from bns.schema import FIELDS, NONE, NOT_TESTED, PENDING

SYNONYMS = {
    # symptoms
    "shortness of breath": "dyspnoea", "dyspnea": "dyspnoea", "breathlessness": "dyspnoea",
    "exertional breathlessness": "dyspnoea", "sob": "dyspnoea",
    "hemoptysis": "haemoptysis", "blood-streaked sputum": "haemoptysis",
    "persistent cough": "cough", "dry cough": "cough",
    "pleuritic chest pain": "chest pain",
    "unintentional weight loss": "weight loss", "unintentional weight loss of 6 kg": "weight loss",
    "lower back pain": "bone pain", "back pain": "bone pain",
    "morning headaches": "headache", "headaches": "headache",
    "self-detected breast lump": "palpable breast lump", "breast lump": "palpable breast lump",
    "lump": "palpable breast lump",
    "skin dimpling and redness": "skin changes",
    # histology
    "invasive adenocarcinoma": "adenocarcinoma", "invasive adenocarcinoma, acinar predominant": "adenocarcinoma",
    "squamous cell carcinoma, keratinising": "squamous cell carcinoma",
    "non-small cell carcinoma, not otherwise specified": "non-small cell carcinoma NOS",
    "non-small cell carcinoma nos": "non-small cell carcinoma NOS", "nsclc nos": "non-small cell carcinoma NOS",
    "invasive carcinoma of no special type": "invasive ductal carcinoma",
    "invasive carcinoma of no special type (ductal)": "invasive ductal carcinoma",
    "invasive ductal carcinoma (nst)": "invasive ductal carcinoma", "idc": "invasive ductal carcinoma",
    "ilc": "invasive lobular carcinoma",
    # smoking / misc enums
    "ex-smoker": "former", "former smoker": "former", "current smoker": "current", "smokes": "current",
    "never smoker": "never", "lifelong non-smoker": "never", "non-smoker": "never",
    "woman": "female", "man": "male", "f": "female", "m": "male",
    "exon 19 deletion": "exon19del", "exon 19 del": "exon19del", "exon19 deletion": "exon19del",
    "exon 21 l858r": "L858R", "l858r": "L858R", "exon 20 insertion": "exon20ins",
    "detected": "positive", "rearrangement detected": "positive", "fusion detected": "positive",
    "not detected": "negative", "no mutation detected": "negative", "wild type": "negative",
    "wild-type": "negative", "p.g12c": "G12C", "g12c": "G12C",
    "next-generation sequencing": "NGS", "ngs panel": "NGS",
}

SYN_KEYS_BY_LEN = sorted(SYNONYMS, key=len, reverse=True)

UNITS = re.compile(r"(\d+(?:\.\d+)?)\s*(cm|mm)\b", re.I)
INT = re.compile(r"-?\d+")


def to_mm(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(round(v))
    m = UNITS.search(str(v))
    if m:
        num = float(m.group(1))
        return int(round(num * 10 if m.group(2).lower() == "cm" else num))
    m = INT.search(str(v))
    return int(m.group()) if m else None


def _canon(s: str) -> str:
    key = s.strip().strip(".").lower()
    return SYNONYMS.get(key, s.strip().strip("."))


def normalize(field: str, value):
    """Return the canonical value for `field`, or None if it cannot be made valid."""
    spec = FIELDS.get(field)
    if spec is None or value is None:
        return None
    kind = spec["kind"]
    if isinstance(value, str) and value.strip().lower() in ("", "null", "unknown", "n/a"):
        return None
    if field == "tumor_size_mm":
        return to_mm(value)
    if kind == "int":
        if isinstance(value, str) and value.strip().startswith("<1"):
            return 0
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        m = INT.search(str(value))
        return int(m.group()) if m else None
    if kind == "int_or_pending":
        if isinstance(value, str) and PENDING in value.lower():
            return PENDING
        return normalize_int(value)
    if kind == "bool":
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in ("yes", "true", "available", "y"):
            return True
        if s in ("no", "false", "not available", "unavailable", "n"):
            return False
        return None
    if kind == "enum":
        s = str(value).strip()
        if PENDING in s.lower():
            s = PENDING
        if "not tested" in s.lower():
            s = NOT_TESTED
        s = _canon(s)
        if field == "smoking_status":
            s = _canon(s.split(",")[0])
        for allowed in spec["values"]:
            if s.lower() == allowed.lower():
                return allowed
        low = s.lower()
        allowed_low = {a.lower(): a for a in spec["values"]}
        for key in SYN_KEYS_BY_LEN:  # synonym phrase inside a longer string, longest first
            if key in low and SYNONYMS[key].lower() in allowed_low:
                return allowed_low[SYNONYMS[key].lower()]
        for allowed in spec["values"]:  # lenient containment, e.g. "BRCA1 pathogenic"
            if allowed.lower() in s.lower() and len(allowed) > 2:
                return allowed
        return None
    if kind in ("list", "enum_list"):
        s = str(value).strip()
        if s.lower() in ("none", "no", "nil", "negative"):
            return NONE
        s = _canon(s)
        if kind == "enum_list":
            for allowed in spec["values"]:
                if s.lower() == allowed.lower():
                    return allowed
            return None
        if field == "nodal_stations":
            m = re.search(r"\b(\d{1,2}[RL]?)\b", s.upper())
            return m.group(1) if m else None
        if field == "metastatic_sites":
            return _met(s)
        return s.lower() if field in ("symptoms", "comorbidities") else s
    if kind == "text":
        s = str(value).strip().strip(".")
        if field in ("clinical_t", "clinical_n", "clinical_m"):
            s = s.upper().lstrip("C").replace("T1MI", "T1mi")
            s = re.sub(r"^([TNM]\d)([A-C])", lambda m: m.group(1) + m.group(2).lower(), s)
            s = re.sub(r"^(M1c)(\d)", r"\1\2", s)
        if field == "tumor_location":
            s = s.lower()
        return s
    return value


def normalize_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    m = INT.search(str(value))
    return int(m.group()) if m else None


MET_SITES = {"hepatic": "liver", "liver": "liver", "osseous": "bone", "bone": "bone", "bony": "bone",
             "intracranial": "brain", "brain": "brain", "adrenal": "adrenal", "pulmonary": "lung",
             "lung": "lung", "pleural": "pleural effusion", "contralateral": "contralateral lung"}


def _met(s: str) -> str | None:
    low = s.lower()
    if ":" in low:
        site, _, mult = low.partition(":")
        if site in ("liver", "bone", "brain", "adrenal", "lung", "pleural effusion", "contralateral lung") \
                and mult in ("single", "multiple"):
            return f"{site}:{mult}"
    site = None
    for k in ("contralateral", "pleural", "hepatic", "liver", "osseous", "bone", "bony", "intracranial",
              "brain", "adrenal", "pulmonary", "lung"):
        if k in low:
            site = MET_SITES[k]
            break
    if site is None:
        return None
    if site in ("pleural effusion", "contralateral lung"):
        return f"{site}:single"
    mult = "multiple" if any(w in low for w in ("multiple", "several", "numerous", "metastases")) else "single"
    return f"{site}:{mult}"


def norm_for_compare(field: str, value):
    """Canonical comparable form used by the evaluator."""
    v = normalize(field, value) if not isinstance(value, (bool,)) else value
    if isinstance(v, str):
        return v.strip().lower()
    return v
