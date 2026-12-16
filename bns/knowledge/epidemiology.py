"""Population numbers that shape the synthetic case mix.

Every table carries the source id it came from (see bns/sources.py). Values marked
ASSUMPTION are placeholders we could not source in the 2026-12-04 search; they are
listed on the website's Data page so nobody mistakes them for evidence.
"""

# ----------------------------------------------------------------------- breast

# SEER 21, 2018-2022. "unknown" is kept: those cases get an incomplete receptor work-up.
BREAST_SUBTYPES = {
    "source": "SEER_BREAST_SUBTYPES",
    "weights": {
        "HR+/HER2-": 69.8,
        "HR-/HER2-": 10.7,   # triple negative
        "HR+/HER2+": 9.4,
        "HR-/HER2+": 3.9,
        "unknown": 5.9,
    },
}

# CDC 2019-2023: about two-thirds localized, one in four regional, 6% distant.
BREAST_SEER_STAGE = {
    "source": "CDC_BREAST_STAGE",
    "weights": {"localized": 66.0, "regional": 25.0, "distant": 6.0},
}

# PDQ (verbatim): HER2-low = IHC 1+, or IHC 2+ with negative ISH; about 60% of
# HER2-negative metastatic tumours. We apply the same split to all HER2-negative cases.
HER2_NEGATIVE_SPLIT = {
    "source": "NCI_PDQ_BREAST",
    "weights": {"IHC 0": 40.0, "IHC 1+": 35.0, "IHC 2+/ISH-": 25.0},
    "note": "60% HER2-low is from PDQ; the 35/25 split between 1+ and 2+/ISH- is an assumption.",
}

# ------------------------------------------------------------------------- lung

LUNG_HISTOLOGY = {
    "source": "ASSUMPTION",
    "weights": {"NSCLC": 85.0, "SCLC": 15.0},
    "note": "Commonly cited 85/15 split; Synthea's lung module uses the same 0.85/0.15. Verify.",
}

NSCLC_SUBTYPE = {
    "source": "ASSUMPTION",
    "weights": {"adenocarcinoma": 60.0, "squamous cell carcinoma": 30.0,
                "non-small cell carcinoma NOS": 10.0},
    "note": "Approximate; replace with a sourced split.",
}

# SEER CSR 2010-2016, NSCLC (unknown ~2% dropped).
NSCLC_SEER_STAGE = {
    "source": "SEER_NSCLC_STAGE",
    "weights": {"localized": 20.0, "regional": 24.0, "distant": 54.0},
}

# EGFR prevalence depends heavily on population (stage III/IV meta-analysis).
EGFR_RATE = {
    "source": "EGFR_META_2016",
    "by_population": {"western": 0.128, "asian": 0.491},
}

# Western ranges from the drivers review; we take a point inside each range.
OTHER_DRIVERS_WESTERN = {
    "source": "DRIVERS_REVIEW",
    "rates": {"ALK": 0.04, "ROS1": 0.015, "KRAS": 0.27},
    "note": "ALK 2-7%, ROS1 1-2%, KRAS 22-33% (Western). KRAS G12C taken as ~40% of KRAS (assumption). "
            "Drivers are treated as mutually exclusive.",
}
BRAF_V600E_RATE = {"source": "ASSUMPTION", "rate": 0.02}
KRAS_G12C_SHARE = {"source": "ASSUMPTION", "share_of_kras": 0.40}

PDL1_TPS = {
    "source": "ASSUMPTION",
    "weights": {">=50%": 30.0, "1-49%": 35.0, "<1%": 35.0},
    "note": "No pooled source found on 2026-12-04. Placeholder only.",
}

# ------------------------------------------------------------------ demographics

AGE = {
    "source": "ASSUMPTION",
    "lung": {"mean": 70, "sd": 9, "min": 38, "max": 89},
    "breast": {"mean": 62, "sd": 12, "min": 28, "max": 90},
    "note": "Approximate ages at diagnosis; replace with SEER age tables.",
}

ECOG = {
    "source": "ASSUMPTION",
    "weights": {0: 30.0, 1: 45.0, 2: 17.0, 3: 8.0},
    "note": "Illustrative performance-status mix.",
}

LUNG_COMORBIDITIES = ["COPD", "hypertension", "type 2 diabetes", "coronary artery disease",
                      "chronic kidney disease stage 3", "atrial fibrillation"]
BREAST_COMORBIDITIES = ["hypertension", "type 2 diabetes", "hypothyroidism", "osteoporosis",
                        "obesity", "depression"]
