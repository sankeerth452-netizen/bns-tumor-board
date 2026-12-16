"""Deterministic staging rules.

Lung: IASLC/AJCC TNM 9th edition (effective January 2025). T categories are unchanged
from the 8th edition. N2 is split into N2a (one ipsilateral mediastinal/subcarinal
station) and N2b (several stations). M1c is split into M1c1 (several deposits in ONE
extrathoracic organ system) and M1c2 (several organ systems). Relative to the 8th-edition
grid, four cells moved (source TNM9_LUNG, section 1.3):
    T1 N1   IIB  -> IIA
    T1 N2a  IIIA -> IIB
    T2 N2b  IIIA -> IIIB
    T3 N2a  IIIB -> IIIA
M1c1 and M1c2 are both stage IVB.

Breast: AJCC 8th edition anatomic stage groups (source AJCC8_BREAST). The prognostic
stage (which also uses grade, ER, PR, HER2) is deliberately not modelled.

These functions are used twice: by the data generator to build the "truth", and by the
pipeline's rule layer to derive stage from extracted facts. Using one implementation for
both is intentional; the tests check the grid cell by cell against the cited changes.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- lung

LUNG_T_ORDER = ["T1mi", "T1a", "T1b", "T1c", "T2a", "T2b", "T3", "T4"]

# descriptor -> minimum T category it forces
LUNG_T_DESCRIPTORS = {
    "visceral_pleural_invasion": "T2a",
    "main_bronchus_involvement": "T2a",
    "chest_wall_invasion": "T3",
    "separate_nodule_same_lobe": "T3",
    "mediastinal_invasion": "T4",
    "separate_nodule_other_ipsilateral_lobe": "T4",
}


def _max_t(a: str, b: str, order: list[str]) -> str:
    return a if order.index(a) >= order.index(b) else b


def lung_t(size_mm: float, descriptors: list[str] | None = None) -> str:
    """T category from the largest tumour dimension (mm) plus invasion descriptors."""
    if size_mm <= 10:
        t = "T1a"
    elif size_mm <= 20:
        t = "T1b"
    elif size_mm <= 30:
        t = "T1c"
    elif size_mm <= 40:
        t = "T2a"
    elif size_mm <= 50:
        t = "T2b"
    elif size_mm <= 70:
        t = "T3"
    else:
        t = "T4"
    for d in descriptors or []:
        t = _max_t(t, LUNG_T_DESCRIPTORS[d], LUNG_T_ORDER)
    return t


_STATION = re.compile(r"^(\d+)([RL]?)$")
LUNG_N_ORDER = ["N0", "N1", "N2a", "N2b", "N3"]


def lung_n(stations: list[str], tumor_side: str) -> str:
    """N category from involved IASLC nodal stations, e.g. ["4R", "7"], tumour side "R"/"L".

    1R/1L (supraclavicular / low cervical)       -> N3
    10-14, same side (hilar / intrapulmonary)    -> N1, other side -> N3
    2-9, same side or midline (7 is subcarinal)  -> N2 (counted by station), other side -> N3
    Stations 5 and 6 are left-sided by anatomy.
    """
    if not stations:
        return "N0"
    n3 = False
    n1 = False
    n2_stations: set[str] = set()
    for raw in stations:
        m = _STATION.match(raw.strip().upper())
        if not m:
            raise ValueError(f"unrecognised nodal station: {raw!r}")
        num, side = int(m.group(1)), m.group(2)
        if num in (5, 6):
            side = "L"
        if num == 1:
            n3 = True
        elif num >= 10:
            if side == tumor_side:
                n1 = True
            else:
                n3 = True
        else:
            if side in ("", tumor_side):
                n2_stations.add(f"{num}{side}")
            else:
                n3 = True
    if n3:
        return "N3"
    if len(n2_stations) >= 2:
        return "N2b"
    if len(n2_stations) == 1:
        return "N2a"
    return "N1" if n1 else "N0"


THORACIC_M1A_SITES = {"contralateral lung", "pleura", "pleural effusion", "pericardial effusion"}


def lung_m(metastases: list[dict]) -> str:
    """M category from a list of {"site": str, "count": int}.

    M1a: contralateral lung nodule, pleural/pericardial nodules or malignant effusion.
    M1b: a single extrathoracic metastasis.
    M1c1: several extrathoracic metastases in one organ system.
    M1c2: extrathoracic metastases in several organ systems.
    """
    if not metastases:
        return "M0"
    extra = [m for m in metastases if m["site"] not in THORACIC_M1A_SITES]
    if not extra:
        return "M1a"
    organs = {m["site"] for m in extra}
    if len(organs) > 1:
        return "M1c2"
    if sum(int(m.get("count", 1)) for m in extra) > 1:
        return "M1c1"
    return "M1b"


def _t_band(t: str) -> str:
    """Collapse T1mi/T1a/T1b/T1c -> T1 and T2a/T2b -> T2 for N1-N3 rows."""
    if t.startswith("T1"):
        return "T1"
    if t.startswith("T2"):
        return t  # T2a vs T2b only matters in N0 row; N1+ rows treat them alike
    return t


LUNG_GRID_N0 = {"T1mi": "IA1", "T1a": "IA1", "T1b": "IA2", "T1c": "IA3",
                "T2a": "IB", "T2b": "IIA", "T3": "IIB", "T4": "IIIA"}
LUNG_GRID = {
    "N1":  {"T1": "IIA",  "T2a": "IIB",  "T2b": "IIB",  "T3": "IIIA", "T4": "IIIA"},
    "N2a": {"T1": "IIB",  "T2a": "IIIA", "T2b": "IIIA", "T3": "IIIA", "T4": "IIIB"},
    "N2b": {"T1": "IIIA", "T2a": "IIIB", "T2b": "IIIB", "T3": "IIIB", "T4": "IIIB"},
    "N3":  {"T1": "IIIB", "T2a": "IIIB", "T2b": "IIIB", "T3": "IIIC", "T4": "IIIC"},
}


def lung_stage(t: str, n: str, m: str) -> str:
    """TNM 9th edition stage group, e.g. lung_stage("T1c", "N2a", "M0") -> "IIB"."""
    if m in ("M1a", "M1b"):
        return "IVA"
    if m in ("M1c", "M1c1", "M1c2"):
        return "IVB"
    if m != "M0":
        raise ValueError(f"unknown M category {m!r}")
    if n == "N0":
        return LUNG_GRID_N0[t]
    return LUNG_GRID[n][_t_band(t)]


def sclc_extent(m: str) -> str:
    """Limited vs extensive stage (NCI_PDQ_SCLC): distant metastasis (M1) is always extensive.

    PDQ notes there is no universally accepted definition; we use the M0 / M1 split and
    do not model the T3-4 multiple-nodule exception.
    """
    return "limited" if m == "M0" else "extensive"


# ------------------------------------------------------------------------- breast

BREAST_T_ORDER = ["T1mi", "T1a", "T1b", "T1c", "T2", "T3", "T4"]


def breast_t(size_mm: float, skin_or_chest_wall: bool = False, inflammatory: bool = False) -> str:
    if inflammatory or skin_or_chest_wall:
        return "T4"
    if size_mm <= 1:
        return "T1mi"
    if size_mm <= 5:
        return "T1a"
    if size_mm <= 10:
        return "T1b"
    if size_mm <= 20:
        return "T1c"
    if size_mm <= 50:
        return "T2"
    return "T3"


BREAST_N_ORDER = ["N0", "N1", "N2", "N3"]


def breast_n(nodes: list[dict]) -> str:
    """Clinical N from a list of {"region": ..., "fixed": bool}.

    regions: "axillary" (level I/II), "internal mammary", "infraclavicular", "supraclavicular".
    N1: movable ipsilateral level I/II axillary nodes.
    N2: fixed/matted axillary nodes, or internal mammary nodes without axillary nodes.
    N3: infraclavicular or supraclavicular nodes, or internal mammary WITH axillary nodes.
    """
    if not nodes:
        return "N0"
    regions = {n["region"] for n in nodes}
    if "infraclavicular" in regions or "supraclavicular" in regions:
        return "N3"
    if "internal mammary" in regions and "axillary" in regions:
        return "N3"
    if "internal mammary" in regions:
        return "N2"
    if any(n.get("fixed") for n in nodes if n["region"] == "axillary"):
        return "N2"
    return "N1"


def breast_stage(t: str, n: str, m: str) -> str:
    """AJCC 8th edition anatomic stage group for invasive breast cancer."""
    if m == "M1":
        return "IV"
    if n == "N3":
        return "IIIC"
    if t == "T4":
        return "IIIB"
    if n == "N2":
        return "IIIA"
    if t == "T3":
        return "IIIA" if n == "N1" else "IIB"
    if t == "T2":
        return "IIB" if n == "N1" else "IIA"
    # T1 (any subcategory)
    return "IIA" if n == "N1" else "IA"


# ------------------------------------------------------------------------ helpers

def stage_bucket(stage: str) -> str:
    """'IIIA' -> 'III', 'IA2' -> 'I', 'IVB' -> 'IV'."""
    m = re.match(r"^(IV|III|II|I)", stage)
    if not m:
        raise ValueError(f"not a stage group: {stage!r}")
    return m.group(1)
