"""Step 1 of "answers first, text second": sample a TRUE patient as structured facts.

The case mix follows the cited epidemiology (bns/knowledge/epidemiology.py); stage is
computed with the real staging rules, so every case is internally consistent. Nothing
here is a real person.
"""

from __future__ import annotations

import random

from bns.knowledge import epidemiology as epi
from bns.knowledge import resources, staging


def pick(rng: random.Random, weights: dict):
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# --------------------------------------------------------------------- shared

def _demographics(rng, cancer):
    a = epi.AGE[cancer]
    age = int(clamp(round(rng.gauss(a["mean"], a["sd"])), a["min"], a["max"]))
    sex = "female" if cancer == "breast" else rng.choice(["male", "male", "female", "female", "male"])
    return age, sex


def _ecog(rng, distant: bool):
    e = pick(rng, epi.ECOG.get("weights"))
    if distant and e < 3 and rng.random() < 0.25:
        e += 1
    return e


def _facility(rng):
    tier = pick(rng, resources.TIER_WEIGHTS)
    return {"tier": tier, **resources.CAPABILITIES[tier]}


# ----------------------------------------------------------------------- lung

LOBES = {"R": ["right upper lobe", "right middle lobe", "right lower lobe"],
         "L": ["left upper lobe", "left lower lobe"]}
N2_STATIONS = {"R": ["4R", "2R", "7"], "L": ["4L", "5", "7", "6"]}
EXTRATHORACIC = ["liver", "bone", "brain", "adrenal"]


def _lung_nodes(rng, n: str, side: str) -> list[str]:
    other = "L" if side == "R" else "R"
    if n == "N0":
        return []
    if n == "N1":
        return [rng.choice([f"10{side}", f"11{side}"])]
    if n == "N2a":
        return [rng.choice(N2_STATIONS[side])]
    if n == "N2b":
        return rng.sample(N2_STATIONS[side], 2)
    # N3: contralateral mediastinal or supraclavicular, usually with ipsilateral disease too
    return [rng.choice(N2_STATIONS[side]), rng.choice([f"4{other}", f"1{side}", f"1{other}"])]


def _lung_mets(rng, m: str) -> list[dict]:
    if m == "M0":
        return []
    if m == "M1a":
        return [{"site": rng.choice(["pleural effusion", "contralateral lung"]), "count": 1}]
    if m == "M1b":
        return [{"site": rng.choice(EXTRATHORACIC), "count": 1}]
    if m == "M1c1":
        return [{"site": rng.choice(EXTRATHORACIC), "count": rng.randint(2, 5)}]
    sites = rng.sample(EXTRATHORACIC, rng.randint(2, 3))
    return [{"site": s, "count": rng.randint(1, 4)} for s in sites]


def _lung_drivers(rng, histology: str, population: str) -> dict:
    out = {"egfr": "negative", "alk": "negative", "ros1": "negative",
           "braf_v600e": "negative", "kras": "negative"}
    if histology == "squamous cell carcinoma":
        return out  # drivers are rare in squamous histology; kept negative
    if rng.random() < epi.EGFR_RATE["by_population"][population]:
        out["egfr"] = pick(rng, {"exon19del": 50, "L858R": 40, "exon20ins": 10})
        return out
    r = epi.OTHER_DRIVERS_WESTERN["rates"]
    roll = rng.random()
    if roll < r["ALK"]:
        out["alk"] = "positive"
    elif roll < r["ALK"] + r["ROS1"]:
        out["ros1"] = "positive"
    elif roll < r["ALK"] + r["ROS1"] + epi.BRAF_V600E_RATE["rate"]:
        out["braf_v600e"] = "positive"
    elif roll < r["ALK"] + r["ROS1"] + epi.BRAF_V600E_RATE["rate"] + r["KRAS"]:
        out["kras"] = "G12C" if rng.random() < epi.KRAS_G12C_SHARE["share_of_kras"] else "other"
    return out


def _pdl1_tps(rng) -> int:
    band = pick(rng, epi.PDL1_TPS["weights"])
    if band == ">=50%":
        return rng.choice([50, 55, 60, 70, 80, 90, 95])
    if band == "1-49%":
        return rng.choice([1, 5, 10, 15, 20, 30, 40, 45])
    return 0


def make_lung(rng: random.Random, case_id: str, population: str) -> dict:
    group = pick(rng, epi.LUNG_HISTOLOGY["weights"])
    histology = "small cell carcinoma" if group == "SCLC" else pick(rng, epi.NSCLC_SUBTYPE["weights"])
    seer = pick(rng, epi.NSCLC_SEER_STAGE["weights"])
    if group == "SCLC" and seer == "localized":
        seer = "regional"  # SCLC is rarely node-negative at presentation
    side = "R" if rng.random() < 0.55 else "L"
    lobe = rng.choice(LOBES[side])
    descriptors: list[str] = []

    if seer == "localized":
        size = rng.choice([9, 12, 15, 18, 22, 26, 29, 33, 37, 42, 46, 55])
        n, m = "N0", "M0"
    elif seer == "regional":
        size = rng.randint(15, 75)
        n = pick(rng, {"N1": 35, "N2a": 25, "N2b": 20, "N3": 10, "N0": 10})
        m = "M0"
        if n == "N0":
            descriptors = [rng.choice(["chest_wall_invasion", "separate_nodule_same_lobe",
                                       "mediastinal_invasion"])]
    else:
        size = rng.randint(20, 85)
        n = pick(rng, {"N0": 15, "N1": 15, "N2a": 20, "N2b": 25, "N3": 25})
        m = pick(rng, {"M1a": 25, "M1b": 25, "M1c1": 20, "M1c2": 30})

    stations = _lung_nodes(rng, n, side)
    mets = _lung_mets(rng, m)
    t = staging.lung_t(size, descriptors)
    n_calc = staging.lung_n(stations, side)
    m_calc = staging.lung_m(mets)
    assert n_calc == n and m_calc == m, (n, n_calc, m, m_calc)
    stage = staging.lung_stage(t, n, m)

    age, sex = _demographics(rng, "lung")
    drivers = _lung_drivers(rng, histology, population) if group == "NSCLC" else None
    never_smoker_p = 0.55 if drivers and drivers["egfr"] != "negative" else 0.12
    if rng.random() < never_smoker_p:
        smoking_status, pack_years = "never", 0
    else:
        smoking_status = "current" if rng.random() < 0.4 else "former"
        pack_years = rng.choice([10, 15, 20, 25, 30, 35, 40, 45, 50, 60])

    distant = m != "M0"
    ecog = _ecog(rng, distant)
    comorb_pool = list(epi.LUNG_COMORBIDITIES)
    comorbidities = rng.sample(comorb_pool, rng.choice([0, 1, 1, 2, 2, 3]))
    if smoking_status != "never" and "COPD" not in comorbidities and rng.random() < 0.35:
        comorbidities.append("COPD")

    symptoms = []
    if seer != "localized" or rng.random() < 0.5:
        symptoms += rng.sample(["cough", "dyspnoea", "haemoptysis", "chest pain", "weight loss"],
                               rng.randint(1, 3))
    sites = {x["site"] for x in mets}
    if "bone" in sites:
        symptoms.append("bone pain")
    if "brain" in sites:
        symptoms.append("headache")

    return {
        "case_id": case_id, "cancer": "lung", "population": population,
        "age": age, "sex": sex, "ecog": ecog,
        "smoking_status": smoking_status, "smoking_pack_years": pack_years,
        "comorbidities": comorbidities, "symptoms": symptoms,
        "histology": histology, "histology_group": group,
        "side": side, "tumor_location": lobe, "tumor_size_mm": size, "descriptors": descriptors,
        "nodal_stations": stations, "metastases": mets,
        "t": t, "n": n, "m": m, "stage": stage,
        "sclc_extent": staging.sclc_extent(m) if group == "SCLC" else None,
        "drivers": drivers,
        "pdl1_tps": _pdl1_tps(rng) if group == "NSCLC" else None,
        "facility": _facility(rng),
    }


# --------------------------------------------------------------------- breast

QUADRANTS = ["upper outer quadrant", "upper inner quadrant", "lower outer quadrant",
             "lower inner quadrant", "retroareolar region"]
BREAST_METS = ["bone", "liver", "lung", "brain"]


def make_breast(rng: random.Random, case_id: str, population: str) -> dict:
    subtype = pick(rng, epi.BREAST_SUBTYPES["weights"])
    receptors_unknown = subtype == "unknown"
    if receptors_unknown:  # a real subtype exists; the documents just don't have it yet
        known = {k: v for k, v in epi.BREAST_SUBTYPES["weights"].items() if k != "unknown"}
        subtype = pick(rng, known)
    hr_pos = subtype.startswith("HR+")
    her2_pos = subtype.endswith("HER2+")

    seer = pick(rng, epi.BREAST_SEER_STAGE["weights"])
    side = rng.choice(["left", "right"])
    location = f"{side} breast {rng.choice(QUADRANTS)}"
    skin = False
    nodes: list[dict] = []
    mets: list[dict] = []
    if seer == "localized":
        size = rng.choice([6, 9, 12, 14, 16, 18, 21, 24, 28, 32, 38, 45, 58])
    elif seer == "regional":
        size = rng.randint(12, 70)
        pattern = pick(rng, {"N1": 60, "N2": 18, "N3": 12, "T4": 10})
        if pattern == "N1":
            nodes = [{"region": "axillary", "fixed": False}]
        elif pattern == "N2":
            nodes = [{"region": "axillary", "fixed": True}]
        elif pattern == "N3":
            nodes = [{"region": "axillary", "fixed": False},
                     {"region": rng.choice(["supraclavicular", "infraclavicular"]), "fixed": False}]
        else:
            skin = True
            nodes = [{"region": "axillary", "fixed": False}] if rng.random() < 0.6 else []
    else:
        size = rng.randint(15, 75)
        nodes = [{"region": "axillary", "fixed": rng.random() < 0.3}] if rng.random() < 0.7 else []
        chosen = rng.sample(BREAST_METS, rng.choice([1, 1, 2]))
        mets = [{"site": s, "count": rng.randint(1, 4)} for s in chosen]

    t = staging.breast_t(size, skin_or_chest_wall=skin)
    n = staging.breast_n(nodes)
    m = "M1" if mets else "M0"
    stage = staging.breast_stage(t, n, m)

    age, _ = _demographics(rng, "breast")
    menopausal = "postmenopausal" if (age >= 55 or (age >= 46 and rng.random() < 0.5)) else "premenopausal"

    # receptors
    if hr_pos:
        er = rng.choice([5, 8]) if rng.random() < 0.04 else rng.choice([60, 70, 80, 90, 95, 100])
        pr = 0 if rng.random() < 0.15 else rng.choice([5, 10, 20, 40, 60, 80, 90])
    else:
        er, pr = 0, 0
    if her2_pos:
        her2_ihc, her2_ish = ("3+", "not performed") if rng.random() < 0.8 else ("2+", "amplified")
    else:
        band = pick(rng, epi.HER2_NEGATIVE_SPLIT["weights"])
        her2_ihc, her2_ish = {"IHC 0": ("0", "not performed"), "IHC 1+": ("1+", "not performed"),
                              "IHC 2+/ISH-": ("2+", "not amplified")}[band]
    tnbc = not hr_pos and not her2_pos
    grade = (pick(rng, {2: 15, 3: 85}) if tnbc else pick(rng, {2: 40, 3: 60}) if her2_pos
             else pick(rng, {1: 25, 2: 50, 3: 25}))
    ki67 = (rng.randint(40, 90) if tnbc else rng.randint(20, 60) if her2_pos else rng.randint(5, 30))
    histology = pick(rng, {"invasive ductal carcinoma": 85, "invasive lobular carcinoma": 15})
    if not hr_pos:
        histology = "invasive ductal carcinoma"

    brca_tested = tnbc or age < 45 or m == "M1"
    brca = None
    if brca_tested:
        p = 0.10 if tnbc else 0.05  # assumption
        brca = rng.choice(["BRCA1", "BRCA2"]) if rng.random() < p else "negative"
    pdl1_cps = rng.choice([1, 5, 12, 15, 20, 30]) if (tnbc and m == "M1") else None

    distant = m == "M1"
    ecog = _ecog(rng, distant)
    if not distant and ecog == 3:
        ecog = 2
    comorbidities = rng.sample(epi.BREAST_COMORBIDITIES, rng.choice([0, 0, 1, 1, 2]))
    symptoms = []
    if rng.random() < 0.6 or seer != "localized":
        symptoms.append("palpable breast lump")
    if skin:
        symptoms.append("skin changes")
    if any(x["site"] == "bone" for x in mets):
        symptoms.append("bone pain")
    if any(x["site"] == "lung" for x in mets):
        symptoms.append("dyspnoea")

    return {
        "case_id": case_id, "cancer": "breast", "population": population,
        "age": age, "sex": "female", "ecog": ecog, "menopausal_status": menopausal,
        "comorbidities": comorbidities, "symptoms": symptoms,
        "histology": histology, "grade": grade, "subtype": subtype,
        "receptors_unknown": receptors_unknown,
        "er_pct": er, "pr_pct": pr, "her2_ihc": her2_ihc, "her2_ish": her2_ish, "ki67_pct": ki67,
        "side": side, "tumor_location": location, "tumor_size_mm": size, "skin_involvement": skin,
        "nodes": nodes, "metastases": mets,
        "t": t, "n": n, "m": m, "stage": stage,
        "brca": brca, "pdl1_cps": pdl1_cps,
        # The operation the breast surgeon plans, stated in the consult note (no random draw, so adding it
        # changed nothing else in any case): mastectomy for N2/N3 or T4 disease, as the answer key's surgeon
        # plans after neoadjuvant therapy; breast-conserving surgery otherwise; none when metastatic.
        "planned_breast_surgery": (None if m == "M1" else
                                   "mastectomy" if t.startswith("T4") or n[:2] in ("N2", "N3")
                                   else "breast-conserving surgery"),
        "facility": _facility(rng),
    }


# --------------------------------------------------------------- recurrences

def add_history(rng: random.Random, p: dict) -> None:
    """About 1 in 6 distant cases are recurrences after earlier curative treatment."""
    p["prior_treatments"] = []
    p["prior_radiation"] = False
    p["toxicities"] = []
    if p["m"] in ("M0",) or rng.random() > 0.18:
        return
    years_ago = rng.randint(2, 6)
    if p["cancer"] == "breast":
        p["prior_treatments"] = [f"lumpectomy and sentinel node biopsy {years_ago} years ago",
                                 "adjuvant doxorubicin-cyclophosphamide then paclitaxel"]
        p["prior_radiation"] = True
        p["prior_treatments"].append("whole-breast radiotherapy")
        if p["subtype"].startswith("HR+"):
            p["prior_treatments"].append("adjuvant tamoxifen")
        p["toxicities"] = rng.choice([["peripheral sensory neuropathy grade 2"], ["fatigue grade 1"], []])
    else:
        p["prior_treatments"] = [f"lobectomy {years_ago} years ago", "adjuvant cisplatin-vinorelbine"]
        if rng.random() < 0.3:
            p["prior_radiation"] = True
            p["prior_treatments"].append("postoperative thoracic radiotherapy")
        p["toxicities"] = rng.choice([["peripheral sensory neuropathy grade 1"],
                                      ["hearing impairment grade 2"], []])
    p["recurrent"] = True
