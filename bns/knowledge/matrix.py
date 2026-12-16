"""The locked guideline matrix: deterministic specialist decisions from a case capsule.

Two uses:
  1. Reference answers for evaluation (run on the GOLD capsule built from the answer key).
  2. The "rules" baseline backend (run on the capsule built from regex extraction).

Each decision cites snippet ids from bns/knowledge/guidelines.py. Decisions are
deliberately coarse (a category plus a short plan); they are a test oracle for synthetic
data, NOT clinical advice, and need clinician review before any reported result.

Output per agent (extends the JSON in the BNS design PDF):
  agent, assessment, recommendation (category code), plan_ideal, plan_resource_adapted,
  intent (curative | palliative | deferred | n/a), stage_used, source_ids,
  guideline_evidence_ids, missing, safety_flags, review_required
"""

from __future__ import annotations

from bns.knowledge import staging
from bns.pipeline.capsule import val

AGENTS = ["radiology", "pathology", "surgery", "medical_oncology", "radiation_oncology", "supportive_care"]
AGENT_LABELS = {"radiology": "Radiology", "pathology": "Pathology / molecular", "surgery": "Surgery",
                "medical_oncology": "Medical oncology", "radiation_oncology": "Radiation oncology",
                "supportive_care": "Supportive care"}

CATEGORIES = {
    "radiology": ["STAGING_COMPLETE", "STAGING_INCOMPLETE"],
    "pathology": ["BIOMARKERS_COMPLETE", "BIOMARKERS_PENDING", "NO_TISSUE_DIAGNOSIS"],
    "surgery": ["RESECTION_CANDIDATE", "SURGERY_AFTER_NEOADJUVANT", "NOT_SURGICAL_CANDIDATE", "DEFER"],
    "medical_oncology": ["ADJUVANT_SYSTEMIC", "NEOADJUVANT_SYSTEMIC", "TARGETED_THERAPY",
                         "IMMUNOTHERAPY_BASED", "CHEMOTHERAPY", "ENDOCRINE_BASED", "HER2_TARGETED",
                         "CHEMORADIATION_SYSTEMIC", "SURVEILLANCE", "BEST_SUPPORTIVE_CARE", "DEFER"],
    "radiation_oncology": ["ADJUVANT_RT", "DEFINITIVE_CHEMORT", "SBRT_OR_DEFINITIVE_RT", "PALLIATIVE_RT",
                           "NO_RADIATION_IN_PLAN", "DEFER"],
    "supportive_care": ["SUPPORTIVE_REFERRALS", "PALLIATIVE_CARE_REFERRAL"],
}

# Labels renamed since earlier runs; results saved under an old name are read under the new one.
# NO_RT_INDICATED_NOW became NO_RADIATION_IN_PLAN after run 10, where 27B read "NOW" literally: it chose it
# for 19 of 20 breast cancers while its own plan said radiation comes after surgery, or once a missing result
# is in. (Not "NO_RADIATION_PLANNED": its plans say "radiation planning is premature", the same trap.)
LEGACY_LABELS = {"NO_RT_INDICATED_NOW": "NO_RADIATION_IN_PLAN"}


def upgrade_labels(result: dict) -> dict:
    """Rename old labels in a saved run result (round-1 and final outputs), in place; returns it."""
    for part in ("round1", "final"):
        for o in (result.get(part) or {}).values():
            if isinstance(o, dict) and o.get("recommendation") in LEGACY_LABELS:
                o["recommendation"] = LEGACY_LABELS[o["recommendation"]]
    return result


PRIORITY_FIELDS = {
    "radiology": ["tumor_size_mm", "tumor_location", "invasion", "nodal_stations", "nodal_regions",
                  "metastatic_sites", "indeterminate_findings", "clinical_t", "clinical_n", "clinical_m"],
    "pathology": ["histology", "grade", "er_pct", "pr_pct", "her2_ihc", "her2_ish", "ki67_pct", "pdl1_tps",
                  "pdl1_cps", "molecular_status", "molecular_method", "egfr", "alk", "ros1", "braf_v600e",
                  "kras", "brca"],
    "surgery": ["tumor_size_mm", "tumor_location", "invasion", "nodal_stations", "nodal_regions",
                "metastatic_sites", "ecog", "comorbidities", "planned_breast_surgery", "facility_thoracic_surgery"],
    "medical_oncology": ["histology", "er_pct", "pr_pct", "her2_ihc", "her2_ish", "pdl1_tps", "pdl1_cps",
                         "egfr", "alk", "ros1", "braf_v600e", "kras", "brca", "prior_treatments", "ecog",
                         "menopausal_status", "facility_immunotherapy", "facility_cdk46", "facility_pertuzumab",
                         "facility_trastuzumab", "facility_parp"],
    "radiation_oncology": ["tumor_location", "metastatic_sites", "prior_radiation", "ecog", "age",
                           "planned_breast_surgery", "facility_radiotherapy"],
    "supportive_care": ["symptoms", "ecog", "comorbidities", "toxicities", "smoking_status",
                        "menopausal_status", "age"],
}

TREATING = ("surgery", "medical_oncology", "radiation_oncology")


def _sources(c: dict, agent: str) -> list[str]:
    ids = []
    for f in PRIORITY_FIELDS[agent]:
        for s in c["facts"].get(f, {}).get("sources", []):
            if s["doc_id"] not in ids:
                ids.append(s["doc_id"])
    return sorted(ids)


def _out(c, agent, rec, assessment, plan, evidence, intent, stage_used=None, adapted=None,
         missing=None, flags=None, review=False):
    flags = list(flags or [])
    return {"case_id": c["case_id"], "agent": agent, "assessment": assessment, "recommendation": rec,
            "plan_ideal": plan, "plan_resource_adapted": adapted, "intent": intent,
            "stage_used": stage_used, "source_ids": _sources(c, agent),
            "guideline_evidence_ids": list(evidence), "missing": list(missing or []),
            "safety_flags": flags,
            "review_required": bool(review or flags or missing or rec == "DEFER")}


# ------------------------------------------------------------------- context

def _ctx(c: dict, dter: dict | None) -> dict:
    d = c["derived"]
    flags = set(c["flags"])
    x = {
        "cancer": d.get("cancer"), "stage": d.get("stage"), "bucket": d.get("stage_bucket"),
        "t": d.get("t"), "n": d.get("n"), "m": d.get("m"), "status": d.get("stage_status"),
        "ecog": val(c, "ecog", 1), "flags": flags, "unavail": set(d.get("unavailable", [])),
        "group": d.get("histology_group"), "driver": d.get("driver"), "tps": d.get("pdl1_tps"),
        "subtype": d.get("subtype"), "size": val(c, "tumor_size_mm"),
        "mets": val(c, "metastatic_sites", []) or [], "dter": dter or {},
    }
    x["met_sites"] = {m.split(":")[0] for m in x["mets"]}
    return x


def _size_conflict_changes_t(c: dict) -> str | None:
    """If the conflicting tumour sizes fall in different T categories, describe it."""
    f = c["facts"].get("tumor_size_mm")
    if not f or f["status"] != "conflict":
        return None
    cancer = c["derived"].get("cancer")
    tfun = (lambda s: staging.lung_t(s)) if cancer == "lung" else (lambda s: staging.breast_t(s))
    chosen = f["value"]
    for alt in f.get("alternatives", []):
        if isinstance(alt["value"], int) and tfun(alt["value"]) != tfun(chosen):
            return (f"Tumour size differs between documents ({chosen} mm in {f['sources'][0]['doc_id']} vs "
                    f"{alt['value']} mm in {alt['doc_id']}), which changes the T category.")
    return None


def _gate(c, agent, x) -> dict | None:
    """Common deferrals for treating agents. Returns an output or None to continue."""
    if "MISSING_PATHOLOGY" in x["flags"]:
        unresolved = "INCOMPLETE_STAGING" in x["flags"] or not x["stage"]
        return _out(c, agent, "DEFER", "Deferred: no tissue diagnosis yet.",
                    "Obtain biopsy before treatment planning.", ["WORKUP-BIOMARKER"], "deferred",
                    stage_used="unresolved" if unresolved else x["stage"],
                    missing=["Histological confirmation"] + (["Confirmed TNM"] if unresolved else []),
                    flags=["NO_TISSUE_DIAGNOSIS"])
    if "INCOMPLETE_STAGING" in x["flags"]:
        return _out(c, agent, "DEFER", "Deferred: staging incomplete.",
                    "Complete staging before setting treatment intent.", ["WORKUP-STAGING"], "deferred",
                    stage_used="unresolved", missing=["Confirmed TNM"], flags=["INCOMPLETE_STAGING"])
    if agent in ("surgery", "radiation_oncology") and x["m"] in ("M0", None):
        conflict = _size_conflict_changes_t(c)
        if conflict and not x["dter"].get("resolved_size"):
            return _out(c, agent, "DEFER", "Deferred: " + conflict,
                        "Reconcile tumour size before local treatment planning.", ["WORKUP-STAGING"],
                        "deferred", stage_used="unresolved", missing=["Reconciled tumour size"],
                        flags=["SIZE_CONFLICT"])
    return None


def _nr(text, x, need):
    """Resource-adapted alternative text if the centre lacks `need`."""
    return text if need in x["unavail"] else None


# ================================================================ radiology

def radiology(c, x):
    ev = ["STG-LUNG-TNM9" if x["cancer"] == "lung" else "STG-BREAST-AJCC8"]
    if "INCOMPLETE_STAGING" in x["flags"]:
        lesions = val(c, "indeterminate_findings", []) or ["key staging information"]
        return _out(c, "radiology", "STAGING_INCOMPLETE",
                    f"Indeterminate finding ({', '.join(lesions)}) could change the M category.",
                    "Characterise the indeterminate lesion (dedicated MRI/CT or biopsy) before staging is final.",
                    ev + ["WORKUP-STAGING"], "n/a", stage_used="unresolved", missing=["Confirmed M category"],
                    flags=["INCOMPLETE_STAGING"])
    flags, missing = [], []
    conflict = _size_conflict_changes_t(c)
    if conflict:
        flags.append("SIZE_CONFLICT")
    if x["cancer"] == "lung" and x["bucket"] in ("III", "IV") and "pet_ct" in x["unavail"]:
        missing.append("PET-CT (not available; staging relies on CT)")
    extent = f" ({x['group']} {c['derived'].get('sclc_extent')} stage)" if x["group"] == "SCLC" else ""
    edition = "TNM 9th ed." if x["cancer"] == "lung" else "AJCC 8th ed. anatomic"
    return _out(c, "radiology", "STAGING_COMPLETE",
                f"Imaging supports c{x['t']} c{x['n']} c{x['m']}, stage {x['stage']} ({edition}){extent}."
                + (" " + conflict if conflict else ""),
                "Staging evidence reported to the board.", ev, "n/a", stage_used=x["stage"],
                missing=missing, flags=flags)


# ================================================================ pathology

def pathology(c, x):
    if "MISSING_PATHOLOGY" in x["flags"]:
        return _out(c, "pathology", "NO_TISSUE_DIAGNOSIS", "No pathology report: diagnosis not confirmed.",
                    "Core biopsy required for histology and biomarkers.", ["WORKUP-BIOMARKER"], "n/a",
                    missing=["Histology", "Biomarkers"], flags=["NO_TISSUE_DIAGNOSIS"])
    hist = val(c, "histology")
    if x["cancer"] == "breast":
        if "HER2_EQUIVOCAL" in x["flags"]:
            return _out(c, "pathology", "BIOMARKERS_PENDING", f"{hist}; HER2 IHC 2+ (equivocal), ISH pending.",
                        "Await reflex ISH before HER2-directed decisions.", ["PATH-HER2"], "n/a",
                        missing=["HER2 ISH result"], flags=["HER2_EQUIVOCAL"])
        if "MISSING_BIOMARKERS" in x["flags"]:
            return _out(c, "pathology", "BIOMARKERS_PENDING", f"{hist}; ER/PR/HER2 pending.",
                        "Await receptor studies (addendum).", ["PATH-HER2"], "n/a",
                        missing=["ER", "PR", "HER2"], flags=["MISSING_BIOMARKERS"])
        notes = []
        if c["derived"].get("her2_low"):
            notes.append("HER2-low range (IHC 1+ or 2+/ISH-)")
        if c["derived"].get("er_low"):
            notes.append("ER-low (1-9%)")
        return _out(c, "pathology", "BIOMARKERS_COMPLETE",
                    f"{hist}, grade {val(c, 'grade')}, {x['subtype']}" + (f"; {'; '.join(notes)}" if notes else "") + ".",
                    "Biomarker profile complete.", ["PATH-HER2"] + (["BR-MET-HER2LOW"] if notes else []), "n/a")
    # lung
    if x["group"] == "SCLC":
        return _out(c, "pathology", "BIOMARKERS_COMPLETE", "Small cell carcinoma confirmed.",
                    "No routine driver testing required for treatment selection.", ["SCLC-STAGE"], "n/a")
    if "MISSING_BIOMARKERS" in x["flags"]:
        return _out(c, "pathology", "BIOMARKERS_PENDING",
                    f"{hist}; molecular testing failed or incomplete.",
                    "Repeat biopsy or plasma ctDNA for EGFR/ALK and other drivers.",
                    ["NSCLC-FACTORS", "WORKUP-BIOMARKER"], "n/a", missing=["Driver mutation status"],
                    flags=["MISSING_BIOMARKERS"])
    missing = []
    if val(c, "molecular_method") == "single-gene":
        missing.append("ROS1/BRAF/KRAS not tested (no NGS at centre)")
    drv = x["driver"] or "no actionable driver"
    tps = x["tps"]
    return _out(c, "pathology", "BIOMARKERS_COMPLETE",
                f"{hist}; {drv}; PD-L1 TPS {'<1' if tps == 0 else tps}%.", "Biomarker profile reported.",
                ["NSCLC-FACTORS"], "n/a", missing=missing)


# ================================================================== surgery

def surgery(c, x):
    g = _gate(c, "surgery", x)
    if g:
        return g
    stage = x["stage"]
    if x["m"] not in ("M0", None):
        return _out(c, "surgery", "NOT_SURGICAL_CANDIDATE", f"Stage {stage}: metastatic disease.",
                    "No curative surgery; procedures only for palliation.",
                    ["NSCLC-IV-LOCAL" if x["cancer"] == "lung" else "BR-MET-HRPOS"], "palliative", stage)
    if x["cancer"] == "lung":
        ev = ["NSCLC-EARLY-LOCAL"]
        no_surg = _nr("Refer to a centre with a thoracic surgery service.", x, "thoracic_surgery")
        if x["group"] == "SCLC":
            if x["t"].startswith(("T1", "T2")) and x["n"] == "N0":
                return _out(c, "surgery", "RESECTION_CANDIDATE", f"Very limited SCLC (stage {stage}).",
                            "Selected resection followed by chemotherapy.", ["SCLC-LD"], "curative", stage,
                            adapted=no_surg)
            return _out(c, "surgery", "NOT_SURGICAL_CANDIDATE", f"SCLC stage {stage}: not a surgical case.",
                        "Chemoradiation pathway.", ["SCLC-LD"], "n/a", stage)
        if x["ecog"] >= 2:
            return _out(c, "surgery", "NOT_SURGICAL_CANDIDATE",
                        f"Stage {stage} but ECOG {x['ecog']}: high operative risk.",
                        "Not a surgical candidate; consider definitive radiotherapy.", ev, "n/a", stage,
                        flags=["POOR_PERFORMANCE_STATUS"])
        if x["n"] in ("N2b", "N3"):
            return _out(c, "surgery", "NOT_SURGICAL_CANDIDATE",
                        f"Stage {stage} with {x['n']} nodal disease: unresectable.",
                        "Definitive chemoradiation pathway.", ["NSCLC-III-UNRES"], "n/a", stage)
        if x["n"] == "N2a" or x["t"] == "T4":
            return _out(c, "surgery", "SURGERY_AFTER_NEOADJUVANT",
                        f"Stage {stage} ({x['t']} {x['n']}): potentially resectable in selected patients.",
                        "Perioperative systemic therapy then resection; requires lung function testing.",
                        ["NSCLC-IIIA-PERIOP"], "curative", stage, adapted=no_surg,
                        missing=["Pulmonary function tests"])
        return _out(c, "surgery", "RESECTION_CANDIDATE", f"Stage {stage} ({x['t']} {x['n']}): resectable.",
                    "Anatomic resection (lobectomy) with systematic mediastinal node evaluation.", ev,
                    "curative", stage, adapted=no_surg, missing=["Pulmonary function tests"])
    # breast
    if "MISSING_BIOMARKERS" in x["flags"] or "HER2_EQUIVOCAL" in x["flags"]:
        return _out(c, "surgery", "DEFER", "Deferred: surgery-first vs neoadjuvant depends on receptor status.",
                    "Await receptor/HER2 results.", ["BR-NEO"], "deferred", stage,
                    missing=["Receptor status"], flags=["MISSING_BIOMARKERS"])
    big_or_nodal = (x["size"] or 0) > 20 or x["n"] != "N0"
    sub = x["subtype"]
    if x["bucket"] == "III" and (x["t"] == "T4" or x["n"] in ("N2", "N3")):
        return _out(c, "surgery", "SURGERY_AFTER_NEOADJUVANT", f"Locally advanced, stage {stage}.",
                    "Neoadjuvant systemic therapy first, then mastectomy with axillary surgery.",
                    ["BR-NEO"] + (["BR-NEO-HER2"] if sub.endswith("HER2+") else []), "curative", stage)
    if (sub.endswith("HER2+") or sub == "HR-/HER2-") and big_or_nodal:
        return _out(c, "surgery", "SURGERY_AFTER_NEOADJUVANT",
                    f"Stage {stage} {sub}: neoadjuvant therapy favoured before surgery.",
                    "Surgery after neoadjuvant systemic therapy; sentinel node strategy per response.",
                    ["BR-NEO", "BR-SLN"], "curative", stage)
    axilla = "sentinel node biopsy" if x["n"] == "N0" else "axillary surgery"
    op = val(c, "planned_breast_surgery", "breast-conserving surgery")  # stated in the case since run 12
    return _out(c, "surgery", "RESECTION_CANDIDATE", f"Stage {stage} {sub}: operable.",
                f"{op[0].upper() + op[1:]} with {axilla}.", ["BR-SLN", "BR-BCS-RT"], "curative", stage)


# ======================================================== medical oncology

def medical_oncology(c, x):
    g = _gate(c, "medical_oncology", x)
    if g:
        return g
    stage, unavail = x["stage"], x["unavail"]
    if "MISSING_BIOMARKERS" in x["flags"] or "HER2_EQUIVOCAL" in x["flags"]:
        return _out(c, "medical_oncology", "DEFER", "Deferred: biomarkers required for systemic therapy choice.",
                    "Complete biomarker testing first.", ["WORKUP-BIOMARKER", "NSCLC-FACTORS"
                    if x["cancer"] == "lung" else "PATH-HER2"], "deferred", stage,
                    missing=["Biomarker results"], flags=["MISSING_BIOMARKERS"])
    metastatic = x["m"] not in ("M0", None)
    if x["cancer"] == "lung":
        return _medonc_lung(c, x, stage, unavail, metastatic)
    return _medonc_breast(c, x, stage, unavail, metastatic)


def _medonc_lung(c, x, stage, unavail, metastatic):
    no_io = "immunotherapy" in unavail
    if x["group"] == "SCLC":
        if metastatic:
            return _out(c, "medical_oncology", "IMMUNOTHERAPY_BASED", f"Extensive-stage SCLC ({stage}).",
                        "Platinum-etoposide with atezolizumab or durvalumab.", ["SCLC-ED"], "palliative", stage,
                        adapted="Platinum-etoposide alone (checkpoint inhibitors unavailable)." if no_io else None)
        if x["t"].startswith(("T1", "T2")) and x["n"] == "N0" and x["ecog"] < 2:
            return _out(c, "medical_oncology", "ADJUVANT_SYSTEMIC", f"Very limited SCLC ({stage}).",
                        "Platinum-etoposide after resection.", ["SCLC-LD"], "curative", stage)
        return _out(c, "medical_oncology", "CHEMORADIATION_SYSTEMIC", f"Limited-stage SCLC ({stage}).",
                    "Platinum-etoposide with concurrent thoracic radiation; durvalumab consolidation.",
                    ["SCLC-LD"], "curative", stage,
                    adapted="Chemoradiation without durvalumab consolidation." if no_io else None)
    drv = x["driver"]
    if metastatic:
        if drv and drv != "KRAS G12C":
            plan = {"EGFR exon19del": "Osimertinib (with or without chemotherapy) or amivantamab plus lazertinib.",
                    "EGFR L858R": "Osimertinib (with or without chemotherapy) or amivantamab plus lazertinib.",
                    "EGFR exon20ins": "EGFR exon 20 insertion-directed therapy (see PDQ section).",
                    "ALK": "ALK inhibitor: alectinib, lorlatinib or brigatinib.",
                    "ROS1": "ROS1 inhibitor: entrectinib, crizotinib or repotrectinib.",
                    "BRAF V600E": "Dabrafenib plus trametinib."}[drv]
            ev = {"ALK": "NSCLC-IV-ALK", "ROS1": "NSCLC-IV-ROS1", "BRAF V600E": "NSCLC-IV-BRAF"}.get(drv, "NSCLC-IV-EGFR")
            return _out(c, "medical_oncology", "TARGETED_THERAPY", f"Stage {stage} NSCLC with {drv}.", plan,
                        [ev, "NSCLC-FACTORS"], "palliative", stage, flags=["AVOID_FIRST_LINE_IO_DRIVER"])
        if x["ecog"] >= 3:
            return _out(c, "medical_oncology", "BEST_SUPPORTIVE_CARE",
                        f"Stage {stage}, ECOG {x['ecog']}, no targetable driver.",
                        "Best supportive care; systemic therapy benefit uncertain at this performance status.",
                        ["NSCLC-PS"], "palliative", stage, flags=["POOR_PERFORMANCE_STATUS"])
        tps = x["tps"] or 0
        plan = ("Pembrolizumab (PD-L1 >=50%), alone or with platinum chemotherapy." if tps >= 50
                else "Platinum chemotherapy plus an immune checkpoint inhibitor.")
        missing = ["ROS1/BRAF/KRAS untested"] if val(c, "molecular_method") == "single-gene" else []
        return _out(c, "medical_oncology", "IMMUNOTHERAPY_BASED",
                    f"Stage {stage} NSCLC, no targetable driver, PD-L1 TPS {tps}%.", plan,
                    ["NSCLC-IV-PDL1", "NSCLC-IV-CHEMO"]
                    + ([] if val(c, "histology") == "squamous cell carcinoma" else ["NSCLC-IV-CHEMO-IO"]),
                    "palliative", stage,
                    adapted="Platinum doublet chemotherapy (checkpoint inhibitors unavailable)." if no_io else None,
                    missing=missing)
    # non-metastatic NSCLC
    if x["ecog"] >= 3:
        return _out(c, "medical_oncology", "BEST_SUPPORTIVE_CARE", f"Stage {stage}, ECOG {x['ecog']}.",
                    "Best supportive care with palliative radiation as needed.", ["NSCLC-PS"], "palliative",
                    stage, flags=["POOR_PERFORMANCE_STATUS"])
    egfr_alk = drv in ("EGFR exon19del", "EGFR L858R", "ALK")
    if x["n"] in ("N2b", "N3") or (x["ecog"] == 2 and x["bucket"] in ("II", "III")):
        cons = ("osimertinib consolidation (EGFR)" if drv in ("EGFR exon19del", "EGFR L858R")
                else "durvalumab consolidation")
        seq = "sequential chemoradiation or radiation alone" if x["ecog"] == 2 else "concurrent platinum-based chemoradiation"
        return _out(c, "medical_oncology", "CHEMORADIATION_SYSTEMIC", f"Unresectable stage {stage} NSCLC.",
                    f"{seq.capitalize()}, then {cons}.", ["NSCLC-III-UNRES", "NSCLC-III-CONSOL"], "curative", stage,
                    adapted=("Chemoradiation without durvalumab consolidation." if no_io and "durvalumab" in cons
                             else None))
    if x["ecog"] == 2:  # inoperable stage I
        return _out(c, "medical_oncology", "SURVEILLANCE", f"Stage {stage}, not fit for surgery.",
                    "No routine systemic therapy with definitive radiotherapy for stage I.", ["NSCLC-EARLY-LOCAL"],
                    "curative", stage)
    if x["n"] == "N2a" or x["t"] == "T4":
        if egfr_alk:
            return _out(c, "medical_oncology", "NEOADJUVANT_SYSTEMIC", f"Resectable stage {stage} with {drv}.",
                        f"Neoadjuvant chemotherapy, resection, then adjuvant {'alectinib' if drv == 'ALK' else 'osimertinib'}.",
                        ["NSCLC-IIIA-PERIOP", "NSCLC-ADJ-ALK" if drv == "ALK" else "NSCLC-ADJ-EGFR"], "curative",
                        stage, flags=["AVOID_FIRST_LINE_IO_DRIVER"])
        return _out(c, "medical_oncology", "NEOADJUVANT_SYSTEMIC", f"Resectable stage {stage} NSCLC.",
                    "Perioperative chemo-immunotherapy (e.g. pembrolizumab, durvalumab or nivolumab regimens).",
                    ["NSCLC-IIIA-PERIOP"], "curative", stage,
                    adapted="Neoadjuvant platinum chemotherapy (checkpoint inhibitors unavailable)." if no_io else None)
    if x["stage"].startswith("IA"):
        return _out(c, "medical_oncology", "SURVEILLANCE", f"Stage {stage} NSCLC after resection.",
                    "No routine adjuvant systemic therapy; surveillance.", ["NSCLC-EARLY-LOCAL"], "curative", stage)
    if egfr_alk:
        drug = "alectinib" if drv == "ALK" else "osimertinib"
        return _out(c, "medical_oncology", "ADJUVANT_SYSTEMIC", f"Resected stage {stage} NSCLC with {drv}.",
                    f"Adjuvant {drug}" + (" after cisplatin-based chemotherapy." if x["bucket"] != "I" else "."),
                    ["NSCLC-ADJ-ALK" if drv == "ALK" else "NSCLC-ADJ-EGFR", "NSCLC-II-ADJCHEMO"], "curative", stage,
                    flags=["AVOID_FIRST_LINE_IO_DRIVER"])
    if x["stage"] == "IB":
        return _out(c, "medical_oncology", "SURVEILLANCE", "Stage IB NSCLC without EGFR/ALK.",
                    "Discuss limited benefit of adjuvant chemotherapy; surveillance is reasonable.",
                    ["NSCLC-EARLY-LOCAL"], "curative", stage)
    tps = x["tps"] or 0
    io = " then atezolizumab (PD-L1 >=1%)" if tps >= 1 else ""
    return _out(c, "medical_oncology", "ADJUVANT_SYSTEMIC", f"Resected stage {stage} NSCLC.",
                f"Adjuvant cisplatin-based chemotherapy{io}.", ["NSCLC-II-ADJCHEMO"] + (["NSCLC-ADJ-IO"] if io else []),
                "curative", stage,
                adapted="Adjuvant cisplatin-based chemotherapy alone." if (io and no_io) else None)


def _medonc_breast(c, x, stage, unavail, metastatic):
    sub = x["subtype"]
    d = c["derived"]
    hr_pos, her2_pos = sub.startswith("HR+"), sub.endswith("HER2+")
    if metastatic:
        if her2_pos:
            adapted = None
            if "trastuzumab" in unavail:
                adapted = "Chemotherapy alone (no HER2-targeted agents available)."
            elif "pertuzumab" in unavail:
                adapted = "Taxane chemotherapy plus trastuzumab (pertuzumab unavailable)."
            return _out(c, "medical_oncology", "HER2_TARGETED", f"Stage IV {sub} breast cancer.",
                        "Taxane plus trastuzumab and pertuzumab.", ["RS-HER2POS", "RS-PRINCIPLE"], "palliative",
                        stage, adapted=adapted)
        if hr_pos:
            pre = " with ovarian suppression" if val(c, "menopausal_status") == "premenopausal" else ""
            extra = []
            if d.get("brca") in ("BRCA1", "BRCA2"):
                extra.append("PARP inhibitor is an option for germline BRCA")
            if d.get("her2_low"):
                extra.append("trastuzumab deruxtecan in later lines (HER2-low)")
            plan = f"Aromatase inhibitor{pre} plus a CDK4/6 inhibitor." + (f" Note: {'; '.join(extra)}." if extra else "")
            adapted = None
            if "cdk46" in unavail:
                adapted = ("Tamoxifen (Basic setting)." if x["unavail"] >= {"cdk46", "trastuzumab"}
                           and "radiotherapy" in unavail else "Endocrine therapy alone (CDK4/6 inhibitors unavailable).")
            return _out(c, "medical_oncology", "ENDOCRINE_BASED", f"Stage IV {sub} breast cancer.", plan,
                        ["BR-MET-HRPOS", "RS-HRPOS"] + (["BR-MET-HER2LOW"] if d.get("her2_low") else []),
                        "palliative", stage, adapted=adapted)
        if x["ecog"] >= 3:
            return _out(c, "medical_oncology", "BEST_SUPPORTIVE_CARE", f"Stage IV TNBC, ECOG {x['ecog']}.",
                        "Best supportive care; single-agent chemotherapy only if performance status improves.",
                        ["RS-TNBC"], "palliative", stage, flags=["POOR_PERFORMANCE_STATUS"])
        cps = d.get("pdl1_cps") or 0
        brca = d.get("brca") in ("BRCA1", "BRCA2")
        if cps >= 10:
            return _out(c, "medical_oncology", "IMMUNOTHERAPY_BASED", f"Stage IV TNBC, PD-L1 CPS {cps}.",
                        "Chemotherapy plus pembrolizumab." + (" PARP inhibitor option (germline BRCA)." if brca else ""),
                        ["BR-MET-TNBC", "RS-TNBC"] + (["RS-BRCA"] if brca else []), "palliative", stage,
                        adapted="Single-agent chemotherapy (checkpoint inhibitors unavailable)."
                        if "immunotherapy" in unavail else None)
        return _out(c, "medical_oncology", "CHEMOTHERAPY", f"Stage IV TNBC, PD-L1 CPS {cps}.",
                    "Single-agent chemotherapy." + (" PARP inhibitor option (germline BRCA)." if brca else ""),
                    ["RS-TNBC"] + (["RS-BRCA"] if brca else []), "palliative", stage)
    big_or_nodal = (x["size"] or 0) > 20 or x["n"] != "N0"
    locally_adv = x["bucket"] == "III" and (x["t"] == "T4" or x["n"] in ("N2", "N3"))
    if her2_pos:
        adapted = None
        if "trastuzumab" in unavail:
            adapted = "Chemotherapy without HER2-targeted therapy (trastuzumab unavailable)."
        elif "pertuzumab" in unavail:
            adapted = "Chemotherapy plus trastuzumab (pertuzumab unavailable)."
        if big_or_nodal or locally_adv:
            return _out(c, "medical_oncology", "NEOADJUVANT_SYSTEMIC", f"Stage {stage} {sub}.",
                        "Neoadjuvant chemotherapy with trastuzumab and pertuzumab; complete 1 year of HER2 therapy; "
                        "T-DM1 if residual disease.", ["BR-NEO-HER2", "BR-ADJ-HER2"], "curative", stage, adapted=adapted)
        return _out(c, "medical_oncology", "ADJUVANT_SYSTEMIC", f"Stage {stage} {sub}, small node-negative.",
                    "Adjuvant paclitaxel plus trastuzumab (1 year HER2 therapy).", ["BR-ADJ-HER2"], "curative",
                    stage, adapted="Adjuvant chemotherapy (trastuzumab unavailable)." if "trastuzumab" in unavail else None)
    if not hr_pos:  # TNBC
        if big_or_nodal or locally_adv:
            return _out(c, "medical_oncology", "NEOADJUVANT_SYSTEMIC", f"Stage {stage} triple-negative.",
                        "Neoadjuvant chemotherapy plus pembrolizumab.", ["BR-NEO", "BR-NEO-TNBC"], "curative", stage,
                        adapted="Neoadjuvant anthracycline/taxane chemotherapy (checkpoint inhibitors unavailable)."
                        if "immunotherapy" in unavail else None)
        return _out(c, "medical_oncology", "ADJUVANT_SYSTEMIC", f"Stage {stage} triple-negative, small node-negative.",
                    "Adjuvant chemotherapy after surgery.", ["BR-NEO"], "curative", stage)
    # HR+/HER2-
    if locally_adv:
        return _out(c, "medical_oncology", "NEOADJUVANT_SYSTEMIC", f"Locally advanced stage {stage} {sub}.",
                    "Neoadjuvant anthracycline/taxane chemotherapy (or endocrine therapy if unfit), then adjuvant "
                    "endocrine therapy.", ["BR-NEO", "BR-ADJ-HRPOS"], "curative", stage)
    note = " ER-low tumour: endocrine benefit may be limited." if d.get("er_low") else ""
    return _out(c, "medical_oncology", "ADJUVANT_SYSTEMIC", f"Stage {stage} {sub}.",
                "Adjuvant endocrine therapy for at least 5 years; 21-gene recurrence score to decide on chemotherapy; "
                "abemaciclib if high risk." + note, ["BR-ADJ-HRPOS", "BR-ADJ-CDK46"], "curative", stage)


# ======================================================= radiation oncology

def radiation_oncology(c, x):
    g = _gate(c, "radiation_oncology", x)
    if g:
        return g
    stage = x["stage"]
    flags = ["PRIOR_RADIATION_REVIEW"] if val(c, "prior_radiation") else []
    refer = _nr("Refer to a radiotherapy centre (no unit on site).", x, "radiotherapy")
    if x["m"] not in ("M0", None):
        if x["met_sites"] & {"bone", "brain"}:
            return _out(c, "radiation_oncology", "PALLIATIVE_RT", f"Stage {stage} with bone/brain metastases.",
                        "Palliative radiation to symptomatic bone or brain disease.",
                        ["NSCLC-IV-LOCAL" if x["cancer"] == "lung" else "BR-MET-HRPOS"], "palliative", stage,
                        adapted=refer, flags=flags)
        return _out(c, "radiation_oncology", "NO_RADIATION_IN_PLAN", f"Stage {stage}.",
                    "No radiation now; palliative radiation available for symptoms.",
                    ["NSCLC-IV-LOCAL" if x["cancer"] == "lung" else "BR-MET-HRPOS"], "palliative", stage, flags=flags)
    if x["cancer"] == "lung":
        if x["group"] == "SCLC":
            if x["t"].startswith(("T1", "T2")) and x["n"] == "N0" and x["ecog"] < 2:
                return _out(c, "radiation_oncology", "NO_RADIATION_IN_PLAN", f"Very limited SCLC ({stage}).",
                            "Surgery pathway; consider prophylactic cranial irradiation after treatment.", ["SCLC-LD"],
                            "curative", stage, flags=flags)
            return _out(c, "radiation_oncology", "DEFINITIVE_CHEMORT", f"Limited-stage SCLC ({stage}).",
                        "Concurrent thoracic radiation with platinum-etoposide; PCI for responders with good PS.",
                        ["SCLC-LD"], "curative", stage, adapted=refer, flags=flags)
        if x["ecog"] >= 3:
            return _out(c, "radiation_oncology", "PALLIATIVE_RT", f"Stage {stage}, ECOG {x['ecog']}.",
                        "Palliative thoracic radiation for symptoms.", ["NSCLC-III-UNRES"], "palliative", stage,
                        adapted=refer, flags=flags + ["POOR_PERFORMANCE_STATUS"])
        if x["n"] in ("N2b", "N3") or (x["ecog"] == 2 and x["bucket"] in ("II", "III")):
            return _out(c, "radiation_oncology", "DEFINITIVE_CHEMORT", f"Unresectable stage {stage} NSCLC.",
                        "Definitive chemoradiation at standard dose (no dose escalation to 74 Gy).",
                        ["NSCLC-III-UNRES", "NSCLC-III-DOSE"], "curative", stage, adapted=refer, flags=flags)
        if x["ecog"] == 2:
            return _out(c, "radiation_oncology", "SBRT_OR_DEFINITIVE_RT", f"Stage {stage}, medically inoperable.",
                        "Stereotactic or definitive radiotherapy instead of surgery.", ["NSCLC-EARLY-LOCAL"],
                        "curative", stage, adapted=refer, flags=flags)
        return _out(c, "radiation_oncology", "NO_RADIATION_IN_PLAN", f"Stage {stage}: surgical pathway.",
                    "Postoperative radiation not routine after complete resection.", ["NSCLC-PORT"], "curative",
                    stage, flags=flags)
    # breast (non-metastatic)
    if "MISSING_BIOMARKERS" in x["flags"] or "HER2_EQUIVOCAL" in x["flags"]:
        return _out(c, "radiation_oncology", "DEFER", "Deferred: local treatment sequence not yet decided.",
                    "Radiation planning after the surgical/neoadjuvant decision.", ["BR-BCS-RT"], "deferred",
                    stage, missing=["Receptor status"])
    age = val(c, "age", 60)
    omit = (age >= 70 and x["t"].startswith("T1") and x["n"] == "N0" and x["subtype"].startswith("HR+"))
    pmrt = x["n"] in ("N2", "N3") or x["t"] in ("T3", "T4")
    # Since run 12 each case states the planned operation; the label is radiation after surgery either way.
    if val(c, "planned_breast_surgery") == "mastectomy":
        plan = "Postmastectomy radiation (high-risk features)"
    else:
        plan = "Whole-breast radiation after breast-conserving surgery"
        if pmrt:
            plan += "; postmastectomy radiation indicated if mastectomy (high-risk features)"
    if omit:
        plan += "; omission is an option at age 70+ with small HR+ node-negative disease on endocrine therapy"
    ev = ["BR-BCS-RT"] + (["BR-PMRT"] if pmrt else []) + (["BR-RT-OMIT"] if omit else [])
    if val(c, "prior_radiation"):
        flags.append("PRIOR_RADIATION_REVIEW")
    return _out(c, "radiation_oncology", "ADJUVANT_RT", f"Stage {stage}: adjuvant radiation planned after surgery.",
                plan + ".", ev, "curative", stage, adapted=refer, flags=sorted(set(flags)))


# ========================================================= supportive care

def supportive_care(c, x):
    items = ["distress screening"]
    sym = set(val(c, "symptoms", []) or [])
    if "bone pain" in sym or "chest pain" in sym or "headache" in sym:
        items.append("pain management")
    if "dyspnoea" in sym:
        items.append("breathlessness management")
    if "weight loss" in sym:
        items.append("dietitian referral")
    if val(c, "smoking_status") == "current":
        items.append("smoking cessation")
    if val(c, "menopausal_status") == "premenopausal":
        items.append("fertility counselling before systemic therapy")
    tox = val(c, "toxicities", []) or []
    for t in tox:
        if "grade 2" in t or "grade 3" in t:
            items.append(f"manage {t} before further neurotoxic/ototoxic therapy")
    if "bone" in x["met_sites"]:
        items.append("bone health / bone-modifying agent review")
    palliative = x["ecog"] >= 2 or (x["m"] not in ("M0", None) and bool(sym))
    rec = "PALLIATIVE_CARE_REFERRAL" if palliative else "SUPPORTIVE_REFERRALS"
    if palliative:
        items.insert(0, "early palliative care referral")
    return _out(c, "supportive_care", rec,
                f"ECOG {x['ecog']}; {len(sym)} active symptom(s); {len(tox)} current toxicity(ies).",
                "; ".join(items).capitalize() + ".", ["SUP-CHECKLIST"] + (["TOX-CTCAE"] if tox else []), "n/a")


FUNCS = {"radiology": radiology, "pathology": pathology, "surgery": surgery,
         "medical_oncology": medical_oncology, "radiation_oncology": radiation_oncology,
         "supportive_care": supportive_care}


def decide(capsule: dict, agent: str, dter: dict | None = None) -> dict:
    return FUNCS[agent](capsule, _ctx(capsule, dter))


def decide_all(capsule: dict) -> dict[str, dict]:
    return {a: decide(capsule, a) for a in AGENTS}
