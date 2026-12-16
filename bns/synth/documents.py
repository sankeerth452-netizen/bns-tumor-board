"""Step 2: render the true patient into messy clinical documents, recording an answer key.

Every planted fact is written through `DocBuilder.fact`, which stores the exact
character span, so the gold extraction labels exist by construction (no annotation).

Realism devices, each tied to a test the pipeline must pass:
  * varied phrasing, abbreviations, cm vs mm             -> normalisation
  * negation ("denies haemoptysis", "no adenopathy")     -> negation handling
  * uncertainty ("?history of TIA", "cannot exclude")    -> uncertainty handling
  * scenarios: indeterminate lesion, size conflict, insufficient molecular sample,
    receptors pending, HER2 equivocal, no tissue yet     -> missing/conflict flags
"""

from __future__ import annotations

import datetime as dt
import random

from bns.knowledge.resources import CAPABILITY_LABELS
from bns.schema import DOC_PREFIX, NONE, NOT_TESTED, PENDING


class DocBuilder:
    def __init__(self, doc_type: str, title: str, date: dt.date, rng: random.Random):
        self.doc_type, self.title, self.date, self.rng = doc_type, title, date, rng
        self.doc_id = f"{DOC_PREFIX[doc_type]}_01"
        self.buf: list[str] = []
        self.length = 0
        self.facts: list[dict] = []

    def text(self, s: str) -> "DocBuilder":
        self.buf.append(s)
        self.length += len(s)
        return self

    def fact(self, s: str, field: str, value) -> "DocBuilder":
        self.facts.append({"field": field, "value": value, "doc_id": self.doc_id,
                           "start": self.length, "end": self.length + len(s), "text": s})
        return self.text(s)

    def pick(self, *options):
        return self.rng.choice(options)

    def build(self) -> dict:
        body = "".join(self.buf)
        for f in self.facts:  # self-check: spans must point at the planted text
            assert body[f["start"]:f["end"]] == f["text"], f
        return {"doc_id": self.doc_id, "type": self.doc_type, "title": self.title,
                "date": self.date.isoformat(), "text": body, "facts": self.facts}


def _size_phrase(rng, mm: int) -> str:
    if rng.random() < 0.45:
        return f"{mm / 10:.1f} cm"
    return f"{mm} mm"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


SYMPTOM_TEXT = {
    "cough": ["cough", "persistent cough", "dry cough"],
    "dyspnoea": ["dyspnoea", "shortness of breath", "exertional breathlessness"],
    "haemoptysis": ["haemoptysis", "blood-streaked sputum"],
    "chest pain": ["chest pain", "pleuritic chest pain"],
    "weight loss": ["weight loss", "unintentional weight loss of 6 kg"],
    "bone pain": ["bone pain", "lower back pain"],
    "headache": ["headache", "morning headaches"],
    "palpable breast lump": ["palpable breast lump", "self-detected breast lump"],
    "skin changes": ["skin changes", "skin dimpling and redness"],
}
DENIABLE = ["haemoptysis", "fevers", "night sweats", "headache", "bone pain", "nipple discharge"]

MET_TEXT = {
    "liver": ("hepatic", "liver"), "bone": ("osseous", "bone"), "brain": ("intracranial", "brain"),
    "adrenal": ("adrenal", "adrenal"), "lung": ("pulmonary", "lung"),
}


# ------------------------------------------------------------- clinical note

def clinical_note(p: dict, scen: set, rng, date) -> dict:
    d = DocBuilder("clinical_note", "Oncology new patient consultation", date, rng)
    site = p["cancer"]
    d.text("ONCOLOGY NEW PATIENT CONSULTATION\n")
    d.text(f"Date: {date.isoformat()}    Patient: [SYNTHETIC] {p['case_id']}\n\n")
    d.text("HPI: ").fact(f"{p['age']}", "age", p["age"]).text(d.pick("-year-old ", " y/o ", " yo "))
    d.fact(p["sex"] if rng.random() < 0.5 else ("woman" if p["sex"] == "female" else "man"),
           "sex", p["sex"])
    reason = {"lung": d.pick("referred with a suspected ", "referred for a newly found "),
              "breast": d.pick("referred with a suspected ", "seen for a newly diagnosed ")}[site]
    d.text(f" {reason}")
    d.fact(site, "primary_site", site)
    d.text(" malignancy" if site == "lung" else " cancer")
    if p.get("recurrent"):
        d.text(" (presumed recurrence of previously treated disease)")
    d.text(". ")

    if p["symptoms"]:
        d.text(d.pick("Presents with ", "Reports ", "c/o "))
        for i, s in enumerate(p["symptoms"]):
            if i:
                d.text(" and " if i == len(p["symptoms"]) - 1 else ", ")
            d.fact(rng.choice(SYMPTOM_TEXT[s]), "symptoms", s)
        d.text(". ")
    else:
        d.text("Asymptomatic; detected on " +
               ("screening mammography" if site == "breast" else "incidental imaging") + ". ")
    denied = [x for x in DENIABLE if x not in p["symptoms"]]
    if denied and rng.random() < 0.7:
        d.text(f"Denies {_join(rng.sample(denied, min(2, len(denied))))}. ")

    if "size_conflict" in scen:
        d.text(d.pick("On examination a mass of approximately ", "Outside report describes a lesion of "))
        d.fact(_size_phrase(rng, p["conflict_size_mm"]), "tumor_size_mm", p["conflict_size_mm"])
        d.text(" was noted. ")
    d.text("\n\nPMH: ")
    if p["comorbidities"]:
        for i, c in enumerate(p["comorbidities"]):
            if i:
                d.text("; ")
            d.fact(c, "comorbidities", c)
        d.text(". ")
    else:
        d.text("Nil significant. ")
    if rng.random() < 0.2:
        d.text("?history of TIA - records awaited. ")

    if site == "lung":
        d.text("\nSocial: ")
        if p["smoking_status"] == "never":
            d.fact(d.pick("Never smoker", "Lifelong non-smoker"), "smoking_status", "never").text(".")
        else:
            d.fact(d.pick("Current smoker", "Smokes") if p["smoking_status"] == "current"
                   else d.pick("Ex-smoker", "Former smoker"), "smoking_status", p["smoking_status"])
            d.text(", ").fact(f"{p['smoking_pack_years']}", "smoking_pack_years", p["smoking_pack_years"])
            d.text(d.pick(" pack-years.", " pack-year history."))
    else:
        d.text("\nGynae: ").fact(p["menopausal_status"], "menopausal_status", p["menopausal_status"])
        d.text(".")

    d.text("\n\nExamination: ")
    d.fact(rng.choice([f"ECOG {p['ecog']}", f"ECOG performance status {p['ecog']}",
                       f"PS {p['ecog']} (ECOG)"]), "ecog", p["ecog"])
    d.text(". ")
    d.text({0: "Fully active.", 1: "Restricted in strenuous activity only.",
            2: "Ambulatory, up more than half the day.", 3: "Limited self-care, in bed/chair >50% of day."}
           [p["ecog"]])
    if site == "breast" and p.get("planned_breast_surgery"):
        # Fixed wording (no random choice), so adding this line left the rest of each case unchanged.
        # Run 12 said "<operation> planned if surgery is recommended."; in run 13 the surgeons read that as
        # surgery first ("is planned for breast-conserving surgery. She appears to be a candidate for upfront
        # curative surgery", P152), so the line now says which operation and leaves the timing to the board.
        op = p["planned_breast_surgery"]
        d.text("\n\nBreast surgical opinion: ").fact(op, "planned_breast_surgery", op)
        d.text(" if an operation goes ahead; whether systemic therapy comes first is for the tumour board.")
    d.text("\n\nPlan: complete staging and tissue work-up; discuss at multidisciplinary tumour board.\n")
    return d.build()


# ---------------------------------------------------------------- radiology

def _lung_radiology(d: DocBuilder, p: dict, scen: set):
    rng = d.rng
    pet = p["facility"]["pet_ct"]
    d.text("PET-CT SKULL BASE TO MID-THIGH\n" if pet else "CT CHEST, ABDOMEN AND PELVIS WITH CONTRAST\n")
    d.text(f"Date: {d.date.isoformat()}\n\nFINDINGS:\nThere is a ")
    d.text(d.pick("spiculated ", "lobulated ", "irregular "))
    d.text("mass in the ").fact(p["tumor_location"], "tumor_location", p["tumor_location"])
    d.text(" measuring ").fact(_size_phrase(rng, p["tumor_size_mm"]), "tumor_size_mm", p["tumor_size_mm"])
    d.text(" in maximal dimension" + (", intensely FDG-avid" if pet else "") + ". ")
    desc_text = {
        "chest_wall_invasion": ("with invasion of the adjacent chest wall and rib erosion", "chest wall invasion"),
        "separate_nodule_same_lobe": ("with a separate satellite nodule in the same lobe", "separate nodule same lobe"),
        "mediastinal_invasion": ("with direct invasion of the mediastinal fat", "mediastinal invasion"),
    }
    for de in p["descriptors"]:
        phrase, value = desc_text[de]
        d.text("The mass is seen ").fact(phrase, "invasion", value).text(". ")

    d.text("\n")
    if p["nodal_stations"]:
        for st in p["nodal_stations"]:
            d.text("Enlarged node at station ").fact(st, "nodal_stations", st)
            d.text(f", {rng.randint(11, 24)} mm short axis" + (", FDG-avid" if pet else "") + ". ")
    else:
        d.fact(d.pick("No hilar or mediastinal lymphadenopathy",
                      "No enlarged or FDG-avid thoracic lymph nodes" if pet else "No thoracic lymphadenopathy"),
               "nodal_stations", NONE).text(". ")
    _mets_section(d, p, scen)


def _mets_section(d: DocBuilder, p: dict, scen: set):
    rng = d.rng
    d.text("\n")
    if p["metastases"]:
        for met in p["metastases"]:
            site, count = met["site"], met["count"]
            value = f"{site}:{'multiple' if count > 1 else 'single'}"
            if site == "pleural effusion":
                d.fact("moderate left pleural effusion with nodular pleural thickening, consistent with "
                       "malignant effusion" if p["side"] == "L" else
                       "moderate right pleural effusion with nodular pleural thickening, consistent with "
                       "malignant effusion", "metastatic_sites", value)
            elif site == "contralateral lung":
                d.fact("a 9 mm nodule in the contralateral lung, suspicious for metastasis",
                       "metastatic_sites", value)
            else:
                adj, noun = MET_TEXT[site]
                phrase = (f"multiple {adj} metastases" if count > 1
                          else f"a solitary {rng.randint(8, 30)} mm {noun} metastasis")
                d.text("There are " if count > 1 else "There is ").fact(phrase, "metastatic_sites", value)
            d.text(". ")
    else:
        d.fact(d.pick("No evidence of distant metastatic disease", "No distant metastases identified"),
               "metastatic_sites", NONE).text(". ")
    if "indeterminate_lesion" in scen:
        organ = rng.choice(["liver", "adrenal"])
        lesion = "7 mm hypodense liver lesion" if organ == "liver" else "12 mm left adrenal nodule"
        d.text("However, a ").fact(lesion, "indeterminate_findings", f"{organ} lesion")
        d.text(" is too small to characterise; metastasis cannot be excluded. "
               f"{'MRI liver' if organ == 'liver' else 'Adrenal protocol CT'} recommended. ")


def _breast_radiology(d: DocBuilder, p: dict, scen: set):
    rng = d.rng
    staging_ct = p["stage"].startswith(("III", "IV")) or p["metastases"]
    d.text("BILATERAL DIAGNOSTIC MAMMOGRAM AND TARGETED ULTRASOUND" +
           (" WITH STAGING CT AND BONE SCAN\n" if staging_ct else "\n"))
    d.text(f"Date: {d.date.isoformat()}\n\nFINDINGS:\nIn the ")
    d.fact(p["tumor_location"], "tumor_location", p["tumor_location"])
    d.text(" there is an irregular spiculated hypoechoic mass measuring ")
    d.fact(_size_phrase(rng, p["tumor_size_mm"]), "tumor_size_mm", p["tumor_size_mm"])
    d.text(". BI-RADS 5. ")
    if p["skin_involvement"]:
        d.text("There is ").fact("skin thickening with ulceration of the overlying skin", "invasion",
                                  "skin involvement").text(". ")
    d.text("\n")
    if p["nodes"]:
        for node in p["nodes"]:
            if node["region"] == "axillary":
                if node.get("fixed"):
                    d.fact("matted, fixed level I-II axillary lymph nodes", "nodal_regions", "axillary fixed")
                else:
                    d.fact(d.pick("two abnormal level I axillary lymph nodes with cortical thickening",
                                  "a morphologically abnormal level II axillary node"),
                           "nodal_regions", "axillary")
            else:
                d.fact(f"an enlarged {node['region']} lymph node", "nodal_regions", node["region"])
            d.text(". ")
    else:
        d.fact(d.pick("No suspicious axillary lymphadenopathy", "Axillary nodes are morphologically normal"),
               "nodal_regions", NONE).text(". ")
    if staging_ct or "indeterminate_lesion" in scen:
        _mets_section(d, p, scen)


def radiology(p: dict, scen: set, rng, date) -> dict:
    d = DocBuilder("radiology", "Radiology report", date, rng)
    (_lung_radiology if p["cancer"] == "lung" else _breast_radiology)(d, p, scen)
    d.text("\n\nIMPRESSION:\n")
    d.text(f"Primary {p['cancer']} malignancy as described. ")
    if "indeterminate_lesion" in scen:
        d.text("Staging incomplete pending characterisation of the indeterminate lesion.")
    elif rng.random() < 0.6:
        d.text("Clinical stage: c").fact(p["t"], "clinical_t", p["t"]).text(" c")
        d.fact(p["n"], "clinical_n", p["n"]).text(" c").fact(p["m"], "clinical_m", p["m"]).text(".")
    d.text("\n")
    return d.build()


# ---------------------------------------------------------------- pathology

def pathology(p: dict, scen: set, rng, date) -> dict:
    d = DocBuilder("pathology", "Surgical pathology report", date, rng)
    d.text("SURGICAL PATHOLOGY REPORT\n")
    d.text(f"Date: {date.isoformat()}\nSpecimen: ")
    if p["cancer"] == "lung":
        d.text(f"CT-guided core biopsy, {p['tumor_location']} mass\n\nDIAGNOSIS:\n")
        hist_txt = {"adenocarcinoma": "Invasive adenocarcinoma, acinar predominant",
                    "squamous cell carcinoma": "Squamous cell carcinoma, keratinising",
                    "non-small cell carcinoma NOS": "Non-small cell carcinoma, not otherwise specified",
                    "small cell carcinoma": "Small cell carcinoma"}[p["histology"]]
        d.fact(hist_txt, "histology", p["histology"]).text(".\n\n")
        d.text("IMMUNOHISTOCHEMISTRY: ")
        if p["histology"] == "small cell carcinoma":
            d.text("Synaptophysin and INSM1 positive; Ki-67 approximately 90%.\n")
        else:
            d.text({"adenocarcinoma": "TTF-1 positive, p40 negative.",
                    "squamous cell carcinoma": "p40 positive, TTF-1 negative.",
                    "non-small cell carcinoma NOS": "TTF-1 and p40 equivocal; limited material."}
                   [p["histology"]])
            d.text("\nPD-L1 (22C3): tumour proportion score ")
            d.fact(f"{p['pdl1_tps']}%" if p["pdl1_tps"] else "<1%", "pdl1_tps", p["pdl1_tps"])
            d.text(".\n")
    else:
        d.text(f"Ultrasound-guided core biopsy, {p['tumor_location']}\n\nDIAGNOSIS:\n")
        d.fact("Invasive carcinoma of no special type (ductal)" if p["histology"] == "invasive ductal carcinoma"
               else "Invasive lobular carcinoma", "histology", p["histology"])
        d.text(", Nottingham grade ").fact(str(p["grade"]), "grade", p["grade"]).text(".\n\n")
        d.text("BIOMARKERS (per ASCO/CAP):\n")
        if p["receptors_unknown"]:
            d.fact("ER, PR and HER2 studies are pending and will be reported in an addendum",
                   "er_pct", PENDING)
            d.facts.append({**d.facts[-1], "field": "pr_pct"})
            d.facts.append({**d.facts[-1], "field": "her2_ihc"})
            d.text(".\n")
        else:
            er = p["er_pct"]
            d.text("ER: ")
            if er == 0:
                d.text("Negative (").fact("0%", "er_pct", 0).text(")\n")
            elif er < 10:
                d.text("Low positive (").fact(f"{er}%", "er_pct", er).text(" of tumour cells)\n")
            else:
                d.text("Positive (").fact(f"{er}%", "er_pct", er).text(", strong)\n")
            d.text("PR: ").text("Negative (" if p["pr_pct"] == 0 else "Positive (")
            d.fact(f"{p['pr_pct']}%", "pr_pct", p["pr_pct"]).text(")\n")
            d.text("HER2 IHC: score ").fact(p["her2_ihc"], "her2_ihc", p["her2_ihc"])
            d.text({"0": " (negative)", "1+": " (negative)", "2+": " (equivocal)", "3+": " (positive)"}
                   [p["her2_ihc"]])
            d.text("\n")
            if p["her2_ihc"] == "2+":
                if "her2_equivocal" in scen:
                    d.text("HER2 ISH: ").fact("reflex ISH sent, result pending", "her2_ish", PENDING).text("\n")
                else:
                    d.text("HER2 ISH: ").fact(p["her2_ish"], "her2_ish", p["her2_ish"]).text("\n")
            d.text("Ki-67: ").fact(f"{p['ki67_pct']}%", "ki67_pct", p["ki67_pct"]).text("\n")
            if p.get("pdl1_cps") is not None:
                d.text("PD-L1 (22C3) CPS: ").fact(str(p["pdl1_cps"]), "pdl1_cps", p["pdl1_cps"]).text("\n")
    d.text("\nComment: findings reviewed at departmental consensus.\n")
    return d.build()


# ---------------------------------------------------------------- molecular

def molecular(p: dict, scen: set, rng, date) -> dict | None:
    if p["cancer"] == "breast":
        if p.get("brca") is None:
            return None
        d = DocBuilder("molecular", "Germline genetics report", date, rng)
        d.text("GERMLINE GENETIC TESTING REPORT (BRCA1/BRCA2)\n")
        d.text(f"Date: {date.isoformat()}\n\nRESULT: ")
        d.fact("completed", "molecular_status", "completed").text(" - ")
        if p["brca"] == "negative":
            d.fact("no pathogenic variant detected in BRCA1 or BRCA2", "brca", "negative")
        else:
            d.fact(f"pathogenic variant detected in {p['brca']}", "brca", p["brca"])
        d.text(".\n")
        return d.build()

    if p["histology_group"] != "NSCLC":
        return None
    d = DocBuilder("molecular", "Molecular pathology report", date, rng)
    ngs = p["facility"]["ngs"]
    d.text("MOLECULAR PATHOLOGY REPORT\n")
    d.text(f"Date: {date.isoformat()}\nMethod: ")
    d.fact("Next-generation sequencing panel (DNA and RNA)" if ngs else "Single-gene testing",
           "molecular_method", "NGS" if ngs else "single-gene")
    d.text("\n\n")
    if "missing_molecular" in scen:
        d.text("RESULT: Test ").fact("failed - insufficient tumour content (<10%)", "molecular_status",
                                     "insufficient")
        d.text(". Repeat biopsy or plasma ctDNA testing recommended.\n")
        return d.build()
    d.text("Status: ").fact("completed", "molecular_status", "completed").text("\n")
    dr = p["drivers"]
    egfr_txt = {"negative": "no mutation detected", "exon19del": "exon 19 deletion DETECTED",
                "L858R": "exon 21 L858R mutation DETECTED", "exon20ins": "exon 20 insertion DETECTED"}
    d.text("EGFR: ").fact(egfr_txt[dr["egfr"]], "egfr", dr["egfr"]).text("\n")
    d.text("ALK: ").fact("rearrangement detected" if dr["alk"] == "positive" else "negative", "alk", dr["alk"])
    d.text("\n")
    if ngs:
        d.text("ROS1: ").fact("fusion detected" if dr["ros1"] == "positive" else "not detected",
                              "ros1", dr["ros1"]).text("\n")
        d.text("BRAF V600E: ").fact("detected" if dr["braf_v600e"] == "positive" else "not detected",
                                    "braf_v600e", dr["braf_v600e"]).text("\n")
        kras_txt = {"negative": "not detected", "G12C": "p.G12C detected", "other": "p.G12D detected"}
        d.text("KRAS: ").fact(kras_txt[dr["kras"]], "kras", dr["kras"]).text("\n")
    else:
        d.text("ROS1, BRAF and KRAS: ").fact("not tested", "ros1", NOT_TESTED)
        last = d.facts[-1]
        d.facts.append({**last, "field": "braf_v600e"})
        d.facts.append({**last, "field": "kras"})
        d.text(" (panel not available at this centre).\n")
    return d.build()


# ---------------------------------------------------------------- treatment

def treatment(p: dict, scen: set, rng, date) -> dict:
    d = DocBuilder("treatment", "Treatment history and resources", date, rng)
    d.text("TREATMENT HISTORY AND SERVICE AVAILABILITY\n")
    d.text(f"Date: {date.isoformat()}\n\nPrior cancer-directed therapy: ")
    if p["prior_treatments"]:
        for i, t in enumerate(p["prior_treatments"]):
            if i:
                d.text("; ")
            d.fact(t, "prior_treatments", t)
        d.text(".\nPrior radiotherapy: ").fact("yes" if p["prior_radiation"] else "no",
                                               "prior_radiation", p["prior_radiation"])
        d.text(".\n")
    else:
        d.fact("none", "prior_treatments", NONE).text(".\n")
        d.text("Prior radiotherapy: ").fact("no", "prior_radiation", False).text(".\n")
    if p["toxicities"]:
        d.text("Ongoing toxicity (CTCAE v6.0): ")
        for i, t in enumerate(p["toxicities"]):
            if i:
                d.text("; ")
            d.fact(t, "toxicities", t)
        d.text(".\n")
    f = p["facility"]
    d.text("\nTreating centre resources (ASCO resource setting: ")
    d.fact(f["tier"].capitalize(), "resource_tier", f["tier"]).text(")\n")
    caps = ["pet_ct", "ngs", "radiotherapy", "immunotherapy"]
    caps += ["thoracic_surgery"] if p["cancer"] == "lung" else ["pertuzumab", "trastuzumab", "cdk46", "parp"]
    for cap in caps:
        d.text(f"- {CAPABILITY_LABELS[cap]}: ")
        d.fact("available" if f[cap] else "not available", f"facility_{cap}", f[cap]).text("\n")
    return d.build()


# -------------------------------------------------------------------- driver

def render_case(p: dict, scen: set, rng: random.Random) -> list[dict]:
    base = dt.date(2026, 1, 5) + dt.timedelta(days=rng.randint(0, 300))
    docs = [clinical_note(p, scen, rng, base),
            radiology(p, scen, rng, base + dt.timedelta(days=rng.randint(2, 7)))]
    if "missing_pathology" not in scen:
        docs.append(pathology(p, scen, rng, base + dt.timedelta(days=rng.randint(8, 14))))
        mol = molecular(p, scen, rng, base + dt.timedelta(days=rng.randint(15, 24)))
        if mol:
            docs.append(mol)
    docs.append(treatment(p, scen, rng, base + dt.timedelta(days=1)))
    return docs
