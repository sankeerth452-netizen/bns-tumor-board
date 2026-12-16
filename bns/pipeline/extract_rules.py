"""Rules baseline extractor (regular expressions, no model).

Honest caveat, shown on the website: these patterns were written by the same people who
wrote the synthetic report templates, so on THIS data the rules baseline is close to an
upper bound. It exists to (a) make the whole pipeline runnable with no GPU or model,
(b) sanity-check the plumbing, and (c) contrast with MedGemma, which has never seen the
templates. On real reports (e.g. TCGA) it would degrade sharply.
"""

from __future__ import annotations

import re

from bns.knowledge.resources import CAPABILITY_LABELS
from bns.pipeline.normalize import normalize
from bns.schema import NONE, NOT_TESTED, PENDING

SYMPTOM_PHRASES = sorted([
    "persistent cough", "dry cough", "cough", "dyspnoea", "shortness of breath", "exertional breathlessness",
    "haemoptysis", "blood-streaked sputum", "pleuritic chest pain", "chest pain",
    "unintentional weight loss of 6 kg", "weight loss", "lower back pain", "bone pain", "morning headaches",
    "headache", "self-detected breast lump", "palpable breast lump", "skin dimpling and redness", "skin changes",
], key=len, reverse=True)


def _fact(out, doc, field, value, m, group=0):
    v = normalize(field, value) if not isinstance(value, bool) else value
    if v is None:
        return
    s, e = m.span(group)
    out.append({"field": field, "value": v, "doc_id": doc["doc_id"], "start": s, "end": e})


def _all(out, doc, pattern, field, value_fn=lambda m: m.group(1), group=1, flags=re.I):
    for m in re.finditer(pattern, doc["text"], flags):
        _fact(out, doc, field, value_fn(m), m, group)


def clinical(doc):
    out, t = [], doc["text"]
    m = re.search(r"\b(\d{2,3})(?:-year-old| y/o| yo)\s+(male|female|man|woman)\b", t)
    if m:
        _fact(out, doc, "age", m.group(1), m, 1)
        _fact(out, doc, "sex", m.group(2), m, 2)
    _all(out, doc, r"\b(lung|breast)\s+(?:malignancy|cancer)", "primary_site")
    # symptoms: skip sentences that start with "Denies"
    for sent in re.finditer(r"[^.\n]+", t):
        if sent.group().strip().lower().startswith("denies"):
            continue
        taken: list[tuple[int, int]] = []
        for ph in SYMPTOM_PHRASES:
            for m in re.finditer(re.escape(ph), sent.group(), re.I):
                s, e = sent.start() + m.start(), sent.start() + m.end()
                if any(not (e <= a or s >= b) for a, b in taken):
                    continue
                taken.append((s, e))
                out.append({"field": "symptoms", "value": normalize("symptoms", ph), "doc_id": doc["doc_id"],
                            "start": s, "end": e})
    pm = re.search(r"PMH: ([^\n]*)", t)
    if pm and "Nil significant" not in pm.group(1):
        line, base = pm.group(1), pm.start(1)
        for item in re.finditer(r"[^;.]+", line):
            txt = item.group().strip()
            if not txt or txt.startswith("?") or "records awaited" in txt:
                continue
            s = base + item.start() + (len(item.group()) - len(item.group().lstrip()))
            out.append({"field": "comorbidities", "value": txt.lower(), "doc_id": doc["doc_id"],
                        "start": s, "end": s + len(txt)})
    _all(out, doc, r"(Never smoker|Lifelong non-smoker|Current smoker|Smokes|Ex-smoker|Former smoker)",
         "smoking_status")
    _all(out, doc, r"(\d+) pack-year", "smoking_pack_years")
    _all(out, doc, r"\b(premenopausal|postmenopausal)\b", "menopausal_status")
    _all(out, doc, r"Breast surgical opinion: (breast-conserving surgery|mastectomy)", "planned_breast_surgery",
         value_fn=lambda m: m.group(1).lower())
    _all(out, doc, r"(?:ECOG(?: performance status)?|PS) (\d)", "ecog")
    _all(out, doc, r"(?:mass of approximately|lesion of) (\d+(?:\.\d+)? ?(?:cm|mm))", "tumor_size_mm")
    return out


INVASION = {"invasion of the adjacent chest wall": "chest wall invasion",
            "separate satellite nodule in the same lobe": "separate nodule same lobe",
            "direct invasion of the mediastinal fat": "mediastinal invasion",
            "skin thickening with ulceration": "skin involvement"}


def radiology(doc):
    out, t = [], doc["text"]
    m = re.search(r"measuring (\d+(?:\.\d+)? ?(?:cm|mm))", t)
    if m:
        _fact(out, doc, "tumor_size_mm", m.group(1), m, 1)
    _all(out, doc, r"mass in the ((?:right|left) (?:upper|middle|lower) lobe)", "tumor_location")
    _all(out, doc, r"In the ((?:left|right) breast [a-z ]+?(?:quadrant|region))", "tumor_location")
    for ph, v in INVASION.items():
        _all(out, doc, f"({re.escape(ph)})", "invasion", lambda m, v=v: v)
    _all(out, doc, r"station (\d{1,2}[RL]?)\b", "nodal_stations")
    _all(out, doc, r"(No (?:hilar or mediastinal|enlarged or FDG-avid thoracic|thoracic) lymph(?:adenopathy| nodes))",
         "nodal_stations", lambda m: NONE)
    _all(out, doc, r"(matted, fixed level I-II axillary lymph nodes)", "nodal_regions", lambda m: "axillary fixed")
    _all(out, doc, r"((?:two abnormal level I axillary lymph nodes|morphologically abnormal level II axillary node)[^.]*)",
         "nodal_regions", lambda m: "axillary")
    _all(out, doc, r"(an enlarged (supraclavicular|infraclavicular|internal mammary) lymph node)", "nodal_regions",
         lambda m: m.group(2))
    _all(out, doc, r"(No suspicious axillary lymphadenopathy|Axillary nodes are morphologically normal)",
         "nodal_regions", lambda m: NONE)
    _all(out, doc, r"(multiple (?:hepatic|osseous|intracranial|adrenal|pulmonary) metastases)", "metastatic_sites")
    _all(out, doc, r"(a solitary \d+ mm (?:liver|bone|brain|adrenal|lung) metastasis)", "metastatic_sites")
    _all(out, doc, r"(moderate (?:left|right) pleural effusion[^.]*malignant effusion)", "metastatic_sites")
    _all(out, doc, r"(a 9 mm nodule in the contralateral lung, suspicious for metastasis)", "metastatic_sites")
    _all(out, doc, r"(No evidence of distant metastatic disease|No distant metastases identified)",
         "metastatic_sites", lambda m: NONE)
    _all(out, doc, r"(\d+ mm (?:hypodense )?(?:left )?(liver|adrenal) (?:lesion|nodule)) is too small",
         "indeterminate_findings", lambda m: f"{m.group(2)} lesion")
    m = re.search(r"Clinical stage: c(T\w+) c(N\w+) c(M\w+)", t)
    if m:
        _fact(out, doc, "clinical_t", m.group(1), m, 1)
        _fact(out, doc, "clinical_n", m.group(2), m, 2)
        _fact(out, doc, "clinical_m", m.group(3), m, 3)
    return out


HISTOLOGY = [("Non-small cell carcinoma, not otherwise specified", "non-small cell carcinoma NOS"),
             ("Invasive adenocarcinoma, acinar predominant", "adenocarcinoma"),
             ("Squamous cell carcinoma, keratinising", "squamous cell carcinoma"),
             ("Small cell carcinoma", "small cell carcinoma"),
             ("Invasive carcinoma of no special type (ductal)", "invasive ductal carcinoma"),
             ("Invasive lobular carcinoma", "invasive lobular carcinoma")]


def pathology(doc):
    out, t = [], doc["text"]
    for ph, v in HISTOLOGY:
        i = t.find(ph)
        if i >= 0 and not (ph == "Small cell carcinoma" and t[max(0, i - 4):i] == "Non-"):
            out.append({"field": "histology", "value": v, "doc_id": doc["doc_id"], "start": i, "end": i + len(ph)})
            break
    _all(out, doc, r"Nottingham grade (\d)", "grade")
    m = re.search(r"(ER, PR and HER2 studies are pending[^.\n]*)", t)
    if m:
        for f in ("er_pct", "pr_pct", "her2_ihc"):
            _fact(out, doc, f, PENDING, m, 1)
    _all(out, doc, r"ER: [A-Za-z ]+\((\d+%)", "er_pct")
    _all(out, doc, r"PR: [A-Za-z ]+\((\d+%)", "pr_pct")
    _all(out, doc, r"HER2 IHC: score (0|1\+|2\+|3\+)", "her2_ihc")
    _all(out, doc, r"HER2 ISH: (reflex ISH sent, result pending|not amplified|amplified)", "her2_ish")
    _all(out, doc, r"Ki-67: (\d+)%", "ki67_pct")
    _all(out, doc, r"tumour proportion score (<1%|\d+%)", "pdl1_tps")
    _all(out, doc, r"CPS: (\d+)", "pdl1_cps")
    return out


def molecular(doc):
    out, t = [], doc["text"]
    _all(out, doc, r"(Next-generation sequencing|Single-gene testing)", "molecular_method",
         lambda m: "NGS" if m.group(1).startswith("Next") else "single-gene")
    _all(out, doc, r"(failed - insufficient tumour content[^.\n]*)", "molecular_status", lambda m: "insufficient")
    _all(out, doc, r"(?:Status|RESULT): (completed)", "molecular_status")
    _all(out, doc, r"EGFR: ([^\n]+)", "egfr")
    _all(out, doc, r"ALK: (rearrangement detected|negative)", "alk")
    _all(out, doc, r"ROS1: (fusion detected|not detected)", "ros1")
    _all(out, doc, r"BRAF V600E: (detected|not detected)", "braf_v600e")
    _all(out, doc, r"KRAS: (p\.G12C detected|p\.G12D detected|not detected)", "kras",
         lambda m: {"p.G12C detected": "G12C", "p.G12D detected": "other", "not detected": "negative"}[m.group(1)])
    m = re.search(r"ROS1, BRAF and KRAS: (not tested)", t)
    if m:
        for f in ("ros1", "braf_v600e", "kras"):
            _fact(out, doc, f, NOT_TESTED, m, 1)
    _all(out, doc, r"(no pathogenic variant detected in BRCA1 or BRCA2)", "brca", lambda m: "negative")
    _all(out, doc, r"((?<!no )pathogenic variant detected in (BRCA1|BRCA2))\b(?! or)", "brca",
         lambda m: m.group(2))
    return out


def treatment(doc):
    out, t = [], doc["text"]
    m = re.search(r"Prior cancer-directed therapy: ([^\n]*)", t)
    if m:
        line, base = m.group(1).rstrip("."), m.start(1)
        if line.strip() == "none":
            out.append({"field": "prior_treatments", "value": NONE, "doc_id": doc["doc_id"],
                        "start": base, "end": base + 4})
        else:
            pos = 0
            for item in line.split("; "):
                s = base + line.index(item, pos)
                pos = s - base + len(item)
                out.append({"field": "prior_treatments", "value": item, "doc_id": doc["doc_id"],
                            "start": s, "end": s + len(item)})
    _all(out, doc, r"Prior radiotherapy: (yes|no)", "prior_radiation", lambda m: m.group(1) == "yes")
    m = re.search(r"Ongoing toxicity \(CTCAE v6\.0\): ([^\n]*)\.", t)
    if m:
        line, base, pos = m.group(1), m.start(1), 0
        for item in line.split("; "):
            s = base + line.index(item, pos)
            pos = s - base + len(item)
            out.append({"field": "toxicities", "value": item, "doc_id": doc["doc_id"], "start": s, "end": s + len(item)})
    _all(out, doc, r"ASCO resource setting: (\w+)", "resource_tier", lambda m: m.group(1).lower())
    for cap, label in CAPABILITY_LABELS.items():
        _all(out, doc, rf"- {re.escape(label)}: (available|not available)", f"facility_{cap}",
             lambda m: m.group(1) == "available")
    return out


EXTRACTORS = {"clinical_note": clinical, "radiology": radiology, "pathology": pathology,
              "molecular": molecular, "treatment": treatment}


def extract(doc: dict) -> list[dict]:
    return EXTRACTORS[doc["type"]](doc)
