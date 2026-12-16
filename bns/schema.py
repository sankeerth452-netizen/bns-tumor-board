"""The fact schema: every field the extraction step can produce.

One table drives four things: the synthetic report writer (which fields it plants and
where), the LLM extraction prompts (which fields each document type is asked for, with
allowed values), validation of model output, and scoring against the answer key.

kind:  "int" | "enum" | "text" | "list" | "bool"
docs:  document types where the field may legitimately appear
"""

from __future__ import annotations

DOC_TYPES = {
    "clinical_note": "Clinical note / EHR",
    "radiology": "Radiology report",
    "pathology": "Pathology report",
    "molecular": "Molecular / genetics report",
    "treatment": "Treatment history and resources",
}

DOC_PREFIX = {"clinical_note": "CLIN", "radiology": "RAD", "pathology": "PATH",
              "molecular": "MOL", "treatment": "TRT"}

PENDING = "pending"
NOT_TESTED = "not tested"
NONE = "none"  # explicit negative finding, e.g. "no lymphadenopathy"

FIELDS: dict[str, dict] = {
    # ---------------------------------------------------------- clinical note
    "primary_site": dict(kind="enum", values=["lung", "breast"], docs=["clinical_note"],
                         desc="Organ of the (suspected) primary cancer"),
    "age": dict(kind="int", docs=["clinical_note"], desc="Age in years"),
    "sex": dict(kind="enum", values=["female", "male"], docs=["clinical_note"], desc="Sex"),
    "ecog": dict(kind="int", docs=["clinical_note"], desc="ECOG performance status 0-4"),
    "comorbidities": dict(kind="list", docs=["clinical_note"],
                          desc="Confirmed comorbid conditions (exclude uncertain or denied ones)"),
    "symptoms": dict(kind="list", docs=["clinical_note"],
                     desc="Symptoms the patient HAS (exclude denied symptoms)"),
    "smoking_status": dict(kind="enum", values=["never", "former", "current"], docs=["clinical_note"],
                           desc="Smoking status"),
    "smoking_pack_years": dict(kind="int", docs=["clinical_note"], desc="Pack-years"),
    "menopausal_status": dict(kind="enum", values=["premenopausal", "postmenopausal"],
                              docs=["clinical_note"], desc="Menopausal status"),
    # Added after run 11: no case said which operation was planned, so 27B's radiation oncologists wrote
    # that radiation depends on it and chose no radiation, where the key assumed breast-conserving surgery.
    "planned_breast_surgery": dict(kind="enum", values=["breast-conserving surgery", "mastectomy"],
                                   docs=["clinical_note"],
                                   desc="Breast: the operation the breast surgeon plans if surgery goes ahead"),
    # -------------------------------------------------------------- radiology
    "tumor_size_mm": dict(kind="int", docs=["radiology", "clinical_note"],
                          desc="Largest primary tumour dimension in millimetres (convert cm to mm)"),
    "tumor_location": dict(kind="text", docs=["radiology"],
                           desc="Primary tumour location, e.g. 'right upper lobe' or 'left breast upper outer quadrant'"),
    "invasion": dict(kind="enum_list", docs=["radiology"],
                     values=["chest wall invasion", "mediastinal invasion", "separate nodule same lobe",
                             "separate nodule other ipsilateral lobe", "skin involvement"],
                     desc="Local extension findings"),
    "nodal_stations": dict(kind="list", docs=["radiology"],
                           desc="Lung: involved IASLC nodal stations such as 10R, 4R, 7, or 'none'"),
    "nodal_regions": dict(kind="enum_list", docs=["radiology"],
                          values=["axillary", "axillary fixed", "internal mammary", "infraclavicular",
                                  "supraclavicular", "none"],
                          desc="Breast: involved regional node groups, or 'none'. Use 'axillary fixed' when "
                               "the axillary nodes are described as matted or fixed (this raises the N category)"),
    "metastatic_sites": dict(kind="list", docs=["radiology"],
                             desc="Distant metastases as 'site:single' or 'site:multiple' "
                                  "(site one of liver, bone, brain, adrenal, lung, pleural effusion, "
                                  "contralateral lung), or 'none'"),
    "indeterminate_findings": dict(kind="list", docs=["radiology"],
                                   desc="Lesions that are indeterminate / cannot exclude metastasis"),
    "clinical_t": dict(kind="text", docs=["radiology"], desc="Stated clinical T category, e.g. T2a"),
    "clinical_n": dict(kind="text", docs=["radiology"], desc="Stated clinical N category, e.g. N2a"),
    "clinical_m": dict(kind="text", docs=["radiology"], desc="Stated clinical M category, e.g. M0, M1c2"),
    # -------------------------------------------------------------- pathology
    "histology": dict(kind="enum", docs=["pathology"],
                      values=["adenocarcinoma", "squamous cell carcinoma", "non-small cell carcinoma NOS",
                              "small cell carcinoma", "invasive ductal carcinoma",
                              "invasive lobular carcinoma"],
                      desc="Tumour histology"),
    "grade": dict(kind="int", docs=["pathology"], desc="Breast Nottingham grade 1-3"),
    "er_pct": dict(kind="int_or_pending", docs=["pathology"], desc="ER % of tumour cells, or 'pending'"),
    "pr_pct": dict(kind="int_or_pending", docs=["pathology"], desc="PR % of tumour cells, or 'pending'"),
    "her2_ihc": dict(kind="enum", values=["0", "1+", "2+", "3+", PENDING], docs=["pathology"],
                     desc="HER2 IHC score"),
    "her2_ish": dict(kind="enum", values=["amplified", "not amplified", PENDING, "not performed"],
                     docs=["pathology"], desc="HER2 in situ hybridisation result"),
    "ki67_pct": dict(kind="int", docs=["pathology"], desc="Ki-67 %"),
    "pdl1_tps": dict(kind="int", docs=["pathology"], desc="Lung PD-L1 tumour proportion score %"),
    "pdl1_cps": dict(kind="int", docs=["pathology"], desc="Breast PD-L1 combined positive score"),
    # -------------------------------------------------------------- molecular
    "molecular_status": dict(kind="enum", values=["completed", "insufficient", PENDING],
                             docs=["molecular"], desc="Whether molecular testing produced results"),
    "molecular_method": dict(kind="enum", values=["NGS", "single-gene"], docs=["molecular"],
                             desc="Testing method"),
    "egfr": dict(kind="enum", values=["negative", "exon19del", "L858R", "exon20ins", NOT_TESTED],
                 docs=["molecular"], desc="EGFR result"),
    "alk": dict(kind="enum", values=["positive", "negative", NOT_TESTED], docs=["molecular"], desc="ALK"),
    "ros1": dict(kind="enum", values=["positive", "negative", NOT_TESTED], docs=["molecular"], desc="ROS1"),
    "braf_v600e": dict(kind="enum", values=["positive", "negative", NOT_TESTED], docs=["molecular"],
                       desc="BRAF V600E"),
    "kras": dict(kind="enum", values=["negative", "G12C", "other", NOT_TESTED], docs=["molecular"],
                 desc="KRAS result"),
    "brca": dict(kind="enum", values=["negative", "BRCA1", "BRCA2"], docs=["molecular"],
                 desc="Germline BRCA result"),
    # ------------------------------------------------------ treatment/resources
    "prior_treatments": dict(kind="list", docs=["treatment"],
                             desc="Prior cancer treatments, or 'none'"),
    "prior_radiation": dict(kind="bool", docs=["treatment"], desc="Any prior radiotherapy"),
    "toxicities": dict(kind="list", docs=["treatment"],
                       desc="Current toxicities with CTCAE grade, e.g. 'peripheral neuropathy grade 2'"),
    "resource_tier": dict(kind="enum", values=["basic", "limited", "enhanced", "maximal"],
                          docs=["treatment"], desc="Resource setting of the treating centre"),
}

for _cap in ["pet_ct", "ngs", "radiotherapy", "immunotherapy", "pertuzumab", "trastuzumab",
             "cdk46", "parp", "thoracic_surgery"]:
    FIELDS[f"facility_{_cap}"] = dict(kind="bool", docs=["treatment"],
                                      desc=f"Whether {_cap.replace('_', ' ')} is available at the centre")

LIST_KINDS = {"list", "enum_list"}

# Fields that only make sense for one cancer. Once the clinical note says which cancer
# it is, the other reports are only asked for the relevant fields (smaller schema,
# fewer cross-cancer mix-ups for small models).
LUNG_ONLY = {"smoking_status", "smoking_pack_years", "nodal_stations", "pdl1_tps", "egfr", "alk", "ros1",
             "braf_v600e", "kras", "molecular_method", "facility_thoracic_surgery"}
BREAST_ONLY = {"menopausal_status", "planned_breast_surgery", "nodal_regions", "grade", "er_pct", "pr_pct", "her2_ihc", "her2_ish",
               "ki67_pct", "pdl1_cps", "brca", "facility_pertuzumab", "facility_trastuzumab", "facility_cdk46",
               "facility_parp"}


def fields_for(doc_type: str, cancer: str | None = None) -> list[str]:
    out = [f for f, spec in FIELDS.items() if doc_type in spec["docs"]]
    if cancer == "lung":
        out = [f for f in out if f not in BREAST_ONLY]
    elif cancer == "breast":
        out = [f for f in out if f not in LUNG_ONLY]
    return out
