"""Registry of every external source this project relies on.

Each distribution, staging rule and guideline snippet in the code points at one of
these ids, so a reviewer can trace any number back to where it came from.

`ai_use` records what we found about using the source in an AI system
(checked 2026-12-04). Only sources marked "allowed" feed the guideline library that
the agents read; the others are cited for humans only.
"""

SOURCES = {
    # ---- guideline text the agents may read -------------------------------------
    "NCI_PDQ_NSCLC": {
        "title": "Non-Small Cell Lung Cancer Treatment (PDQ) - Health Professional Version",
        "publisher": "US National Cancer Institute",
        "url": "https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq",
        "ai_use": "allowed",
        "licence_note": "NCI text is free of copyright and may be reused with credit to NCI "
                        "(cancer.gov/policies/copyright-reuse). The PDQ trademark may only be used "
                        "on unchanged copies, so our snippets are paraphrases credited to NCI.",
        "used_for": "Stage-by-stage NSCLC treatment snippets for the agents and reference answers.",
    },
    "NCI_PDQ_SCLC": {
        "title": "Small Cell Lung Cancer Treatment (PDQ) - Health Professional Version",
        "publisher": "US National Cancer Institute",
        "url": "https://www.cancer.gov/types/lung/hp/small-cell-lung-treatment-pdq",
        "ai_use": "allowed",
        "licence_note": "As above (NCI copyright-free text, credited).",
        "used_for": "Limited vs extensive stage definitions and standard options.",
    },
    "NCI_PDQ_BREAST": {
        "title": "Breast Cancer Treatment (PDQ) - Health Professional Version",
        "publisher": "US National Cancer Institute",
        "url": "https://www.cancer.gov/types/breast/hp/breast-treatment-pdq",
        "ai_use": "allowed",
        "licence_note": "As above (NCI copyright-free text, credited).",
        "used_for": "Early, locally advanced and metastatic breast cancer snippets.",
    },
    "ASCO_RS_MBC_2024": {
        "title": "Systemic Treatment of Patients With Metastatic Breast Cancer: ASCO Resource-Stratified Guideline",
        "publisher": "ASCO, JCO Global Oncology 2024;10:e2300285",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10793992",
        "ai_use": "check",
        "licence_note": "Open access on PMC; reuse licence for AI not yet confirmed. Used as short "
                        "paraphrased rules with citation. Confirm before any publication.",
        "used_for": "Resource-adapted (Basic/Limited/Enhanced) metastatic breast options.",
    },
    "TNM9_LUNG": {
        "title": "From TNM 8 to TNM 9: Stage Migration and Histology-Specific Patterns in Lung Cancer",
        "publisher": "Cancers 2025;17:3290 (open access)",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12564687/",
        "ai_use": "allowed",
        "licence_note": "Open-access article; we use only the staging facts (N2a/N2b, M1c1/M1c2 and "
                        "the four stage reorderings), not its text.",
        "used_for": "Lung TNM 9th edition (effective Jan 2025) changes applied to the 8th-edition grid.",
    },
    "AJCC8_BREAST": {
        "title": "AJCC Cancer Staging Manual, 8th edition - breast anatomic stage groups",
        "publisher": "American College of Surgeons / AJCC",
        "url": "https://www.facs.org/quality-programs/cancer-programs/american-joint-committee-on-cancer/",
        "ai_use": "cite-only",
        "licence_note": "Copyrighted manual. We encode the widely published anatomic stage groups as "
                        "rules; we do not copy its text. Prognostic stage (grade/ER/PR/HER2) not modelled.",
        "used_for": "Breast anatomic stage calculation.",
    },
    "ASCO_CAP_HER2_2023": {
        "title": "ASCO/CAP HER2 testing in breast cancer - 2023 guideline update (FAQ)",
        "publisher": "College of American Pathologists",
        "url": "https://documents.cap.org/documents/her2_breast_update_faqs_2023.pdf",
        "ai_use": "cite-only",
        "licence_note": "Rules encoded, text not copied. Update affirms 2018 algorithm; no official "
                        "'HER2-low' result category; distinguishing IHC 0 from 1+ is clinically relevant.",
        "used_for": "HER2 IHC 0/1+/2+/3+ and ISH logic in pathology reports and checks.",
    },
    "CAP_PROTOCOLS": {
        "title": "CAP Cancer Protocol Templates (Breast Invasive Resection 4.11.0.0; Lung Resection)",
        "publisher": "College of American Pathologists",
        "url": "https://www.cap.org/protocols-and-guidelines/cancer-reporting-tools/cancer-protocol-templates",
        "ai_use": "cite-only",
        "licence_note": "Used only to choose which fields a synthetic pathology report contains.",
        "used_for": "Field list for synthetic pathology reports.",
    },
    "CTCAE_V6": {
        "title": "Common Terminology Criteria for Adverse Events v6.0 (July 2025)",
        "publisher": "US National Cancer Institute",
        "url": "https://dctd.cancer.gov/research/ctep-trials/for-sites/adverse-events/ctcae-v6.pdf",
        "ai_use": "allowed",
        "licence_note": "US government publication.",
        "used_for": "Toxicity names and grades in treatment notes.",
    },
    # ---- epidemiology used to make the case mix realistic ------------------------
    "SEER_BREAST_SUBTYPES": {
        "title": "SEER Cancer Stat Facts: Female Breast Cancer Subtypes (SEER 21, 2018-2022)",
        "publisher": "US National Cancer Institute",
        "url": "https://seer.cancer.gov/statfacts/html/breast-subtypes.html",
        "ai_use": "allowed",
        "licence_note": "US government statistics.",
        "used_for": "HR+/HER2- 69.8%, HR-/HER2- 10.7%, HR+/HER2+ 9.4%, HR-/HER2+ 3.9%, unknown 5.9%.",
    },
    "CDC_BREAST_STAGE": {
        "title": "U.S. Cancer Statistics Female Breast Cancer Stat Bite (2019-2023)",
        "publisher": "US CDC",
        "url": "https://www.cdc.gov/cancer/uscs/about/stat-bites/stat-bite-breast.htm",
        "ai_use": "allowed",
        "licence_note": "US government statistics.",
        "used_for": "About two-thirds localized, one in four regional, 6% distant.",
    },
    "SEER_NSCLC_STAGE": {
        "title": "SEER Cancer Statistics Review, NSCLC stage distribution (2010-2016)",
        "publisher": "US National Cancer Institute",
        "url": "https://seer.cancer.gov/csr/1975_2017/results_single/sect_15_table.14.pdf",
        "ai_use": "allowed",
        "licence_note": "US government statistics.",
        "used_for": "NSCLC localized 20%, regional 24%, distant 54%.",
    },
    "EGFR_META_2016": {
        "title": "EGFR mutation prevalence in NSCLC by region (meta-analysis, stage III/IV)",
        "publisher": "Oncotarget / PMC5863124",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5863124",
        "ai_use": "allowed",
        "licence_note": "Open access; numbers only.",
        "used_for": "EGFR mutation rate: Asian 49.1%, European 12.8%.",
    },
    "DRIVERS_REVIEW": {
        "title": "Oncogenic driver prevalence in NSCLC (review incl. Western ranges)",
        "publisher": "Molecular Diagnosis & Therapy (s40291-021-00563-1)",
        "url": "https://link.springer.com/article/10.1007/s40291-021-00563-1",
        "ai_use": "allowed",
        "licence_note": "Numbers only.",
        "used_for": "Western ranges: ALK 2-7%, EGFR 10-16%, KRAS 22-33%, ROS1 1-2%.",
    },
    "ASSUMPTION": {
        "title": "Project assumption (no verified source yet)",
        "publisher": "BNS project team",
        "url": "",
        "ai_use": "n/a",
        "licence_note": "Placeholder value. Replace with a sourced figure before results are reported.",
        "used_for": "Values we could not source during the 2026-12-04 search (e.g. PD-L1 TPS split).",
    },
    # ---- sources deliberately NOT fed to the agents --------------------------------
    "NCCN": {
        "title": "NCCN Clinical Practice Guidelines in Oncology",
        "publisher": "National Comprehensive Cancer Network",
        "url": "https://nccn.org/store/EULA/Default.aspx",
        "ai_use": "not-allowed",
        "licence_note": "The NCCN end-user licence does not extend to using NCCN content as input to AI "
                        "development, testing or training. Excluded unless a licence is obtained.",
        "used_for": "Nothing in the pipeline.",
    },
    "NICE": {
        "title": "NICE guidelines (NG101 breast, NG122 lung)",
        "publisher": "National Institute for Health and Care Excellence (UK)",
        "url": "https://www.nice.org.uk/reusing-our-content/use-of-our-content-for-ai-purposes",
        "ai_use": "not-allowed",
        "licence_note": "AI use needs written permission and a signed licence (fee for international use).",
        "used_for": "Nothing in the pipeline.",
    },
}


def source(source_id: str) -> dict:
    """Return the registry entry (raises KeyError on an unknown id, so typos fail loudly)."""
    return SOURCES[source_id]
