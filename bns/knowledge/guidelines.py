"""Guideline evidence library the six agents retrieve from.

Every snippet is OUR paraphrase, credited to its source (NCI PDQ text is copyright-free
with credit; ASCO and staging facts are short rule summaries with citation). NCCN and
NICE are deliberately absent - see bns/sources.py.

`checked` says how far each statement was verified on 2026-12-04:
  "verbatim"   - the statement was read in the source page text itself
  "summary"    - taken from a page summary, not yet confirmed against the text
  "assumption" - project placeholder with no source yet (needs clinical review)
"""

from __future__ import annotations

S = dict  # short alias to keep the table readable

SNIPPETS: list[dict] = [
    # ============================== NSCLC (NCI PDQ) ==============================
    S(id="NSCLC-FACTORS", source="NCI_PDQ_NSCLC", section="Factors Affecting Treatment Selection",
      cancer="lung", agents=["medical_oncology", "pathology", "surgery", "radiation_oncology"],
      checked="verbatim",
      text="Treatment choice depends on histology, stage, general health and comorbidities. "
           "Assessment of tumour genomic changes and PD-L1 expression is critical before "
           "starting systemic therapy."),
    S(id="NSCLC-PS", source="NCI_PDQ_NSCLC", section="Factors Affecting Treatment Selection",
      cancer="lung", agents=["medical_oncology", "supportive_care"], checked="verbatim",
      text="Evidence for systemic therapy comes mainly from patients with good performance "
           "status; its role is less certain when performance status is poor. Most patients "
           "with excellent performance status and stage IIIB/IIIC disease are candidates for "
           "combined-modality therapy."),
    S(id="NSCLC-EARLY-LOCAL", source="NCI_PDQ_NSCLC", section="Stage I and II NSCLC treatment",
      cancer="lung", agents=["surgery", "radiation_oncology", "medical_oncology"], checked="summary",
      text="For stage I-II NSCLC, surgical resection is the standard option for patients who "
           "can tolerate it; radiation therapy is used for patients who cannot have surgery."),
    S(id="NSCLC-II-ADJCHEMO", source="NCI_PDQ_NSCLC", section="Stage II - Adjuvant chemotherapy",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="Patients with completely resected stage II NSCLC may benefit from postoperative "
           "cisplatin-based chemotherapy. The benefit was larger with better performance status."),
    S(id="NSCLC-ADJ-EGFR", source="NCI_PDQ_NSCLC", section="Adjuvant targeted therapy (EGFR variants)",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="After resection, osimertinib is an adjuvant option for tumours with an EGFR exon 19 "
           "deletion or L858R variant."),
    S(id="NSCLC-ADJ-ALK", source="NCI_PDQ_NSCLC", section="Adjuvant targeted therapy (ALK variants)",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="After resection, alectinib is an adjuvant option for ALK-positive NSCLC."),
    S(id="NSCLC-ADJ-IO", source="NCI_PDQ_NSCLC", section="Adjuvant immunotherapy",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="Adjuvant atezolizumab is an option after resection of stage II-IIIA NSCLC with "
           "PD-L1 expression of 1% or more."),
    S(id="NSCLC-IIIA-PERIOP", source="NCI_PDQ_NSCLC", section="Resectable stage IIIA NSCLC",
      cancer="lung", agents=["medical_oncology", "surgery"], checked="verbatim",
      text="For resectable stage IIIA NSCLC, options include neoadjuvant chemotherapy and "
           "perioperative (neoadjuvant plus adjuvant) immunotherapy with chemotherapy, e.g. "
           "pembrolizumab (KEYNOTE-671), durvalumab (AEGEAN) or nivolumab (CheckMate 77T)."),
    S(id="NSCLC-PORT", source="NCI_PDQ_NSCLC", section="Resectable stage IIIA - adjuvant radiation",
      cancer="lung", agents=["radiation_oncology"], checked="verbatim",
      text="A meta-analysis found postoperative radiation therapy associated with worse overall "
           "survival (HR 1.18), with no clear harm in N2 disease; it is not routine after "
           "complete resection."),
    S(id="NSCLC-III-UNRES", source="NCI_PDQ_NSCLC", section="Unresectable stage IIIA/IIIB/IIIC",
      cancer="lung", agents=["radiation_oncology", "medical_oncology", "surgery"], checked="verbatim",
      text="Unresectable stage III NSCLC is best managed with chemotherapy, chemotherapy plus "
           "radiation, or radiation alone, depending on tumour sites and performance status. "
           "Concurrent chemoradiation is better than sequential (meta-analysis RR 0.86). "
           "Radiation alone is for patients who cannot have chemotherapy, or for palliation."),
    S(id="NSCLC-III-CONSOL", source="NCI_PDQ_NSCLC", section="Systemic consolidation after chemoradiation",
      cancer="lung", agents=["medical_oncology", "radiation_oncology"], checked="verbatim",
      text="After chemoradiation, durvalumab consolidation improved progression-free survival "
           "(PACIFIC, 16.8 vs 5.6 months). For EGFR-variant tumours, osimertinib after "
           "chemoradiation improved progression-free survival (LAURA, 39.1 vs 5.6 months)."),
    S(id="NSCLC-III-DOSE", source="NCI_PDQ_NSCLC", section="Unresectable stage III - radiation dose",
      cancer="lung", agents=["radiation_oncology"], checked="verbatim",
      text="Escalating thoracic radiation to 74 Gy worsened overall survival (HR 1.38) without "
           "improving local control, so standard-dose chemoradiation is used."),
    S(id="NSCLC-IV-EGFR", source="NCI_PDQ_NSCLC", section="Stage IV - EGFR tyrosine kinase inhibitors",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="Patients with EGFR exon 19 or exon 21 (L858R) variants may benefit from EGFR tyrosine "
           "kinase inhibitors as an alternative to chemotherapy; listed first-line options include "
           "osimertinib with or without chemotherapy, and amivantamab plus lazertinib."),
    S(id="NSCLC-IV-ALK", source="NCI_PDQ_NSCLC", section="Stage IV - ALK inhibitors",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="ALK-rearranged tumours (like ROS1 and NTRK) may benefit from targeted inhibitors as an "
           "alternative to chemotherapy; ALK options include alectinib, lorlatinib and brigatinib."),
    S(id="NSCLC-IV-ROS1", source="NCI_PDQ_NSCLC", section="Stage IV - ROS1 inhibitors",
      cancer="lung", agents=["medical_oncology"], checked="summary",
      text="ROS1-rearranged NSCLC: listed options include entrectinib, crizotinib and repotrectinib."),
    S(id="NSCLC-IV-BRAF", source="NCI_PDQ_NSCLC", section="Stage IV - BRAF V600E plus MEK inhibitors",
      cancer="lung", agents=["medical_oncology"], checked="summary",
      text="BRAF V600E-variant NSCLC: dabrafenib plus trametinib (BRAF plus MEK inhibition)."),
    S(id="NSCLC-IV-PDL1", source="NCI_PDQ_NSCLC", section="Stage IV - immune checkpoint inhibitors",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="Without a targetable driver, patients whose tumours have PD-L1 above 50% have improved "
           "survival with pembrolizumab. Immune checkpoint inhibitors are used with or without "
           "chemotherapy; with PD-L1 1% or more, nivolumab plus ipilimumab increased overall survival."),
    # Word for word from the PDQ page (read 2026-12-10), not a paraphrase.
    S(id="NSCLC-IV-CHEMO-IO", source="NCI_PDQ_NSCLC",
      section="Stage IV - factors affecting treatment selection (history and molecular features)",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="The addition of pembrolizumab to carboplatin-plus-pemetrexed chemotherapy for nonsquamous "
           "advanced lung cancer improves survival irrespective of PD-L1 expression."),
    S(id="NSCLC-IV-CHEMO", source="NCI_PDQ_NSCLC", section="Stage IV - cytotoxic combination chemotherapy",
      cancer="lung", agents=["medical_oncology"], checked="verbatim",
      text="Cytotoxic platinum-based combination chemotherapy, with maintenance after platinum, "
           "remains a stage IV option, notably when immunotherapy or targeted therapy is not available."),
    S(id="NSCLC-IV-LOCAL", source="NCI_PDQ_NSCLC", section="Stage IV - local therapies",
      cancer="lung", agents=["radiation_oncology", "supportive_care", "surgery"], checked="verbatim",
      text="Local therapies, including palliative radiation, are used for symptoms such as bone "
           "pain or brain metastases; palliative high-dose radiation gave a modest survival gain in "
           "patients with better performance status."),
    # ============================== SCLC (NCI PDQ) ===============================
    S(id="SCLC-STAGE", source="NCI_PDQ_SCLC", section="Limited- and extensive-stage disease",
      cancer="lung", agents=["radiology", "radiation_oncology", "medical_oncology", "pathology"], checked="verbatim",
      text="Limited-stage SCLC is confined to the hemithorax, mediastinum or supraclavicular nodes and "
           "can be encompassed in a tolerable radiation port; distant metastasis (M1) is always "
           "extensive stage. There is no universally accepted definition of limited stage."),
    S(id="SCLC-LD", source="NCI_PDQ_SCLC", section="Limited-stage SCLC treatment",
      cancer="lung", agents=["radiation_oncology", "medical_oncology", "surgery"], checked="verbatim",
      text="Chemotherapy plus thoracic radiation is the standard of care for limited-stage SCLC "
           "(about 5% absolute survival gain from adding radiation). Platinum plus etoposide is the "
           "most widely used regimen. Prophylactic cranial irradiation helps responders with good "
           "performance status; durvalumab after chemoradiation is listed as an option."),
    S(id="SCLC-ED", source="NCI_PDQ_SCLC", section="Extensive-stage SCLC treatment",
      cancer="lung", agents=["medical_oncology", "radiation_oncology"], checked="summary",
      text="Extensive-stage SCLC: platinum plus etoposide with an immune checkpoint inhibitor "
           "(atezolizumab or durvalumab); thoracic radiation for responders; surgery is not used."),
    # ============================ Breast (NCI PDQ) ===============================
    S(id="BR-BCS-RT", source="NCI_PDQ_BREAST", section="Radiation therapy after breast-conserving surgery",
      cancer="breast", agents=["radiation_oncology", "surgery"], checked="verbatim",
      text="Whole-breast radiation after breast-conserving surgery is supported by evidence "
           "(10-year recurrence 19% vs 35% without it): 45-50 Gy in 1.8-2 Gy fractions with an "
           "optional tumour-bed boost; 42.5 Gy over 3-4 weeks is a reasonable alternative for some."),
    S(id="BR-RT-OMIT", source="NCI_PDQ_BREAST", section="Omission of radiation in older women",
      cancer="breast", agents=["radiation_oncology"], checked="verbatim",
      text="In older women (70 or older in CALGB 9343, 65 or older in PRIME II) with small "
           "hormone-receptor-positive tumours taking endocrine therapy, omitting radiation after "
           "breast-conserving surgery is an option (local recurrence about 8% at 10 years)."),
    S(id="BR-PMRT", source="NCI_PDQ_BREAST", section="Postmastectomy radiation therapy",
      cancer="breast", agents=["radiation_oncology"], checked="verbatim",
      text="Postmastectomy radiation is for high-risk disease: four or more positive nodes, "
           "extracapsular extension, large tumours or close/positive deep margins. One to three "
           "positive nodes is an area of controversy."),
    S(id="BR-SLN", source="NCI_PDQ_BREAST", section="Sentinel lymph node biopsy",
      cancer="breast", agents=["surgery"], checked="verbatim",
      text="Sentinel node biopsy is used for clinically node-negative patients. After neoadjuvant "
           "therapy, dual-tracer mapping with at least three negative sentinel nodes may allow "
           "axillary dissection to be omitted."),
    S(id="BR-NEO", source="NCI_PDQ_BREAST", section="Preoperative systemic therapy",
      cancer="breast", agents=["medical_oncology", "surgery"], checked="verbatim",
      text="Neoadjuvant therapy is particularly favoured in triple-negative and HER2-positive disease. "
           "For HER2-negative disease an anthracycline/taxane regimen is typical. Preoperative "
           "endocrine therapy is an option for postmenopausal women unfit for chemotherapy."),
    S(id="BR-NEO-HER2", source="NCI_PDQ_BREAST", section="Preoperative therapy - HER2-positive",
      cancer="breast", agents=["medical_oncology", "surgery"], checked="verbatim",
      text="For HER2-positive tumours larger than 2 cm or node-positive (and locally advanced or "
           "inflammatory disease), pertuzumab plus trastuzumab with chemotherapy is used before surgery."),
    S(id="BR-ADJ-HER2", source="NCI_PDQ_BREAST", section="Postoperative therapy - HER2-positive",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="Standard adjuvant treatment of HER2-positive breast cancer is one year of HER2-targeted "
           "therapy. T-DM1 is used for residual disease after preoperative therapy (KATHERINE). Small "
           "node-negative tumours can be treated with paclitaxel plus trastuzumab (APT)."),
    S(id="BR-NEO-TNBC", source="NCI_PDQ_BREAST", section="Preoperative therapy - triple-negative",
      cancer="breast", agents=["medical_oncology"], checked="summary",
      text="For higher-risk triple-negative breast cancer, pembrolizumab is added to neoadjuvant "
           "chemotherapy (KEYNOTE-522); carboplatin addition has also been studied."),
    S(id="BR-ADJ-HRPOS", source="NCI_PDQ_BREAST", section="Postoperative therapy - HR-positive",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="Adjuvant endocrine therapy is given for at least 5 years. A 21-gene recurrence score "
           "guides chemotherapy: node-negative, score 11 or less means chemotherapy is not indicated "
           "and above 25 means it is; node-positive postmenopausal with score 25 or less, not indicated."),
    S(id="BR-ADJ-CDK46", source="NCI_PDQ_BREAST", section="Adjuvant CDK4/6 inhibitors",
      cancer="breast", agents=["medical_oncology"], checked="summary",
      text="Abemaciclib is an FDA-approved adjuvant CDK4/6 inhibitor for high-risk HR-positive, "
           "HER2-negative early breast cancer (monarchE)."),
    S(id="BR-MET-HRPOS", source="NCI_PDQ_BREAST", section="Metastatic HR-positive breast cancer",
      cancer="breast", agents=["medical_oncology", "surgery", "radiation_oncology"], checked="verbatim",
      text="Without visceral crisis, most patients receive sequential endocrine-based regimens before "
           "chemotherapy; a CDK4/6 inhibitor plus endocrine therapy is an appropriate first-line choice."),
    S(id="BR-MET-VISCERAL", source="NCI_PDQ_BREAST", section="Metastatic disease - visceral crisis",
      cancer="breast", agents=["medical_oncology"], checked="summary",
      text="Combination chemotherapy is often given for rapidly progressive disease or visceral crisis."),
    S(id="BR-MET-HER2LOW", source="NCI_PDQ_BREAST", section="Metastatic HER2-low breast cancer",
      cancer="breast", agents=["medical_oncology", "pathology"], checked="verbatim",
      text="HER2-low means IHC 1+, or IHC 2+ with negative ISH (about 60% of HER2-negative metastatic "
           "tumours). Trastuzumab deruxtecan improved outcomes in HER2-low disease (DESTINY-Breast04, -06)."),
    S(id="BR-MET-TNBC", source="NCI_PDQ_BREAST", section="Metastatic triple-negative breast cancer",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="For metastatic triple-negative disease with PD-L1 CPS of 10 or more, pembrolizumab plus "
           "chemotherapy improved survival (KEYNOTE-355)."),
    # =================== Breast, resource-stratified (ASCO 2024) =================
    S(id="RS-PRINCIPLE", source="ASCO_RS_MBC_2024", section="Guideline scope",
      cancer="breast", agents=["medical_oncology", "supportive_care"], checked="verbatim",
      text="Recommendations are stratified by resource setting (Basic, Limited, Enhanced, Maximal); "
           "clinicians should follow the recommendations for the highest resource stratum available."),
    S(id="RS-HER2POS", source="ASCO_RS_MBC_2024", section="First line, HER2-positive",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="Trastuzumab, pertuzumab and a taxane are recommended first line. Without pertuzumab, "
           "chemotherapy plus trastuzumab (Enhanced); if trastuzumab is unavailable, chemotherapy "
           "(Limited)."),
    S(id="RS-HRPOS", source="ASCO_RS_MBC_2024", section="First line, HR-positive HER2-negative",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="When an aromatase inhibitor plus CDK4/6 inhibitor combination is unavailable, use hormonal "
           "therapy alone; in Basic settings, tamoxifen."),
    S(id="RS-TNBC", source="ASCO_RS_MBC_2024", section="First line, triple-negative",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="PD-L1-positive: add an immune checkpoint inhibitor to chemotherapy in Enhanced settings. "
           "In Limited settings, or with unknown or negative PD-L1, single-agent chemotherapy."),
    S(id="RS-BRCA", source="ASCO_RS_MBC_2024", section="Germline BRCA1/2",
      cancer="breast", agents=["medical_oncology"], checked="verbatim",
      text="A PARP inhibitor may be offered in Enhanced settings. If unavailable: HR-positive, "
           "hormonal therapy; HR-negative, chemotherapy."),
    # ======================== Staging and pathology ===============================
    S(id="STG-LUNG-TNM9", source="TNM9_LUNG", section="Key updates from TNM 8 to TNM 9",
      cancer="lung", agents=["radiology", "surgery", "radiation_oncology"], checked="verbatim",
      text="TNM 9 splits N2 into N2a (a single ipsilateral mediastinal/subcarinal station) and N2b "
           "(several stations), and M1c into M1c1 (one extrathoracic organ system) and M1c2 (several). "
           "T1N1 is now IIA, T1N2a IIB, T2N2b IIIB and T3N2a IIIA; M1c1 and M1c2 are both IVB."),
    S(id="STG-BREAST-AJCC8", source="AJCC8_BREAST", section="Anatomic stage groups",
      cancer="breast", agents=["radiology", "surgery"], checked="summary",
      text="Breast anatomic stage: T1N0 IA; T1N1 or T2N0 IIA; T2N1 or T3N0 IIB; N2 or T3N1 IIIA; "
           "T4 IIIB; N3 IIIC; M1 IV."),
    S(id="PATH-HER2", source="ASCO_CAP_HER2_2023", section="HER2 testing algorithm",
      cancer="breast", agents=["pathology", "medical_oncology"], checked="verbatim",
      text="The 2023 ASCO/CAP update keeps the 2018 HER2 algorithm. HER2-low is not an official "
           "result category, but distinguishing IHC 0 from 1+ now matters clinically. An IHC 2+ "
           "(equivocal) result needs reflex in situ hybridisation."),
    S(id="TOX-CTCAE", source="CTCAE_V6", section="CTCAE v6.0",
      cancer="all", agents=["supportive_care", "medical_oncology"], checked="verbatim",
      text="Adverse events are graded 1-5 with CTCAE v6.0 (July 2025), which added guidance for "
           "abnormal baseline labs and immunotherapy-related events."),
    # ================== Work-up and supportive care (to be sourced) ==============
    S(id="WORKUP-STAGING", source="ASSUMPTION", section="Staging work-up (draft)",
      cancer="all", agents=["radiology", "surgery", "radiation_oncology", "medical_oncology"],
      checked="assumption",
      text="When an indeterminate lesion could change M or N category, staging is incomplete and "
           "treatment-intent decisions should wait for further imaging or tissue confirmation."),
    S(id="WORKUP-BIOMARKER", source="ASSUMPTION", section="Biomarker work-up (draft)",
      cancer="all", agents=["pathology", "medical_oncology", "surgery", "radiation_oncology"], checked="assumption",
      text="If required biomarker results are pending or the sample was insufficient, systemic-therapy "
           "selection should be deferred and repeat testing (or liquid biopsy) considered."),
    S(id="SUP-CHECKLIST", source="ASSUMPTION", section="Supportive care checklist (draft)",
      cancer="all", agents=["supportive_care"], checked="assumption",
      text="Screen every patient for pain, distress, nutrition and functional decline. Refer to "
           "palliative care when performance status is 2 or worse or symptoms are uncontrolled; offer "
           "smoking cessation to current smokers; discuss fertility before chemotherapy in "
           "premenopausal patients; manage grade 2+ toxicities before the next cycle."),
]

SNIPPET_BY_ID = {s["id"]: s for s in SNIPPETS}
assert len(SNIPPET_BY_ID) == len(SNIPPETS), "duplicate snippet id"
