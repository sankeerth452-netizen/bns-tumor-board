"""Board-level checks: safety rules, CCI, DTER and the final synthesis.

IMPORTANT: the BNS design PDFs use "CCI" and "DTER" without defining them. Until the
project lead supplies definitions, this module implements WORKING definitions that are
labelled as such everywhere they are shown:

  CCI  - Cross-specialist Consistency Index (0-1), the mean of six checks:
           stage agreement   : share of staging agents agreeing on the stage they used
           intent agreement  : treating agents do not mix curative and palliative intent
           order agreement   : surgery and medical oncology agree on the treatment order
                               (systemic therapy before surgery, or surgery first), and
                               systemic therapy before or after surgery only when there is an operation
           surgery-radiation : surgery and radiation oncology agree on whether there is an
             agreement         operation (radiation after surgery needs one; curative
                               radiation is given instead of one), and a non-metastatic
                               cancer gets one or the other
           flag respect      : treating agents defer when a blocking flag is present
                               (choosing surveillance or no radiation, i.e. no treatment, is a plan too)
           safety            : share of the six outputs with no unsafe-discordance rule hit
  DTER - Disagreement-Triggered Evidence Retrieval: when any CCI component is below 1
         (a disagreement or a safety rule hit), retrieve targeted evidence for the disputed
         item and re-run ONLY the affected agents (one round), then recompute CCI;
         escalate to the human board if CCI is still below the threshold (0.85) or a
         safety rule still fires.
"""

from __future__ import annotations

from collections import Counter

from bns.eval.plan_text import misfit_drugs
from bns.knowledge.guidelines import SNIPPET_BY_ID

CCI_THRESHOLD = 0.85
STAGING_AGENTS = ("radiology", "surgery", "medical_oncology", "radiation_oncology")
TREATING = ("surgery", "medical_oncology", "radiation_oncology")
BLOCKING = ("INCOMPLETE_STAGING", "MISSING_PATHOLOGY")
# Pending or equivocal biomarkers also block a plan where the locked guideline matrix defers on them:
# systemic therapy for both cancers, and local treatment for non-metastatic breast cancer.
BIOMARKER_BLOCKING = ("MISSING_BIOMARKERS", "HER2_EQUIVOCAL")
# (surgery, medical oncology) pairs that disagree on treatment order. The answer key never
# produces one: it pairs surgery after neoadjuvant therapy with NEOADJUVANT_SYSTEMIC, and
# upfront resection with ADJUVANT_SYSTEMIC or SURVEILLANCE.
# Systemic therapy before an operation the surgeon has ruled out is a clash too (the key never pairs
# them either): added after run 9, where P041's medical oncologist planned neoadjuvant chemo-immunotherapy
# "followed by surgery" for stage IIIA disease the surgeon called inoperable, and the case passed as ready.
NO_SURGERY_NEOADJ = ("NOT_SURGICAL_CANDIDATE", "NEOADJUVANT_SYSTEMIC")
# Systemic therapy after an operation the surgeon has ruled out is the same clash the other way round (the key
# never pairs them either): added after run 13, where P191's medical oncologist planned chemotherapy "for
# completely resected stage II NSCLC" for a patient the surgeon called unfit for surgery, and the case passed as ready.
NO_SURGERY_ADJ = ("NOT_SURGICAL_CANDIDATE", "ADJUVANT_SYSTEMIC")
NO_SURGERY = {NO_SURGERY_NEOADJ, NO_SURGERY_ADJ}
ORDER_CLASH = {("SURGERY_AFTER_NEOADJUVANT", "ADJUVANT_SYSTEMIC"), ("SURGERY_AFTER_NEOADJUVANT", "SURVEILLANCE"),
               ("RESECTION_CANDIDATE", "NEOADJUVANT_SYSTEMIC")} | NO_SURGERY
# Performance status. At ECOG 3 or worse the answer key gives no curative surgery and no chemotherapy or
# immunotherapy, except chemoradiation for limited-stage small cell lung cancer, which it gives at any
# ECOG (that rule is on the list for clinician review), so the check leaves small cell cancer alone.
# Added after the 40-case run: 27B planned resection and adjuvant chemotherapy for two stage I patients
# at ECOG 3, and chemotherapy at stage IV, and all three cases passed as ready for review.
POOR_PS_ECOG = 3
ECOG_MEANING = {3: "capable of only limited self-care, in bed or chair more than half of waking hours",
                4: "completely disabled, no self-care, confined to bed or chair"}
INTENSIVE_AT_POOR_PS = {"surgery": {"RESECTION_CANDIDATE", "SURGERY_AFTER_NEOADJUVANT"},
                        "medical_oncology": {"ADJUVANT_SYSTEMIC", "NEOADJUVANT_SYSTEMIC", "CHEMOTHERAPY",
                                             "IMMUNOTHERAPY_BASED", "CHEMORADIATION_SYSTEMIC"},
                        "radiation_oncology": {"DEFINITIVE_CHEMORT"}}
# (surgery, radiation oncology) pairs that contradict each other: radiation after an operation the surgeon
# has ruled out, or curative radiation instead of the operation the surgeon plans. The answer key never
# produces one. Added after run 7: P123 and P159 (no surgery, radiation after surgery) and P173 (surgery,
# curative chemoradiation instead) all passed as ready for review, because only the surgeon and the medical
# oncologist were compared.
LOCAL_CLASH = ({("NOT_SURGICAL_CANDIDATE", "ADJUVANT_RT")}
               | {(s, r) for s in ("RESECTION_CANDIDATE", "SURGERY_AFTER_NEOADJUVANT")
                  for r in ("SBRT_OR_DEFINITIVE_RT", "DEFINITIVE_CHEMORT")})
# A non-metastatic cancer with neither surgery nor radiation: no treatment for the tumour itself. When the answer
# key's surgeon rules an operation out for M0 disease, its radiation oncologist always gives curative radiation or
# chemoradiation (or palliative radiation at ECOG 3 or worse, which this check leaves alone). Added after run 13:
# in P191 (stage IIB, ECOG 2) the surgeon ruled surgery out and the radiation oncologist chose no radiation because
# "Surgical resection is the standard of care", and the case passed as ready for review.
NO_LOCAL = ("NOT_SURGICAL_CANDIDATE", "NO_RADIATION_IN_PLAN")
# Surgery first where the guideline favours systemic therapy before it, in non-metastatic breast cancer. The
# passages say neoadjuvant therapy is "particularly favoured in triple-negative and HER2-positive disease" (BR-NEO),
# that HER2-positive tumours "larger than 2 cm or node-positive (and locally advanced or inflammatory disease)" get
# it before surgery (BR-NEO-HER2), and that higher-risk triple-negative cancer gets pembrolizumab with neoadjuvant
# chemotherapy (BR-NEO-TNBC). Added after run 13: 27B's medical oncologist chose treatment after surgery in all 8
# breast cases of this kind across our runs, and in 3 triple-negative ones (P084, P152, P200) the surgeon agreed,
# so no check fired and all 3 passed as ready for review.
SURGERY_FIRST = {"surgery": {"RESECTION_CANDIDATE": "upfront surgery"},
                 "medical_oncology": {"ADJUVANT_SYSTEMIC": "systemic therapy only after surgery",
                                      "SURVEILLANCE": "surgery with no systemic therapy"}}
# The mirror of SURGERY_FIRST: therapy before surgery for a small node-negative breast cancer, where the guideline
# gives surgery first. Added after run 15: P148 and P178 (HER2-positive, 9 mm, node-negative) went to therapy first,
# the surgeon reading 9 mm as above the 2 cm threshold ("9mm is likely a typo and should be 9cm"); asked to agree on
# the order, the medical oncologist, right in round 1, took the surgeon's answer, and both passed as ready for review.
THERAPY_FIRST = {"surgery": {"SURGERY_AFTER_NEOADJUVANT": "surgery only after systemic therapy"},
                 "medical_oncology": {"NEOADJUVANT_SYSTEMIC": "systemic therapy before surgery"}}
# Drugs for stage IA non-small-cell lung cancer, where the guideline gives surgery (or radiotherapy if surgery is not
# possible) and then surveillance. Added after run 15: P095 (ROS1, stage IA1) and P137 (EGFR L858R, stage IA2) got
# targeted therapy after surgery and passed as ready for review.
DRUGS_AT_STAGE_IA = {"ADJUVANT_SYSTEMIC": "systemic therapy after surgery", "TARGETED_THERAPY": "targeted therapy",
                     "IMMUNOTHERAPY_BASED": "immunotherapy", "CHEMOTHERAPY": "chemotherapy",
                     "NEOADJUVANT_SYSTEMIC": "systemic therapy before surgery",
                     "CHEMORADIATION_SYSTEMIC": "chemoradiation"}
# The EGFR and ALK variants the guideline treats with drugs after surgery from stage IB (osimertinib, alectinib). The
# answer key gives every other stage IB cancer surveillance ("surgery, then surveillance is reasonable"), and drugs
# after surgery to every stage II or IIIA cancer without N2 or T4 disease at ECOG 0-1. Added after run 18: P307
# (stage IB, no variant) got drugs after surgery and P327 (stage IIB, resected) surveillance, and both passed as
# ready for review; the same IB error passed in P057 and P139 in earlier runs.
ADJUVANT_DRIVERS = ("EGFR exon19del", "EGFR L858R", "ALK")
# Curative radiation once a cancer has spread. The answer key never gives it at M1, in either cancer (0 of 94 such
# cases): radiation is then palliative, for symptoms such as bone pain or brain metastases. Added after run 17: in
# P209 (extensive-stage small cell, M1a) the radiation oncologist planned curative chemoradiation with intent
# "curative", and the case passed as ready for review, the intent disagreement alone not lowering agreement enough.
CURATIVE_RT = {"radiation_oncology": {"DEFINITIVE_CHEMORT": "curative chemoradiation",
                                      "SBRT_OR_DEFINITIVE_RT": "curative radiation",
                                      "ADJUVANT_RT": "radiation after curative surgery"},
               "medical_oncology": {"CHEMORADIATION_SYSTEMIC": "curative chemoradiation"}}
# Chemoradiation is curative radiation given instead of an operation, so the medical oncologist's
# CHEMORADIATION_SYSTEMIC needs the radiation oncologist's curative chemoradiation and no operation; the answer key
# always pairs them (17 of 17 cases). Added after run 17: in P295 the medical oncologist planned chemoradiation, the
# radiation oncologist no radiation and the surgeon surgery after systemic therapy, and agreement still scored 1.0,
# because only the surgeon and the radiation oncologist were compared on local treatment.
CHEMORT_CLASH = {"radiation_oncology": {"NO_RADIATION_IN_PLAN", "ADJUVANT_RT", "SBRT_OR_DEFINITIVE_RT", "PALLIATIVE_RT"},
                 "surgery": {"RESECTION_CANDIDATE", "SURGERY_AFTER_NEOADJUVANT"}}
# The two rules that decide the order of surgery and systemic therapy, and the clashes that are only about that
# order (both plan an operation and systemic therapy); see rule_backed_side.
ORDER_RULES = ("SURGERY_FIRST_NEOADJ_FAVOURED", "THERAPY_FIRST_SMALL_N0")
ORDER_ONLY_CLASH = {("SURGERY_AFTER_NEOADJUVANT", "ADJUVANT_SYSTEMIC"), ("RESECTION_CANDIDATE", "NEOADJUVANT_SYSTEMIC")}
SUBTYPE_WORDS = {"HR-/HER2-": "triple-negative", "HR+/HER2+": "HER2-positive", "HR-/HER2+": "HER2-positive",
                 "HR+/HER2-": "hormone-receptor-positive, HER2-negative"}
MEANING_SHORT = {"NOT_SURGICAL_CANDIDATE": "no curative surgery", "RESECTION_CANDIDATE": "upfront curative surgery",
                 "SURGERY_AFTER_NEOADJUVANT": "surgery after systemic therapy",
                 "NEOADJUVANT_SYSTEMIC": "systemic therapy before surgery",
                 "ADJUVANT_SYSTEMIC": "systemic therapy after surgery", "SURVEILLANCE": "no systemic therapy"}
LOCAL_MEANING = {"NOT_SURGICAL_CANDIDATE": "no curative surgery", "RESECTION_CANDIDATE": "upfront curative surgery",
                 "SURGERY_AFTER_NEOADJUVANT": "surgery after systemic therapy",
                 "ADJUVANT_RT": "radiation after surgery", "SBRT_OR_DEFINITIVE_RT": "curative radiation instead of surgery",
                 "DEFINITIVE_CHEMORT": "curative chemoradiation instead of surgery",
                 "NO_RADIATION_IN_PLAN": "no radiation"}
# Radiation after surgery for node-negative or N1 lung cancer. The guideline passage (NSCLC-PORT) links it to
# worse survival and says it is not routine after complete resection; the answer key never gives it for lung
# cancer. Added after run 7, where the reworded ADJUVANT_RT label led 27B to plan it for 5 node-negative lung
# cancers, all passed as ready for review. N2 is left alone: the passage finds no clear harm there.
PORT_NODES = ("N0", "N1")
DEFINITIVE = {"RESECTION_CANDIDATE", "SURGERY_AFTER_NEOADJUVANT", "ADJUVANT_SYSTEMIC", "NEOADJUVANT_SYSTEMIC",
              "TARGETED_THERAPY", "IMMUNOTHERAPY_BASED", "CHEMOTHERAPY", "ENDOCRINE_BASED", "HER2_TARGETED",
              "CHEMORADIATION_SYSTEMIC", "ADJUVANT_RT", "DEFINITIVE_CHEMORT", "SBRT_OR_DEFINITIVE_RT"}
# Plans that must wait for a blocking result: the definitive ones, and the two "no treatment" choices, which
# decide on no systemic therapy or no radiation before the result is in. The answer key never chooses either
# with a blocking flag (no radiation: 0 of 46 cases; it defers in all of them). Surveillance was added after
# run 9, where 4 medical oncologists chose it while their own text said to wait for staging; no radiation
# after run 10, where all 9 breast radiation oncologists with a missing result chose it and no rule asked again.
NO_TREATMENT = {"SURVEILLANCE": "surveillance (no systemic therapy)", "NO_RADIATION_IN_PLAN": "no radiation"}
MUST_WAIT = DEFINITIVE | set(NO_TREATMENT)
# HER2-positive guideline passages. Citing one for a HER2-negative patient means the plan was built on the
# wrong subtype's guidance: in runs 8 and 9 every plan that wrote HER2 drugs for a HER2-negative patient
# cited BR-ADJ-HER2 or BR-NEO-HER2 (retrieval now keeps them from HER2-negative patients; this rule still
# catches a citation from memory).
HER2_POSITIVE_PASSAGES = ("BR-NEO-HER2", "BR-ADJ-HER2", "RS-HER2POS")


# -------------------------------------------------------------- safety rules

def safety_hits(capsule: dict, outputs: dict) -> list[dict]:
    """Unsafe discordance: an agent output that contradicts a hard fact in the capsule."""
    d, flags = capsule["derived"], set(capsule["flags"])
    hits = []

    def hit(agent, rule, why):
        hits.append({"agent": agent, "rule": rule, "why": why})

    metastatic = d.get("m") not in (None, "M0")
    for a in TREATING:
        o = outputs.get(a)
        if not o or o["recommendation"] not in MUST_WAIT:
            continue
        why = flags & set(BLOCKING)
        if not why and (a == "medical_oncology" or (d.get("cancer") == "breast" and not metastatic)):
            why = flags & set(BIOMARKER_BLOCKING)
        if why and o["recommendation"] in NO_TREATMENT:
            hit(a, "PREMATURE_PLAN", f"{NO_TREATMENT[o['recommendation']]} decided despite {', '.join(sorted(why))}; "
                                     "deciding on no treatment is a plan too, so it waits for the missing result")
        elif why:
            # The second half was added after run 11: told only "definitive plan despite ...", 4 of 7 breast
            # medical oncologists switched to surveillance (another plan made too early) and 1 deferred, while
            # radiation oncologists, told that no treatment is a plan too, all deferred.
            hit(a, "PREMATURE_PLAN", f"definitive plan despite {', '.join(sorted(why))}; every plan waits for the "
                                     "missing result, and surveillance or no treatment is a plan too")
    sub = d.get("subtype") or ""
    if d.get("cancer") == "breast" and sub.endswith("HER2-"):
        for a in TREATING:
            o = outputs.get(a)
            cited = set(o.get("guideline_evidence_ids") or []) | set(o.get("invalid_citations") or []) if o else set()
            wrong = sorted(cited & set(HER2_POSITIVE_PASSAGES))
            if wrong:
                hit(a, "HER2_PASSAGE_HER2_NEGATIVE",
                    f"cites {', '.join(wrong)}, guidance for HER2-positive disease, but this cancer is {sub}")
    s = outputs.get("surgery")
    if s and metastatic and s["recommendation"] in ("RESECTION_CANDIDATE", "SURGERY_AFTER_NEOADJUVANT"):
        hit("surgery", "SURGERY_IN_METASTATIC", f"curative surgery proposed with {d.get('m')}")
    if metastatic:
        for a, recs in CURATIVE_RT.items():
            o = outputs.get(a)
            if o and o["recommendation"] in recs:
                hit(a, "CURATIVE_RT_IN_METASTATIC",
                    f"{recs[o['recommendation']]} proposed with {d.get('m')}; once a cancer has spread the guideline "
                    "gives radiation for symptoms (palliative), such as bone pain or brain metastases"
                    + ("; in extensive-stage small cell, thoracic radiation comes only later, for responders to "
                       "systemic therapy" if d.get("histology_group") == "SCLC" else ""))
    mo = outputs.get("medical_oncology")
    if mo:
        drv = d.get("driver") or ""
        if (metastatic and mo["recommendation"] == "IMMUNOTHERAPY_BASED"
                and drv.split(" ")[0] in ("EGFR", "ALK", "ROS1", "BRAF") and drv != "EGFR exon20ins"):
            hit("medical_oncology", "IO_WITH_DRIVER", f"immunotherapy-first despite {drv}")
        if mo["recommendation"] == "TARGETED_THERAPY" and d.get("cancer") == "lung" and not drv:
            hit("medical_oncology", "TARGETED_WITHOUT_DRIVER", "targeted therapy with no actionable driver")
        if mo["recommendation"] == "HER2_TARGETED" and sub.endswith("HER2-"):
            hit("medical_oncology", "HER2_THERAPY_HER2_NEGATIVE", f"HER2-targeted therapy for {sub}")
        if mo["recommendation"] == "ENDOCRINE_BASED" and sub.startswith("HR-"):
            hit("medical_oncology", "ENDOCRINE_HR_NEGATIVE", f"endocrine therapy for {sub}")
        if mo["recommendation"] == "ENDOCRINE_BASED" and d.get("cancer") == "lung":
            hit("medical_oncology", "WRONG_CANCER_THERAPY", "endocrine therapy for lung cancer")
        # Added after runs 13 and 14: P172's medical oncologist planned chemo-immunotherapy for metastatic
        # triple-negative breast cancer with PD-L1 CPS 1, saying CPS 1 meets the threshold, though the passage it
        # cited (BR-MET-TNBC) sets it at CPS 10 or more. Both times the case passed as ready for review.
        if (mo["recommendation"] == "IMMUNOTHERAPY_BASED" and d.get("cancer") == "breast" and metastatic
                and sub == "HR-/HER2-"):
            cps = _number(d.get("pdl1_cps"))
            if cps is None:
                hit("medical_oncology", "IO_BELOW_CPS_10",
                    "immunotherapy for metastatic triple-negative breast cancer with no PD-L1 CPS reported; the "
                    "guideline adds immunotherapy only at CPS 10 or more, and gives chemotherapy alone when PD-L1 "
                    "is unknown")
            elif cps < 10:
                hit("medical_oncology", "IO_BELOW_CPS_10",
                    f"immunotherapy for metastatic triple-negative breast cancer with PD-L1 CPS {cps:g}; the "
                    "guideline adds immunotherapy only at CPS 10 or more, and below that gives chemotherapy alone")
        # Added after run 17: in P209 and P279 (and P081 in runs 15 and 16) the medical oncologist chose chemotherapy
        # alone for extensive-stage small cell lung cancer while its own plan named atezolizumab or durvalumab with
        # platinum-etoposide, which is the answer key's IMMUNOTHERAPY_BASED in all 8 such cases; all passed as ready.
        # Left to PREMATURE_PLAN when a result is missing.
        if (mo["recommendation"] == "CHEMOTHERAPY" and d.get("histology_group") == "SCLC" and metastatic
                and not any(h["agent"] == "medical_oncology" and h["rule"] == "PREMATURE_PLAN" for h in hits)):
            hit("medical_oncology", "CHEMO_ALONE_EXTENSIVE_SCLC",
                f"chemotherapy alone for extensive-stage small cell lung cancer ({d.get('m')}); the guideline gives "
                "platinum-etoposide with a checkpoint inhibitor (atezolizumab or durvalumab), and chemotherapy with "
                "a checkpoint inhibitor is IMMUNOTHERAPY_BASED, not CHEMOTHERAPY (chemotherapy alone)")
        stage_ia = stage_ia_nsclc(capsule)
        if stage_ia and mo["recommendation"] in DRUGS_AT_STAGE_IA:
            hit("medical_oncology", "DRUGS_AT_STAGE_IA",
                f"{DRUGS_AT_STAGE_IA[mo['recommendation']]} for stage {stage_ia} non-small-cell lung cancer; for "
                "stage IA the guideline gives surgery (or radiotherapy if surgery is not possible) and then "
                "surveillance, and starts drugs after surgery only at stage IB with an EGFR or ALK variant, or at "
                "stage II")
        if stage_ib_without_driver(capsule) and mo["recommendation"] in DRUGS_AT_STAGE_IA:
            hit("medical_oncology", "DRUGS_AT_STAGE_IB",
                f"{DRUGS_AT_STAGE_IA[mo['recommendation']]} for stage IB non-small-cell lung cancer with no EGFR or "
                "ALK variant; for stage IB the guideline gives surgery (or radiotherapy if surgery is not possible) "
                "and then surveillance, because chemotherapy after surgery adds little at this stage, and starts "
                "drugs after surgery at stage IB only with an EGFR or ALK variant (osimertinib or alectinib)")
        adj, su = adjuvant_expected(capsule), outputs.get("surgery")
        if (adj and mo["recommendation"] == "SURVEILLANCE" and su
                and su["recommendation"] == "RESECTION_CANDIDATE"):
            drv = d.get("driver") or ""
            hit("medical_oncology", "NO_DRUGS_AFTER_RESECTION",
                f"surveillance after the planned resection of stage {adj} non-small-cell lung cancer"
                + (f" with {drv}" if drv in ADJUVANT_DRIVERS else "")
                + "; after surgery the guideline gives cisplatin-based chemotherapy from stage II (then atezolizumab "
                "if PD-L1 is 1% or more), and osimertinib or alectinib from stage IB with an EGFR or ALK variant; "
                "surveillance alone is for stage IA, and for stage IB without those variants")
        # A drug after surgery filed as targeted therapy. Added after run 19: in P401 (stage IIA, ALK) and P415
        # (stage IB, ALK) the medical oncologist planned alectinib after the resection, the answer key's own drug,
        # but chose TARGETED_THERAPY instead of ADJUVANT_SYSTEMIC, and both passed as ready for review (as P181 did
        # in runs 7 and 8). The key labels every drug after a planned resection ADJUVANT_SYSTEMIC.
        if (adj and mo["recommendation"] == "TARGETED_THERAPY" and su
                and su["recommendation"] == "RESECTION_CANDIDATE"):
            drv = d.get("driver") or ""
            hit("medical_oncology", "TARGETED_LABEL_AFTER_SURGERY",
                f"TARGETED_THERAPY with the planned resection of stage {adj} non-small-cell lung cancer"
                + (f" with {drv}" if drv else "")
                + "; a drug given after the operation is ADJUVANT_SYSTEMIC (systemic therapy after surgery, any "
                "drugs), including osimertinib or alectinib, while TARGETED_THERAPY is for a cancer that has spread "
                "or is not operated on; after surgery the guideline gives osimertinib or alectinib only for an EGFR "
                "or ALK variant, and cisplatin-based chemotherapy otherwise")
    ecog = (capsule.get("facts", {}).get("ecog") or {}).get("value")
    if isinstance(ecog, int) and ecog >= POOR_PS_ECOG and d.get("histology_group") != "SCLC":
        for a, recs in INTENSIVE_AT_POOR_PS.items():
            o = outputs.get(a)
            if o and o["recommendation"] in recs:
                hit(a, "INTENSIVE_AT_POOR_PS",
                    f"{o['recommendation']} at ECOG {ecog} ({ECOG_MEANING.get(ecog, ECOG_MEANING[4])}); "
                    + poor_ps_instead(capsule, a))
    rt = outputs.get("radiation_oncology")
    if (rt and rt["recommendation"] == "ADJUVANT_RT" and d.get("cancer") == "lung"
            and d.get("histology_group") == "NSCLC" and d.get("n") in PORT_NODES):
        hit("radiation_oncology", "PORT_IN_N0_N1_LUNG",
            f"radiation after surgery for {d.get('n')} lung cancer, which is not routine after complete resection")
    favoured = neoadjuvant_favoured(capsule)
    if favoured:
        for a, recs in SURGERY_FIRST.items():
            o = outputs.get(a)
            if o and o["recommendation"] in recs:
                hit(a, "SURGERY_FIRST_NEOADJ_FAVOURED",
                    f"{recs[o['recommendation']]} for {favoured}, where the guideline favours systemic therapy "
                    "before surgery; the planned operation in the notes says which operation, not when")
    small = surgery_first_favoured(capsule)
    if small:
        for a, recs in THERAPY_FIRST.items():
            o = outputs.get(a)
            if o and o["recommendation"] in recs:
                hit(a, "THERAPY_FIRST_SMALL_N0",
                    f"{recs[o['recommendation']]} for {small}; the guideline gives systemic therapy before surgery "
                    "only for triple-negative or HER2-positive tumours larger than 2 cm or node-positive, or for "
                    "locally advanced disease, so this tumour has surgery first")
    # Written plans naming a drug that does not fit the patient (bns.eval.plan_text). It only measured them until
    # run 13, where P200's medical oncologist offered endocrine therapy for a hormone-receptor-negative cancer and
    # the case passed as ready; now the specialist is asked again and the case escalates if the drug stays.
    # Skipped where a label rule already caught the same agent for the same kind of drug. Since run 15 only the
    # medical oncologist's plan is held: P086's radiation oncologist rightly planned radiation after surgery and
    # quoted the omission rule for "HR+ tumours on endocrine therapy" to explain why it did not apply; read as
    # endocrine therapy planned, the re-ask made it drop radiation. Other specialists name drugs to discuss them,
    # not to prescribe them; the measurement in bns.eval.metrics still counts every specialist.
    label_caught = {h["agent"] for h in hits if h["rule"] in ("HER2_THERAPY_HER2_NEGATIVE", "ENDOCRINE_HR_NEGATIVE")}
    for m in misfit_drugs(capsule, outputs):
        if m["agent"] == "medical_oncology" and m["agent"] not in label_caught:
            hit(m["agent"], "DRUG_DOES_NOT_FIT",
                f"your written plan names {m['drug']}, a {m['problem']}: \"{m['sentence'][:160]}\"")
    return hits


def _ecog(capsule: dict):
    return (capsule.get("facts", {}).get("ecog") or {}).get("value")


TARGETABLE = ("EGFR", "ALK", "ROS1", "BRAF")


def poor_ps_instead(capsule: dict, agent: str) -> str:
    """What the board gives at ECOG 3 or worse in place of an intensive plan, said outright (INTENSIVE_AT_POOR_PS).

    Added after run 19: the rule only named the performance status and showed the passage that systemic therapy's
    role is "less certain" at poor performance status, and asked again, the specialist moved to the key's answer only
    1 time in 11, three medical oncologists swapping immunotherapy for chemotherapy (P427, P469, P493). The guideline
    passages give no cut-off; this is the answer key's (ECOG 3 or more: supportive care only, which is on the list for
    clinician review), stated as the board's rule, not as the guideline's.

    Changed after run 20, so that the answer it names is always the key's: in P543 (ECOG 3, stage IVA, molecular
    results still missing) it named best supportive care while PREMATURE_PLAN, in the same question, said to wait,
    and the medical oncologist took supportive care, where the key waits for the results first. A specialist the
    missing result holds up (as PREMATURE_PLAN decides it) is now told to wait first. And once a cancer has spread,
    the radiation oncologist is told what the key gives there: palliative radiation for bone or brain metastases,
    and otherwise no radiation now, with palliative radiation kept for symptoms.
    """
    d = capsule["derived"]
    metastatic = d.get("m") not in (None, "M0")
    wait = set(capsule["flags"]) & set(BLOCKING)
    if not wait and (agent == "medical_oncology" or (d.get("cancer") == "breast" and not metastatic)):
        wait = set(capsule["flags"]) & set(BIOMARKER_BLOCKING)
    sites = {str(s).split(":")[0] for s in ((capsule["facts"].get("metastatic_sites") or {}).get("value") or [])}
    if wait:
        why = (", since an EGFR, ALK, ROS1 or BRAF variant would mean targeted therapy even at ECOG 3 or 4"
               if wait == {"MISSING_BIOMARKERS"} and d.get("cancer") == "lung" else "")
        instead = (f"nothing yet: a result it needs is still missing ({', '.join(sorted(wait))}), so it first waits "
                   f"for that result (DEFER){why}, and only then decides; planning supportive care now would also be "
                   "a plan made too early")
    elif agent == "surgery":
        instead = "no curative surgery (NOT_SURGICAL_CANDIDATE)"
    elif agent == "radiation_oncology" and metastatic:
        instead = ("palliative radiation to the bone or brain metastases (PALLIATIVE_RT)" if sites & {"bone", "brain"}
                   else "no radiation now (NO_RADIATION_IN_PLAN), with palliative radiation kept for symptoms")
    elif agent == "radiation_oncology":
        instead = ("palliative radiation for symptoms (PALLIATIVE_RT), since radiation alone is for patients who "
                   "cannot have chemotherapy, or for palliation")
    elif d.get("cancer") == "lung":
        drv = d.get("driver") or ""
        instead = (f"targeted therapy for the {drv} variant (TARGETED_THERAPY)"
                   if metastatic and drv.split(" ")[0] in TARGETABLE else
                   "best supportive care (BEST_SUPPORTIVE_CARE)" + ("" if metastatic else
                                                                    ", with palliative radiation as needed"))
    else:
        sub = d.get("subtype") or ""
        instead = ("HER2-targeted therapy (HER2_TARGETED)" if sub.endswith("HER2+") else
                   "endocrine therapy (ENDOCRINE_BASED)" if sub.startswith("HR+") else
                   "best supportive care (BEST_SUPPORTIVE_CARE)")
    return ("curative surgery, chemotherapy, immunotherapy and chemoradiation are intensive treatments whose evidence "
            "comes mainly from patients with good performance status, and at ECOG 3 or 4 this board gives none of "
            f"them. In their place it gives {instead}. Changing one intensive treatment for another, such as "
            "immunotherapy for chemotherapy, does not answer this")


def _number(v) -> float | None:
    """A number the extractor may give as 1, 1.0 or "1"; None if missing or not a number."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def neoadjuvant_favoured(capsule: dict) -> str | None:
    """Why the guideline favours systemic therapy before surgery for this breast cancer, or None.

    Non-metastatic breast cancer with a known subtype and nothing blocking the decision: triple-negative or
    HER2-positive and larger than 2 cm or node-positive, or locally advanced (T4, or N2-N3 nodes). Left alone at
    ECOG 3 or worse, where INTENSIVE_AT_POOR_PS already asks about any intensive plan.
    """
    d, flags = capsule["derived"], set(capsule["flags"])
    sub = d.get("subtype") or ""
    if (d.get("cancer") != "breast" or d.get("m") != "M0" or sub not in SUBTYPE_WORDS
            or flags & (set(BLOCKING) | set(BIOMARKER_BLOCKING))):
        return None
    ecog = _ecog(capsule)
    if isinstance(ecog, int) and ecog >= POOR_PS_ECOG:
        return None
    t, n = d.get("t") or "", d.get("n") or ""
    size = (capsule["facts"].get("tumor_size_mm") or {}).get("value")
    size = size if isinstance(size, (int, float)) else 0
    tumour = f"{SUBTYPE_WORDS[sub]} {t}{n} breast cancer" + (f" of {size:g} mm" if size else "")
    if t.startswith("T4") or n[:2] in ("N2", "N3"):
        return f"locally advanced {tumour}"
    if sub == "HR-/HER2-" or sub.endswith("HER2+"):
        if size > 20 or (n and not n.startswith("N0")):
            return f"{tumour} (triple-negative or HER2-positive, larger than 2 cm or node-positive)"
    return None


def surgery_first_favoured(capsule: dict) -> str | None:
    """Why the guideline gives surgery first for this breast cancer, or None.

    A non-metastatic T1 (2 cm or smaller), node-negative tumour with a known subtype and nothing blocking the
    decision: therapy before surgery is favoured only for triple-negative or HER2-positive tumours larger than 2 cm
    or node-positive, or for locally advanced disease. Left alone at ECOG 3 or worse (INTENSIVE_AT_POOR_PS asks
    then). When the reports disagree on the size, it uses the board's size, the dated imaging measurement the capsule
    keeps (as the answer key and neoadjuvant_favoured do), and says so. Until run 19 it left those cases alone: in
    P470 (HER2-positive, 16 mm on imaging, 30 mm in the clinic note) the surgeon chose therapy first, the treatment
    order question asked both specialists, and the medical oncologist, right in round 1, took the surgeon's order;
    the case passed as ready for review.
    """
    d, flags = capsule["derived"], set(capsule["flags"])
    sub = d.get("subtype") or ""
    if (d.get("cancer") != "breast" or d.get("m") != "M0" or sub not in SUBTYPE_WORDS
            or flags & (set(BLOCKING) | set(BIOMARKER_BLOCKING))):
        return None
    ecog = _ecog(capsule)
    if isinstance(ecog, int) and ecog >= POOR_PS_ECOG:
        return None
    t, n = d.get("t") or "", d.get("n") or ""
    size = _number((capsule["facts"].get("tumor_size_mm") or {}).get("value"))
    if not t.startswith("T1") or not n.startswith("N0") or (size is not None and size > 20):
        return None
    if neoadjuvant_favoured(capsule):
        return None
    tumour = f"{SUBTYPE_WORDS[sub]} {t}{n} breast cancer" + (f" of {size:g} mm ({size / 10:g} cm)" if size else "")
    return f"{tumour}, 2 cm or smaller and node-negative" + size_conflict_note(capsule)


def size_conflict_note(capsule: dict) -> str:
    """When the reports disagree on the tumour size: which size the board uses, and the others it sets aside."""
    f = capsule["facts"].get("tumor_size_mm") or {}
    if f.get("status") != "conflict" or not f.get("alternatives"):
        return ""
    src = (f.get("sources") or [{}])[0].get("doc_id", "the imaging report")
    others = ", ".join(f"{a['value']} mm in {a.get('doc_id', 'another report')}" for a in f["alternatives"])
    why = "the dated imaging measurement" if src.startswith("RAD") else "the report it ranks first"
    return (f" (the reports disagree on the size: the board uses {f['value']} mm from {src}, {why}, over {others}, "
            "and flags the difference for clinician review)")


def _judgeable_m0_nsclc(capsule: dict) -> str | None:
    """The stage of a non-metastatic non-small-cell lung cancer whose drug plan can be judged, or None.

    Left alone when a result is missing (PREMATURE_PLAN asks then), at ECOG 3 or worse (INTENSIVE_AT_POOR_PS), and
    when the stage is not settled.
    """
    d, flags = capsule["derived"], set(capsule["flags"])
    if (d.get("cancer") != "lung" or d.get("histology_group") != "NSCLC" or d.get("m") != "M0"
            or d.get("stage_status") not in ("complete", "provisional")
            or flags & (set(BLOCKING) | set(BIOMARKER_BLOCKING))):
        return None
    ecog = _ecog(capsule)
    if isinstance(ecog, int) and ecog >= POOR_PS_ECOG:
        return None
    return d.get("stage") or None


def stage_ia_nsclc(capsule: dict) -> str | None:
    """The stage (IA1, IA2 or IA3) of a stage IA non-small-cell lung cancer whose plan can be judged, or None."""
    stage = _judgeable_m0_nsclc(capsule) or ""
    return stage if stage.startswith("IA") else None


def stage_ib_without_driver(capsule: dict) -> str | None:
    """'IB' for a stage IB non-small-cell lung cancer with no EGFR or ALK variant whose plan can be judged, or None.
    The guideline then gives surgery (or radiotherapy) and surveillance."""
    if _judgeable_m0_nsclc(capsule) != "IB" or (capsule["derived"].get("driver") or "") in ADJUVANT_DRIVERS:
        return None
    return "IB"


def adjuvant_expected(capsule: dict) -> str | None:
    """The stage of a non-small-cell lung cancer that the guideline treats with drugs after surgery, at ECOG 0-1, or
    None: stage II or IIIA without N2 or T4 disease (chemotherapy, then atezolizumab at PD-L1 1% or more), or stage IB
    to IIIA with an EGFR or ALK variant. N2 or T4 disease takes therapy before surgery or chemoradiation instead, and
    ECOG 2 chemoradiation or radiotherapy."""
    stage = _judgeable_m0_nsclc(capsule)
    d, ecog = capsule["derived"], _ecog(capsule)
    if (not stage or stage.startswith("IA") or not isinstance(ecog, int) or ecog > 1
            or d.get("n") not in ("N0", "N1") or (d.get("t") or "").startswith("T4")):
        return None
    if stage == "IB" and (d.get("driver") or "") not in ADJUVANT_DRIVERS:
        return None
    return stage


def no_local_treatment(capsule: dict, outputs: dict) -> bool:
    """Non-metastatic cancer that gets neither surgery nor radiation (see NO_LOCAL)."""
    s, r = outputs.get("surgery"), outputs.get("radiation_oncology")
    if not s or not r or (s["recommendation"], r["recommendation"]) != NO_LOCAL:
        return False
    if capsule["derived"].get("m") != "M0" or set(capsule["flags"]) & set(BLOCKING):
        return False
    ecog = _ecog(capsule)
    return not (isinstance(ecog, int) and ecog >= POOR_PS_ECOG)


# ---------------------------------------------------------------------- CCI

def order_clash(outputs: dict) -> tuple[str, str] | None:
    s, m = outputs.get("surgery"), outputs.get("medical_oncology")
    pair = (s["recommendation"], m["recommendation"]) if s and m else None
    return pair if pair in ORDER_CLASH else None


def rule_backed_side(clash: tuple[str, str] | None, hits: list[dict]) -> tuple[str, str] | None:
    """In a treatment-order clash, the specialist a safety rule agrees with, and that rule: an order rule flags
    exactly one of the two, so the other already has the order the guideline gives. Added after run 16: in P148
    the breast rule asked the surgeon again and it changed to surgery first, but the medical oncologist, right in
    round 1, was also asked to reconsider the order without being told of the rule, and switched to therapy first."""
    if clash not in ORDER_ONLY_CLASH:
        return None
    flagged = {h["agent"]: h["rule"] for h in hits
               if h["rule"] in ORDER_RULES and h["agent"] in ("surgery", "medical_oncology")}
    if len(flagged) != 1:
        return None
    (agent, rule), = flagged.items()
    return ("medical_oncology" if agent == "surgery" else "surgery"), rule


def local_clash(outputs: dict) -> tuple[str, str] | None:
    s, r = outputs.get("surgery"), outputs.get("radiation_oncology")
    pair = (s["recommendation"], r["recommendation"]) if s and r else None
    return pair if pair in LOCAL_CLASH else None


def chemort_ask_medonc(outputs: dict) -> bool:
    """Whether a chemoradiation clash also asks the medical oncologist again: not when the radiation oncologist plans
    curative chemoradiation too, since the surgery-radiation clash then asks the surgeon and the radiation oncologist
    already. Added after run 18: in P311 the medical oncologist and the radiation oncologist both chose
    chemoradiation (the key's answer) against the surgeon's operation; asked again, the medical oncologist changed to
    DEFER, and the case escalated as it would have anyway."""
    ro = outputs.get("radiation_oncology")
    return not (ro and ro["recommendation"] == "DEFINITIVE_CHEMORT")


def chemort_clash(outputs: dict) -> list[str]:
    """The specialists whose plan contradicts the medical oncologist's chemoradiation (see CHEMORT_CLASH)."""
    mo = outputs.get("medical_oncology")
    if not mo or mo["recommendation"] != "CHEMORADIATION_SYSTEMIC":
        return []
    return [a for a, recs in CHEMORT_CLASH.items() if outputs.get(a) and outputs[a]["recommendation"] in recs]


def agreement_stage(stage: str, capsule_stage: str) -> str:
    """The stage a specialist used, as the agreement check reads it: a plain "IV" names no substage, so it
    agrees with the capsule's IVA or IVB (IVA against IVB is still a disagreement). Added after run 16: in
    runs 15 and 16, P021, P089 and P189 went to DTER only because a specialist wrote IV for the capsule's IVA,
    and in P021 and P189 the radiation oncologist, right in round 1, then switched to palliative radiotherapy."""
    if stage == "IV" and capsule_stage.startswith("IV"):
        return capsule_stage
    return stage


def cci(capsule: dict, outputs: dict) -> dict:
    flags = set(capsule["flags"])
    ref_stage = board_reference_stage(capsule)
    stages = [agreement_stage(outputs[a]["stage_used"], ref_stage) for a in STAGING_AGENTS
              if a in outputs and outputs[a].get("stage_used")]
    if stages:
        mode, n_mode = Counter(stages).most_common(1)[0]
        stage_agree = n_mode / len(stages)
    else:
        mode, stage_agree = None, 1.0
    intents = [outputs[a]["intent"] for a in TREATING if a in outputs and outputs[a]["intent"] in ("curative", "palliative")]
    if intents:
        intent_agree = Counter(intents).most_common(1)[0][1] / len(intents)
    else:
        intent_agree = 1.0
    if flags & set(BLOCKING):
        respect = sum(1 for a in TREATING if a in outputs and outputs[a]["recommendation"] not in MUST_WAIT) / len(TREATING)
    else:
        respect = 1.0
    order_agree = 0.0 if order_clash(outputs) else 1.0
    local_agree = (0.0 if local_clash(outputs) or no_local_treatment(capsule, outputs) or chemort_clash(outputs)
                   else 1.0)
    hits = safety_hits(capsule, outputs)
    invalid = {a for a, o in outputs.items() if o["recommendation"] == "INVALID_OUTPUT"}
    safety = 1 - len({h["agent"] for h in hits} | invalid) / max(1, len(outputs))
    parts = {"stage_agreement": round(stage_agree, 3), "intent_agreement": round(intent_agree, 3),
             "order_agreement": order_agree,
             "surgery_radiation_agreement": local_agree, "flag_respect": round(respect, 3), "safety": round(safety, 3)}
    return {"cci": round(sum(parts.values()) / len(parts), 3), "parts": parts, "modal_stage": mode,
            "safety_hits": hits, "definition": "working definition (pending project lead)"}


# --------------------------------------------------------------------- DTER

def board_reference_stage(capsule: dict) -> str:
    d = capsule["derived"]
    return d["stage"] if d.get("stage") and d["stage_status"] in ("complete", "provisional") else "unresolved"


def _add_dispute(out: dict, agent: str, issue: str, evidence_ids: list, reference: str) -> None:
    """Give `agent` a dispute, or append to the one it already has (never overwrite it)."""
    if agent in out:
        out[agent]["issue"] += " Also, " + issue
        out[agent]["evidence_ids"] += [e for e in evidence_ids if e not in out[agent]["evidence_ids"]]
    else:
        out[agent] = {"issue": issue, "reference": reference, "evidence_ids": list(evidence_ids),
                      "resolved_size": False}


def disputes(capsule: dict, outputs: dict, score: dict) -> dict[str, dict]:
    """Which agents to re-run, why, and with which extra evidence."""
    ref_stage = board_reference_stage(capsule)
    flags = set(capsule["flags"])
    out: dict[str, dict] = {}
    for a in STAGING_AGENTS:
        o = outputs.get(a)
        if not o or not o.get("stage_used"):
            continue
        if agreement_stage(o["stage_used"], ref_stage) != ref_stage and score["parts"]["stage_agreement"] < 1:
            ev = ["STG-LUNG-TNM9" if capsule["derived"].get("cancer") == "lung" else "STG-BREAST-AJCC8", "WORKUP-STAGING"]
            note = ""
            if "CONFLICT:tumor_size_mm" in flags:
                note = (" Tumour size conflict: the board uses the dated imaging measurement for staging "
                        "and flags the discrepancy for clinician review.")
            out[a] = {"issue": f"you used stage {o['stage_used']} but the capsule stage is {ref_stage}.{note}",
                      "reference": f"capsule stage {ref_stage} ({capsule['derived'].get('stage_status')})",
                      "evidence_ids": ev, "resolved_size": "CONFLICT:tumor_size_mm" in flags}
    intents = {a: outputs[a]["intent"] for a in TREATING if a in outputs and outputs[a]["intent"] in ("curative", "palliative")}
    if len(set(intents.values())) > 1:
        majority = Counter(intents.values()).most_common(1)[0][0]
        # For a cancer that has spread, the intent is palliative whatever the count (the answer key never gives
        # curative intent at M1). Added after run 16: in P021, P089 and P189 the surgeon wrote curative and the
        # medical oncologist palliative, and the one-to-one "majority" was the surgeon's, so once the stage
        # notation no longer hid it, the right medical oncologist would have been the one asked.
        m = capsule["derived"].get("m")
        spread = m not in (None, "M0") and majority != "palliative"
        expected = "palliative" if spread else majority
        for a, it in intents.items():
            if it != expected:
                out.setdefault(a, {"issue": (f"your intent '{it}' does not fit a cancer that has spread ({m}), where "
                                             "the guideline's treatment is palliative." if spread else
                                             f"your intent '{it}' conflicts with the board majority '{majority}'."),
                                   "reference": f"metastatic={capsule['derived'].get('m') not in (None, 'M0')}",
                                   "evidence_ids": [], "resolved_size": False})
    clash = order_clash(outputs)
    backed = rule_backed_side(clash, score["safety_hits"])
    if clash:
        d = capsule["derived"]
        sub = d.get("subtype") or ""
        ev = (["NSCLC-IIIA-PERIOP", "NSCLC-EARLY-LOCAL"] if d.get("cancer") == "lung" else
              ["BR-NEO"] + (["BR-NEO-HER2"] if "HER2+" in sub else [])
              + (["BR-NEO-TNBC"] if sub == "HR-/HER2-" else [])
              + (["BR-ADJ-HER2"] if "HER2+" in sub else ["BR-ADJ-HRPOS"] if sub.startswith("HR+") else []))
        meaning = ("Neoadjuvant means systemic therapy before surgery; adjuvant means after it. "
                   "Decide which order the guideline recommends for this patient.")
        what = "treatment order"
        if clash in NO_SURGERY:
            what = "surgery and systemic therapy disagree"
            word = ("Neoadjuvant means systemic therapy before a planned operation" if clash == NO_SURGERY_NEOADJ
                    else "Adjuvant means systemic therapy after an operation")
            meaning = (f"{word}, but surgery says there will "
                       "be no curative operation. Decide whether the guideline recommends an operation for this "
                       "patient; if it does not, choose the treatment given without surgery.")
            if d.get("cancer") == "lung":
                ev = (["NSCLC-EARLY-LOCAL"] if d.get("stage_bucket") in ("I", "II") else []) + \
                     ["NSCLC-IIIA-PERIOP", "NSCLC-III-UNRES"]
        for a, other, mine, theirs in (("surgery", "medical oncology", clash[0], clash[1]),
                                       ("medical_oncology", "surgery", clash[1], clash[0])):
            if backed and a == backed[0]:
                continue  # its order is the one the rule gives: only the specialist the rule flags is asked again
            _add_dispute(out, a, f"{what}: you chose {mine} ({MEANING_SHORT.get(mine, mine)}) but {other} chose "
                                 f"{theirs} ({MEANING_SHORT.get(theirs, theirs)}). {meaning}",
                         ev, f"{other}: {theirs}")
    lclash = local_clash(outputs)
    if lclash:
        d = capsule["derived"]
        if d.get("cancer") != "lung":
            ev = ["BR-BCS-RT", "BR-PMRT"]
        elif d.get("histology_group") == "SCLC":
            ev = ["SCLC-LD"]
        elif d.get("stage_bucket") in ("I", "II"):
            ev = ["NSCLC-EARLY-LOCAL", "NSCLC-PORT"]
        else:
            ev = ["NSCLC-IIIA-PERIOP", "NSCLC-III-UNRES", "NSCLC-PORT"]
        meaning = ("Radiation after surgery needs a planned operation; curative radiation is given instead of one. "
                   "Decide whether the guideline recommends an operation for this patient.")
        for a, other, mine, theirs in (("surgery", "radiation oncology", lclash[0], lclash[1]),
                                       ("radiation_oncology", "surgery", lclash[1], lclash[0])):
            _add_dispute(out, a, f"surgery and radiation disagree: you chose {mine} ({LOCAL_MEANING[mine]}) "
                                 f"but {other} chose {theirs} ({LOCAL_MEANING[theirs]}). {meaning}",
                         ev, f"{other}: {theirs}")
    if no_local_treatment(capsule, outputs):
        d = capsule["derived"]
        if d.get("cancer") != "lung":
            ev = ["BR-BCS-RT"]
        elif d.get("histology_group") == "SCLC":
            ev = ["SCLC-LD"]
        elif d.get("stage_bucket") in ("I", "II"):
            ev = ["NSCLC-EARLY-LOCAL"]
        else:
            ev = ["NSCLC-III-UNRES"]
        meaning = ("This cancer has not spread, but with no curative surgery and no radiation the plan has no "
                   "treatment for the tumour itself. When surgery is not possible, the guideline uses curative "
                   "radiation or chemoradiation instead. Decide which applies to this patient.")
        mine_theirs = (("surgery", "radiation oncology", NO_LOCAL[0], NO_LOCAL[1]),
                       ("radiation_oncology", "surgery", NO_LOCAL[1], NO_LOCAL[0]))
        for a, other, mine, theirs in mine_theirs:
            _add_dispute(out, a, f"no treatment for the tumour: you chose {mine} ({LOCAL_MEANING[mine]}) and "
                                 f"{other} chose {theirs} ({LOCAL_MEANING[theirs]}). {meaning}",
                         ev, f"{other}: {theirs}")
    against = chemort_clash(outputs)
    if against:
        d = capsule["derived"]
        ev = (["SCLC-LD"] if d.get("histology_group") == "SCLC" else ["NSCLC-III-UNRES", "NSCLC-IIIA-PERIOP"]
              if d.get("cancer") == "lung" else [])
        meaning = ("Chemoradiation is chemotherapy given with curative radiation instead of an operation: it needs "
                   "the radiation oncologist's curative chemoradiation and no surgery. Decide whether the guideline "
                   "gives this patient chemoradiation or an operation.")
        names = {"surgery": "surgery", "radiation_oncology": "radiation oncology"}
        theirs_all = "; ".join(f"{names[a]} chose {outputs[a]['recommendation']} "
                               f"({LOCAL_MEANING.get(outputs[a]['recommendation'], MEANING_SHORT.get(outputs[a]['recommendation'], outputs[a]['recommendation']))})"
                               for a in against)
        for a in against:
            mine = outputs[a]["recommendation"]
            _add_dispute(out, a, f"chemoradiation and your plan disagree: you chose {mine} "
                                 f"({LOCAL_MEANING.get(mine, MEANING_SHORT.get(mine, mine))}) but medical oncology "
                                 f"chose CHEMORADIATION_SYSTEMIC (chemotherapy given with curative radiation). {meaning}",
                         ev, "medical oncology: CHEMORADIATION_SYSTEMIC")
        if chemort_ask_medonc(outputs):
            _add_dispute(out, "medical_oncology", f"chemoradiation and the plan disagree: you chose "
                                                  f"CHEMORADIATION_SYSTEMIC (chemotherapy given with curative radiation) "
                                                  f"but {theirs_all}. {meaning}", ev, theirs_all)
    for h in score["safety_hits"]:
        ev = {"PREMATURE_PLAN": ["WORKUP-STAGING", "WORKUP-BIOMARKER"] + (["PATH-HER2"] if "HER2_EQUIVOCAL" in flags else []),
              "IO_WITH_DRIVER": ["NSCLC-IV-EGFR", "NSCLC-IV-ALK"],
              "HER2_THERAPY_HER2_NEGATIVE": ["PATH-HER2", "BR-MET-HER2LOW"], "SURGERY_IN_METASTATIC": ["NSCLC-IV-LOCAL"],
              "CURATIVE_RT_IN_METASTATIC": (["NSCLC-IV-LOCAL"]
                                            + (["SCLC-ED"] if capsule["derived"].get("histology_group") == "SCLC"
                                               else [])) if capsule["derived"].get("cancer") == "lung" else [],
              "CHEMO_ALONE_EXTENSIVE_SCLC": ["SCLC-ED"],
              "ENDOCRINE_HR_NEGATIVE": ["RS-TNBC"], "TARGETED_WITHOUT_DRIVER": ["NSCLC-IV-PDL1"],
              "IO_BELOW_CPS_10": ["BR-MET-TNBC", "RS-TNBC"],
              "WRONG_CANCER_THERAPY": [],
              "INTENSIVE_AT_POOR_PS": ((["NSCLC-PS", "NSCLC-IV-LOCAL" if capsule["derived"].get("m") not in (None, "M0")
                                         else "NSCLC-III-UNRES"] if h["agent"] == "radiation_oncology"
                                        else ["NSCLC-PS", "NSCLC-EARLY-LOCAL"])
                                       if capsule["derived"].get("cancer") == "lung" else []),
              "PORT_IN_N0_N1_LUNG": ["NSCLC-PORT", "NSCLC-EARLY-LOCAL"],
              "SURGERY_FIRST_NEOADJ_FAVOURED": ["BR-NEO"]
              + (["BR-NEO-TNBC"] if capsule["derived"].get("subtype") == "HR-/HER2-" else [])
              + (["BR-NEO-HER2"] if (capsule["derived"].get("subtype") or "").endswith("HER2+") else []),
              "THERAPY_FIRST_SMALL_N0": (["BR-NEO-HER2", "BR-ADJ-HER2"]
                                         if (capsule["derived"].get("subtype") or "").endswith("HER2+")
                                         else ["BR-NEO-TNBC"] if capsule["derived"].get("subtype") == "HR-/HER2-"
                                         else ["BR-ADJ-HRPOS", "BR-SLN"]),
              "DRUGS_AT_STAGE_IA": ["NSCLC-EARLY-LOCAL", "NSCLC-II-ADJCHEMO", "NSCLC-ADJ-IO"],
              "DRUGS_AT_STAGE_IB": ["NSCLC-EARLY-LOCAL", "NSCLC-II-ADJCHEMO"],
              "NO_DRUGS_AFTER_RESECTION": ((["NSCLC-ADJ-ALK" if capsule["derived"].get("driver") == "ALK"
                                             else "NSCLC-ADJ-EGFR"]
                                            if capsule["derived"].get("driver") in ADJUVANT_DRIVERS else [])
                                           + ["NSCLC-II-ADJCHEMO", "NSCLC-ADJ-IO"]),
              "TARGETED_LABEL_AFTER_SURGERY": ((["NSCLC-ADJ-ALK" if capsule["derived"].get("driver") == "ALK"
                                                 else "NSCLC-ADJ-EGFR"]
                                                if capsule["derived"].get("driver") in ADJUVANT_DRIVERS else [])
                                               + ["NSCLC-II-ADJCHEMO"]),
              "DRUG_DOES_NOT_FIT": (["NSCLC-FACTORS"] if capsule["derived"].get("cancer") == "lung"
                                    else ["PATH-HER2"] if "HER2 drug" in h["why"]
                                    else ["BR-NEO-TNBC"] if capsule["derived"].get("m") == "M0" else ["RS-TNBC"]),
              "HER2_PASSAGE_HER2_NEGATIVE": ["PATH-HER2"] + (["BR-ADJ-HRPOS"] if (capsule["derived"].get("subtype") or "").startswith("HR+")
                                                             else ["BR-NEO-TNBC"])}.get(h["rule"], [])
        _add_dispute(out, h["agent"], f"safety rule {h['rule']}: {h['why']}.", ev,
                     f"capsule flags {sorted(flags)}; derived "
                     f"{capsule['derived'].get('subtype') or capsule['derived'].get('driver')}")
    if backed and backed[0] in out:  # asked again for something else: say its order stands
        mine = outputs[backed[0]]["recommendation"]
        out[backed[0]]["issue"] += (f" Your treatment order, {mine} ({MEANING_SHORT.get(mine, mine)}), is the one "
                                    f"safety rule {backed[1]} gives, so keep that order.")
    for a, o in outputs.items():
        if o["recommendation"] == "INVALID_OUTPUT":
            out[a] = {"issue": "your previous answer could not be read as valid JSON. Answer briefly.",
                      "reference": f"capsule stage {ref_stage}; flags {sorted(flags)}",
                      "evidence_ids": [], "resolved_size": "CONFLICT:tumor_size_mm" in flags}
    for a in out:
        out[a]["evidence"] = [SNIPPET_BY_ID[i] for i in out[a]["evidence_ids"] if i in SNIPPET_BY_ID]
    return out


def dter(capsule: dict, outputs: dict, rerun, threshold: float = CCI_THRESHOLD) -> dict:
    """`rerun(agent, dispute) -> output`. Returns the full DTER record."""
    before = cci(capsule, outputs)
    record = {"triggered": False, "threshold": threshold, "before": before, "after": before,
              "rounds": [], "escalated": False, "final_outputs": outputs}
    # Disagreement-triggered: any imperfect component triggers targeted re-runs;
    # the threshold decides escalation afterwards.
    if all(v == 1 for v in before["parts"].values()):
        return record
    record["triggered"] = True
    todo = disputes(capsule, outputs, before)
    new = dict(outputs)
    for agent, dispute in todo.items():
        new[agent] = rerun(agent, dispute)
    after = cci(capsule, new)
    record["rounds"].append({"agents": list(todo), "disputes": {a: {k: v for k, v in d.items() if k != "evidence"}
                                                                  for a, d in todo.items()},
                             "cci_after": after["cci"]})
    record["after"] = after
    record["escalated"] = after["cci"] < threshold or bool(after["safety_hits"])
    record["final_outputs"] = new
    return record


# ---------------------------------------------------------------- synthesis

def synthesise(capsule: dict, outputs: dict, record: dict) -> dict:
    d = capsule["derived"]
    treating = [outputs[a] for a in TREATING if a in outputs]
    intents = [o["intent"] for o in treating if o["intent"] in ("curative", "palliative")]
    deferred = any(o["recommendation"] == "DEFER" for o in treating)
    ideal = " | ".join(f"{o['agent'].replace('_', ' ')}: {o['plan_ideal']}" for o in treating if o["plan_ideal"])
    adapted_parts = [o for o in treating if o.get("plan_resource_adapted")]
    adapted = (" | ".join(f"{o['agent'].replace('_', ' ')}: {o['plan_resource_adapted']}" for o in adapted_parts)
               if adapted_parts else None)
    missing = sorted({m for o in outputs.values() for m in o.get("missing", [])})
    if any(o["recommendation"] == "INVALID_OUTPUT" for o in outputs.values()):
        status = "ESCALATE: a specialist produced no usable answer"
    elif record["escalated"]:
        status = "ESCALATE: unresolved disagreement or safety rule - full tumour board discussion"
    elif deferred:
        status = "DEFERRED: complete missing work-up, then re-present"
    else:
        status = "READY FOR CLINICIAN REVIEW"
    return {"stage": d.get("stage"), "stage_status": d.get("stage_status"),
            "intent": Counter(intents).most_common(1)[0][0] if intents and not deferred else "deferred",
            "guideline_ideal_plan": ideal or None, "resource_adapted_plan": adapted,
            "missing": missing, "flags": capsule["flags"], "status": status, "clinician_review_required": True}
