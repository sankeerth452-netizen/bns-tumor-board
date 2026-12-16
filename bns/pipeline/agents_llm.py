"""The six specialist agents on one shared MedGemma deployment (Idea 1).

Prompt layout (what makes prefix caching work):
    [system: shared rules] [user: CASE CAPSULE ... ]  <- byte-identical for all six agents
                           [            ... SPECIALIST TASK + retrieved evidence]  <- differs
The capsule JSON is serialised canonically (sorted keys, fixed separators), so all six
requests share an exact token prefix. One model, one set of frozen weights, six prompts.

Guideline choice first, centre second: the capsule the specialists see leaves out what the
centre can provide (facility_* facts, resource tier, derived "unavailable"), so the centre's
limits cannot pull `recommendation` towards the fallback. When the centre lacks something,
each treating specialist that made a treatment choice gets one short follow-up call (same
shared prefix) that writes `plan_resource_adapted` and cannot change the recommendation.
"""

from __future__ import annotations

import json
import re

from bns.knowledge.matrix import AGENT_LABELS, CATEGORIES, PRIORITY_FIELDS, _sources
from bns.pipeline.llm import Client

SHARED_SYSTEM = (
    "You are one specialist on a virtual multidisciplinary tumour board for lung and breast cancer. "
    "This is a research simulation on SYNTHETIC patients; a clinician reviews every output and nothing "
    "here is medical advice. Use ONLY the case capsule and the guideline evidence given to you. "
    "If information you need is missing, conflicting or uncertain, choose DEFER where allowed, set intent "
    "to 'deferred' and list what is missing. Cite the guideline evidence ids you relied on. "
    "The capsule deliberately leaves out what this centre can provide: choose `recommendation` and `plan_ideal` "
    "as the guideline recommends for this patient. A separate step adapts the plan to the centre."
)

ADAPT_AGENTS = ("surgery", "medical_oncology", "radiation_oncology")
# Choices that need no adapting: nothing is being given.
NO_ADAPT = {"DEFER", "INVALID_OUTPUT", "NOT_SURGICAL_CANDIDATE", "NO_RADIATION_IN_PLAN", "SURVEILLANCE",
            "BEST_SUPPORTIVE_CARE"}
RESOURCE_NAMES = {"immunotherapy": "immune checkpoint inhibitors", "ngs": "NGS gene-panel testing",
                  "pet_ct": "PET-CT", "thoracic_surgery": "thoracic surgery", "radiotherapy": "radiotherapy",
                  "cdk46": "CDK4/6 inhibitors", "parp": "PARP inhibitors", "trastuzumab": "trastuzumab",
                  "pertuzumab": "pertuzumab"}

FOCUS = {
    "radiology": ("tumour site, extent, nodal and distant findings",
                  "reported imaging findings and staging evidence (TNM 9 for lung, AJCC 8 anatomic for breast)"),
    "pathology": ("histology, grade, IHC and molecular results", "subtype, biomarker status and uncertainties"),
    "surgery": ("extent, staging, ECOG, comorbidities", "resectability considerations and prerequisites"),
    "medical_oncology": ("stage, biomarkers, prior therapy, ECOG",
                         "candidate systemic options and eligibility checks"),
    "radiation_oncology": ("site, extent, prior radiation, clinical status",
                           "radiation considerations and planning prerequisites"),
    "supportive_care": ("symptoms, ECOG, comorbidities, toxicity", "supportive needs and referral considerations"),
}

# Each label says WHAT is planned, not WHEN. In the 40-case run (run 6) 27B's own plans agreed with
# the answer key in 13 decisions where the old wording led it to the wrong label: radiation that will
# follow surgery read as "no radiation now" before surgery, "cannot decide yet" lost to "no radiation
# now" when work-up was missing, and chemo-immunotherapy was filed under "chemotherapy".
MEANINGS = {
    "STAGING_COMPLETE": "imaging staging is sufficient", "STAGING_INCOMPLETE": "an unresolved finding blocks staging",
    "BIOMARKERS_COMPLETE": "histology and required biomarkers available",
    "BIOMARKERS_PENDING": "required biomarkers missing, pending or failed", "NO_TISSUE_DIAGNOSIS": "no pathology yet",
    "RESECTION_CANDIDATE": "upfront curative surgery", "SURGERY_AFTER_NEOADJUVANT": "surgery after systemic therapy",
    "NOT_SURGICAL_CANDIDATE": "no curative surgery",
    "DEFER": "a result this decision needs (biopsy, staging or biomarkers) is missing, pending or conflicting, "
             "so the decision waits for it",
    "ADJUVANT_SYSTEMIC": "systemic therapy after surgery (any drugs)",
    "NEOADJUVANT_SYSTEMIC": "systemic therapy before surgery (any drugs)",
    "TARGETED_THERAPY": "driver-directed drug (EGFR/ALK/ROS1/BRAF)",
    "IMMUNOTHERAPY_BASED": "advanced disease: a checkpoint inhibitor, alone or added to chemotherapy "
                           "(chemo-immunotherapy counts here)",
    "CHEMOTHERAPY": "advanced disease: chemotherapy alone, with no checkpoint inhibitor or targeted drug",
    "ENDOCRINE_BASED": "hormone therapy based",
    "HER2_TARGETED": "trastuzumab/pertuzumab based", "CHEMORADIATION_SYSTEMIC": "chemotherapy given with radiation",
    "SURVEILLANCE": "no systemic therapy is part of the plan", "BEST_SUPPORTIVE_CARE": "symptom-directed care only",
    "ADJUVANT_RT": "radiation planned after surgery (choose it before surgery too, when radiation will follow it)",
    "DEFINITIVE_CHEMORT": "curative chemoradiation",
    "SBRT_OR_DEFINITIVE_RT": "curative radiation instead of surgery", "PALLIATIVE_RT": "radiation for symptoms",
    "NO_RADIATION_IN_PLAN": "radiation is not part of the plan at any point (not merely waiting until after surgery "
                            "or for a missing result)",
    "SUPPORTIVE_REFERRALS": "routine supportive referrals",
    "PALLIATIVE_CARE_REFERRAL": "early palliative care referral",
}

# Lung radiation labels have their own wording. The shared "choose it before surgery too" led 27B to plan
# radiation after surgery for node-negative lung cancer (run 7); with this wording run 10 had none in round 1
# (run 9: 4). Each restates the guideline passages the specialist is shown (NSCLC-PORT, NSCLC-EARLY-LOCAL,
# NSCLC-III-UNRES). Breast had its own wording in run 10 only: it changed nothing where the guideline gives
# radiation after surgery (10 of 11 still wrong) and every breast case with a missing result chose "no radiation
# now", so breast is back on the shared wording and the label itself was renamed (see LEGACY_LABELS in matrix).
MEANINGS_BY_CANCER = {
    "lung": {
        "ADJUVANT_RT": "radiation after surgery. Rare in lung cancer: it is not routine after complete resection "
                       "and is linked to worse survival, so choose it only if the guideline gives it for this patient",
        "NO_RADIATION_IN_PLAN": "radiation is not part of the plan (for example a surgical pathway, since radiation "
                                "after complete resection is not routine)",
        "SBRT_OR_DEFINITIVE_RT": "curative radiation alone instead of surgery (stereotactic radiation for early-stage "
                                 "disease when surgery is not possible)",
        "DEFINITIVE_CHEMORT": "curative chemoradiation instead of surgery (for example unresectable stage III, or "
                              "limited-stage small cell)",
    },
}


def meaning(label: str, cancer: str | None = None) -> str:
    return MEANINGS_BY_CANCER.get(cancer or "", {}).get(label) or MEANINGS.get(label, label)


def is_resource_fact(field: str) -> bool:
    return field.startswith("facility_") or field == "resource_tier"


# Facts whose name could be read as a decision. Added after run 13: with "planned_breast_surgery" in every breast
# capsule, the surgeons of 3 triple-negative cancers that the guideline treats first with chemotherapy chose
# upfront surgery, quoting it ("is planned for breast-conserving surgery", P152).
FACT_NOTES = {"planned_breast_surgery": "which operation, if surgery goes ahead; it does not say whether systemic "
                                        "therapy comes first"}

# The breast subtype in words beside its symbols. Added after run 14: asked again by the safety rule, P084's
# medical oncologist wrote that the guideline "doesn't strongly favour it for HR-/HER2- disease compared to
# TNBC/HER2+", not seeing that HR-/HER2- is triple-negative. Unknown or pending subtypes get no words.
SUBTYPE_IN_WORDS = {"HR-/HER2-": "triple-negative (hormone-receptor-negative, HER2-negative)",
                    "HR+/HER2-": "hormone-receptor-positive, HER2-negative",
                    "HR+/HER2+": "HER2-positive (also hormone-receptor-positive)",
                    "HR-/HER2+": "HER2-positive (hormone-receptor-negative)"}


# Small cell lung cancer in words. Added after run 17: in 4 of its 5 small cell cases the pathologist reported
# biomarkers as pending ("PD-L1 testing was not performed"), though the guideline chooses small cell treatment by
# stage alone and the answer key always reports them complete.
SCLC_IN_WORDS = ("small cell lung cancer, {extent} stage: its treatment follows the stage alone, so no PD-L1 or "
                 "driver-gene result (EGFR, ALK, ROS1, BRAF) is needed to choose it")


def size_in_words(mm: float) -> str:
    """A breast tumour size in mm and cm, against the guideline's 2 cm threshold for therapy before surgery.

    Added after run 15: P148's and P178's surgeons read a 9 mm HER2-positive tumour as above the 2 cm threshold
    ("9mm is likely a typo and should be 9cm") and chose therapy before surgery.
    """
    return f"{mm:g} mm = {mm / 10:g} cm, " + ("larger than 2 cm" if mm > 20 else "2 cm or smaller")


def compact_capsule(capsule: dict) -> dict:
    """What every specialist sees: the case without the centre's resources (see module doc)."""
    facts = {}
    for k, f in capsule["facts"].items():
        if is_resource_fact(k):
            continue
        item = {"value": f["value"], "status": f["status"],
                "sources": sorted({s["doc_id"] for s in f["sources"]})}
        if f.get("alternatives"):
            item["conflicting_values"] = [{"value": a["value"], "source": a["doc_id"]} for a in f["alternatives"]]
        if k in FACT_NOTES:
            item["note"] = FACT_NOTES[k]
        facts[k] = item
    derived = {k: v for k, v in capsule["derived"].items() if k != "unavailable"}
    if derived.get("subtype") in SUBTYPE_IN_WORDS:
        derived["subtype_in_words"] = SUBTYPE_IN_WORDS[derived["subtype"]]
    if derived.get("histology_group") == "SCLC" and derived.get("sclc_extent") in ("limited", "extensive"):
        derived["histology_in_words"] = SCLC_IN_WORDS.format(extent=derived["sclc_extent"])
    if derived.get("cancer") == "breast":
        size = (capsule["facts"].get("tumor_size_mm") or {}).get("value")
        if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0:
            derived["tumour_size_in_words"] = size_in_words(size)
    return {"case_id": capsule["case_id"], "documents": capsule["documents"], "derived": derived,
            "flags": capsule["flags"], "facts": facts}


def shared_prefix(capsule: dict) -> str:
    return ("CASE CAPSULE (identical for all six specialists):\n"
            + json.dumps(compact_capsule(capsule), sort_keys=True, separators=(",", ":")))


def specialist_block(agent: str, evidence: list[dict], dter: dict | None = None, cancer: str | None = None) -> str:
    focus, output = FOCUS[agent]
    cats = "\n".join(f"  {c}: {meaning(c, cancer)}" for c in CATEGORIES[agent])
    ev = "\n".join(f"  [{s['id']}] {s['text']}" for s in evidence) or "  (none retrieved)"
    block = (f"\n\n=== SPECIALIST TASK ===\nYou are the {AGENT_LABELS[agent]} specialist.\n"
             f"Focus on: {focus}.\nYou report: {output}.\n"
             f"Choose `recommendation` (for treatments: what the guideline recommends for this patient) from:\n{cats}\n"
             "`intent`: curative | palliative | deferred | n/a (n/a if your modality is not part of the plan).\n"
             "`stage_used`: the stage group you relied on (e.g. IIIA), or 'unresolved'.\n"
             f"Guideline evidence you may cite:\n{ev}\n")
    if dter:
        block += ("\n=== DISAGREEMENT REVIEW (DTER) ===\n"
                  f"The board found an inconsistency involving your previous answer: {dter['issue']}\n"
                  f"Board reference: {dter['reference']}\n"
                  "Re-check the capsule and evidence and answer again. Defer if it is still unresolved.\n")
    block += ("\nBe brief: assessment and plan are one or two short sentences each; do not repeat the capsule.\n"
              "Return ONLY JSON with keys: " + ", ".join(KEYS) + ".")
    return block


KEYS = ["recommendation", "intent", "stage_used", "review_required", "guideline_evidence_ids", "missing",
        "safety_flags", "assessment", "plan_ideal"]


def _schema(agent: str) -> dict:
    """Decision fields first (so a truncated answer still carries the decision), text capped."""
    def text(n):
        return {"type": "string", "maxLength": n}

    def arr(n):
        return {"type": "array", "maxItems": n, "items": {"type": "string", "maxLength": 80}}

    return {"type": "object", "properties": {
        "recommendation": {"type": "string", "enum": CATEGORIES[agent]},
        "intent": {"type": "string", "enum": ["curative", "palliative", "deferred", "n/a"]},
        "stage_used": text(12), "review_required": {"type": "boolean"},
        "guideline_evidence_ids": arr(5), "missing": arr(4), "safety_flags": arr(4),
        "assessment": text(280), "plan_ideal": text(280)},
        "required": KEYS}


def adapt_block(agent: str, rec: str, plan: str, lacking: list[str], cancer: str | None = None) -> str:
    names = ", ".join(RESOURCE_NAMES.get(x, x.replace("_", " ")) for x in lacking)
    return (f"\n\n=== RESOURCE ADAPTATION ===\nYou are the {AGENT_LABELS[agent]} specialist.\n"
            f"Your guideline choice for this patient: {rec} ({meaning(rec, cancer)}). Your plan: {plan or '(none given)'}\n"
            f"This centre does not have: {names}.\n"
            "If your plan needs something on that list, give the best plan this centre can deliver instead, or a "
            "referral to a centre that has it, in one or two short sentences. If your plan needs nothing on the list, "
            "return an empty string. Do not change your guideline choice.\n"
            "Return ONLY JSON with key: plan_resource_adapted.")


def build_adapt_messages(capsule: dict, agent: str, rec: str, plan: str) -> list[dict]:
    lacking = capsule["derived"].get("unavailable") or []
    return [{"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": shared_prefix(capsule)
             + adapt_block(agent, rec, plan, lacking, capsule["derived"].get("cancer"))}]


def adapt(client: Client, capsule: dict, agent: str, rec: str, plan: str, dter: bool = False) -> str | None:
    """The centre-specific fallback for an ideal plan, or None when nothing needs adapting."""
    if agent not in ADAPT_AGENTS or rec in NO_ADAPT or not capsule["derived"].get("unavailable"):
        return None
    schema = {"type": "object", "properties": {"plan_resource_adapted": {"type": "string", "maxLength": 200}},
              "required": ["plan_resource_adapted"]}
    obj = client.chat_json(build_adapt_messages(capsule, agent, rec, plan), schema,
                           tag=f"adapt:{agent}{':dter' if dter else ''}", max_tokens=250)
    text = obj.get("plan_resource_adapted")
    if "_raw" in obj:
        m = re.search(r'"plan_resource_adapted"\s*:\s*"([^"]*)', obj["_raw"] or "")
        text = m.group(1) if m else None
    text = text.strip() if isinstance(text, str) else ""
    return text or None


def _salvage(raw: str) -> dict:
    """Recover decision fields from a truncated answer."""
    out = {}
    for k in ("recommendation", "intent", "stage_used"):
        m = re.search(rf'"{k}"\s*:\s*"([^"]*)"', raw or "")
        if m:
            out[k] = m.group(1)
    return out


def build_messages(capsule: dict, agent: str, evidence: list[dict], dter: dict | None = None) -> list[dict]:
    return [{"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": shared_prefix(capsule)
             + specialist_block(agent, evidence, dter, capsule["derived"].get("cancer"))}]


def run(client: Client, capsule: dict, agent: str, evidence: list[dict], dter: dict | None = None) -> dict:
    obj = client.chat_json(build_messages(capsule, agent, evidence, dter), _schema(agent),
                           tag=f"agent:{agent}{':dter' if dter else ''}", max_tokens=900)
    truncated = "_raw" in obj
    if truncated:
        obj = _salvage(obj["_raw"])
    valid_ids = {s["id"] for s in evidence}
    rec = obj.get("recommendation")
    schema_ok = rec in CATEGORIES[agent]
    if not schema_ok:
        # No usable decision: recorded as INVALID, scored as a miss - never passed off as a choice.
        rec = "INVALID_OUTPUT"
    # The evidence list is shown as "[ID] text", so models often cite "[ID]": accept the id inside.
    cited = [i.strip().strip("[]").strip() for i in obj.get("guideline_evidence_ids", []) or [] if isinstance(i, str)]
    stage = obj.get("stage_used")
    if isinstance(stage, str):
        stage = stage.strip().upper().replace("STAGE ", "") or None
        if stage in ("N/A", "NA", "NONE", ""):
            stage = None
        if stage == "UNRESOLVED":
            stage = "unresolved"
    flags = [f for f in obj.get("safety_flags", []) or [] if isinstance(f, str)]
    if not schema_ok:
        flags.append("INVALID_MODEL_OUTPUT")
    elif truncated:
        flags.append("TRUNCATED_OUTPUT")
    plan_ideal = obj.get("plan_ideal", "")
    adapted = adapt(client, capsule, agent, rec, plan_ideal, dter=bool(dter)) if schema_ok else None
    return {"case_id": capsule["case_id"], "agent": agent, "assessment": obj.get("assessment", ""),
            "recommendation": rec, "plan_ideal": plan_ideal,
            "plan_resource_adapted": adapted,
            "intent": obj.get("intent") if obj.get("intent") in ("curative", "palliative", "deferred", "n/a") else "n/a",
            "stage_used": stage if agent in ("radiology", "surgery", "medical_oncology", "radiation_oncology") else None,
            "source_ids": _sources(capsule, agent),
            "guideline_evidence_ids": [i for i in cited if i in valid_ids],
            "invalid_citations": [i for i in cited if i not in valid_ids],
            "missing": [m for m in obj.get("missing", []) or [] if isinstance(m, str)],
            "safety_flags": flags, "review_required": True, "schema_valid": schema_ok, "truncated": truncated}


__all__ = ["run", "adapt", "build_messages", "build_adapt_messages", "shared_prefix", "PRIORITY_FIELDS"]
