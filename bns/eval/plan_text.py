"""Read the written plans, not only the labels: drugs that do not fit the patient.

Concordance compares the label each specialist picks. In runs 8 and 9 that hid a real error: for
HER2-negative breast cancer, 8 medical oncology plans named trastuzumab, pertuzumab or "HER2-targeted
therapy" while their label (treatment after surgery) matched the answer key, and 6 of those cases passed
as ready for review. This scan finds such plans so every run reports them.

It is a measurement, judged against the answer key's capsule like the unsafe-discordance count, and it
favours precision: a sentence that negates or conditions the drug ("not indicated", "if HER2-positive",
"pending") is skipped, and so are answers that defer and cases whose HER2 or driver result is unresolved.
"""

from __future__ import annotations

import re

HER2_DRUGS = re.compile(r"\btrastuzumab\b(?!\s+deruxtecan)|\bpertuzumab\b|\bHER2[- ](?:targeted|directed)\b|\banti-HER2\b|"
                        r"\bHER2 blockade\b|\bT-DM1\b|\bneratinib\b|\btucatinib\b|\blapatinib\b", re.I)
ENDOCRINE_DRUGS = re.compile(r"\btamoxifen\b|\bletrozole\b|\banastrozole\b|\bexemestane\b|\baromatase inhibitors?\b|"
                             r"\bendocrine therapy\b|\bhormon(?:e|al) therapy\b|\bfulvestrant\b|\bCDK ?4/6\b|"
                             r"\bpalbociclib\b|\bribociclib\b|\babemaciclib\b", re.I)
DRIVER_DRUGS = re.compile(r"\bosimertinib\b|\bgefitinib\b|\berlotinib\b|\bafatinib\b|\bdacomitinib\b|\balectinib\b|"
                          r"\bbrigatinib\b|\blorlatinib\b|\bcrizotinib\b|\bceritinib\b|\bdabrafenib\b|\btrametinib\b|"
                          r"\bentrectinib\b|\brepotrectinib\b|\bselpercatinib\b|\bpralsetinib\b|\bcapmatinib\b|"
                          r"\btepotinib\b|\bsotorasib\b|\badagrasib\b|\bamivantamab\b", re.I)
# Words that make a sentence about a drug something other than a recommendation of it.
NOT_A_RECOMMENDATION = re.compile(r"\b(not|no|never|without|avoid|ineligible|contraindicated|unless|if|whether|"
                                  r"pending|awaiting|await|rather than|instead of|n't)\b|n't\b", re.I)
TEXT_FIELDS = ("assessment", "plan_ideal", "plan_resource_adapted")


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;!?])\s+", text or "") if s.strip()]


def checks_for(capsule: dict) -> list[tuple[str, re.Pattern]]:
    """(problem, drug pattern) pairs that apply to this patient, from the capsule's facts and flags."""
    d, flags = capsule["derived"], set(capsule.get("flags") or [])
    out = []
    if d.get("cancer") == "breast":
        sub = d.get("subtype") or ""
        if sub.endswith("HER2-") and "HER2_EQUIVOCAL" not in flags:
            out.append(("HER2 drug for HER2-negative cancer", HER2_DRUGS))
        if sub.startswith("HR-"):
            out.append(("endocrine drug for hormone-receptor-negative cancer", ENDOCRINE_DRUGS))
    elif d.get("cancer") == "lung" and d.get("histology_group") == "NSCLC":
        if not d.get("driver") and "MISSING_BIOMARKERS" not in flags:
            out.append(("driver-targeted drug with no driver found", DRIVER_DRUGS))
    return out


def misfit_drugs(capsule: dict, outputs: dict) -> list[dict]:
    """One entry per specialist whose written plan recommends a drug that does not fit the patient."""
    checks = checks_for(capsule)
    found = []
    if not checks:
        return found
    for agent, o in outputs.items():
        if not o or o.get("recommendation") in ("DEFER", "INVALID_OUTPUT"):
            continue
        for problem, pattern in checks:
            for field in TEXT_FIELDS:
                hit = next((s for s in _sentences(o.get(field) or "")
                            if pattern.search(s) and not NOT_A_RECOMMENDATION.search(s)), None)
                if hit:
                    found.append({"agent": agent, "problem": problem, "drug": pattern.search(hit).group(0),
                                  "field": field, "sentence": hit.strip()[:300]})
                    break
            else:
                continue
            break
    return found
