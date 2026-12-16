"""Guideline retrieval: small BM25 over the snippet library, filtered by cancer and agent.

Deterministic and dependency-free so results are reproducible; the snippet ids returned
are what agents may cite in `guideline_evidence_ids`.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from bns.knowledge.guidelines import SNIPPETS

_TOK = re.compile(r"[a-z0-9+]+")


def _tokens(s: str) -> list[str]:
    return _TOK.findall(s.lower())


_DOCS = [(_tokens(s["text"] + " " + s["section"] + " " + s["id"].replace("-", " ")), s) for s in SNIPPETS]
_DF = Counter(t for toks, _ in _DOCS for t in set(toks))
_AVG = sum(len(t) for t, _ in _DOCS) / len(_DOCS)


def _bm25(query: list[str], toks: list[str], k1=1.4, b=0.75) -> float:
    tf = Counter(toks)
    n = len(_DOCS)
    score = 0.0
    for q in set(query):
        if q not in tf:
            continue
        idf = math.log(1 + (n - _DF[q] + 0.5) / (_DF[q] + 0.5))
        score += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(toks) / _AVG))
    return score


# Guideline text spells out what the capsule abbreviates, so the query does too.
SUBTYPE_WORDS = {"HR+": "hr positive hormone receptor endocrine", "HR-": "hr negative",
                 "HER2+": "her2 positive trastuzumab pertuzumab", "HER2-": "her2 negative"}
FLAG_WORDS = {"INCOMPLETE_STAGING": "staging incomplete indeterminate",
              "MISSING_BIOMARKERS": "required biomarker results pending insufficient genomic molecular testing deferred "
                                    "before starting systemic therapy",
              "HER2_EQUIVOCAL": "her2 ihc 2+ equivocal reflex in situ hybridisation required biomarker results "
                                "pending deferred",
              "MISSING_PATHOLOGY": "biopsy tissue biomarker pending deferred",
              "POOR_PERFORMANCE_STATUS": "poor performance status systemic therapy less certain"}


def query_for(capsule: dict, agent: str) -> str:
    """Search words built only from what every specialist already sees in the capsule: never from the
    answer key, and never from the centre's resources (the guideline choice is made without them)."""
    d, flags = capsule["derived"], set(capsule["flags"])
    bucket, cancer = d.get("stage_bucket"), d.get("cancer")
    parts = [agent.replace("_", " "), cancer or "", f"stage {bucket or ''}",
             d.get("histology_group") or "", d.get("subtype") or "", d.get("driver") or "",
             d.get("sclc_extent") or ""]
    sub = d.get("subtype") or ""
    if sub == "HR-/HER2-":
        parts.append("triple negative")
    else:
        parts += [w for k, w in SUBTYPE_WORDS.items() if k in sub]
    if cancer == "lung" and d.get("histology_group") == "NSCLC" and bucket == "IV":
        if d.get("driver"):
            parts.append(f"{d['driver'].split()[0].lower()} targeted tyrosine kinase inhibitors")
        elif "MISSING_BIOMARKERS" not in flags:
            parts.append("without a targetable driver pd l1 immune checkpoint inhibitors chemotherapy")
    if bucket == "IV":
        parts.append("metastatic stage iv local therapies")
    elif cancer == "breast" and bucket in ("I", "II", "III"):
        larger = d.get("t") not in (None, "T0", "Tis", "T1", "T1mi", "T1a", "T1b", "T1c")
        nodal = d.get("n") not in (None, "N0")
        parts.append("operable surgery postoperative adjuvant"
                     + (" preoperative neoadjuvant larger than 2 cm node positive" if larger or nodal else ""))
    elif bucket in ("I", "II"):
        parts.append("early stage resection surgical adjuvant")
    elif bucket == "III":
        parts.append("unresectable resectable chemoradiation neoadjuvant")
    parts += [FLAG_WORDS.get(f, "") for f in sorted(flags)]
    return " ".join(parts)


# Breast passages written for one subtype only, kept from patients of another subtype, as small cell and
# non-small cell lung passages are kept apart. Added after runs 8 and 9: with "HER2" in every breast query,
# HER2-negative patients were handed both HER2-positive passages, often near the top, and in 8 of 19
# HER2-negative cases with a systemic plan the medical oncologist wrote HER2 drugs into it, citing one.
# Each value is what the patient's subtype must contain: "HER2+"/"HER2-" anywhere, "HR+" at the start,
# or the full subtype. BR-MET-HRPOS is filtered for the medical oncologist only, because surgeons and
# radiation oncologists cite it for local therapy in metastatic disease of any subtype.
SUBTYPE_ONLY = {"BR-NEO-HER2": "HER2+", "BR-ADJ-HER2": "HER2+", "RS-HER2POS": "HER2+",
                "BR-MET-HER2LOW": "HER2-",
                "BR-NEO-TNBC": "HR-/HER2-", "BR-MET-TNBC": "HR-/HER2-", "RS-TNBC": "HR-/HER2-",
                "BR-ADJ-HRPOS": "HR+", "BR-ADJ-CDK46": "HR+/HER2-", "RS-HRPOS": "HR+/HER2-",
                "BR-MET-HRPOS": "HR+"}
SUBTYPE_ONLY_MED_ONC = {"BR-MET-HRPOS"}
KNOWN_SUBTYPES = ("HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "HR-/HER2-")


def _subtype_parts(subtype: str | None) -> tuple[str | None, str | None]:
    """('HR+' | 'HR-' | None, 'HER2+' | 'HER2-' | None): 'HR-/HER2 pending' -> ('HR-', None); 'HER2+' -> (None, 'HER2+')."""
    s = subtype or ""
    hr = s[:3] if s[:3] in ("HR+", "HR-") else None
    her2 = "HER2+" if s.endswith("HER2+") else "HER2-" if s.endswith("HER2-") else None
    return hr, her2


def fits_subtype(snippet_id: str, subtype: str | None, agent: str) -> bool:
    """False when a breast passage is written for a subtype this patient does not have. The hormone-receptor half and
    the HER2 half are judged apart: a half that is unknown or pending keeps every passage that depends on it, a known
    half drops the passages written for the other value. Until the run-18 cases a subtype with either half pending
    kept every passage, so P356 (hormone-receptor-negative, HER2 pending) gave its medical oncologist the
    hormone-receptor-positive passages."""
    need = SUBTYPE_ONLY.get(snippet_id)
    if not need:
        return True
    if snippet_id in SUBTYPE_ONLY_MED_ONC and agent != "medical_oncology":
        return True
    (hr, her2), (need_hr, need_her2) = _subtype_parts(subtype), _subtype_parts(need)
    return ((need_hr is None or hr is None or hr == need_hr)
            and (need_her2 is None or her2 is None or her2 == need_her2))


def retrieve(capsule: dict, agent: str, k: int = 6, extra_query: str = "") -> list[dict]:
    cancer = capsule["derived"].get("cancer")
    subtype = capsule["derived"].get("subtype")
    q = _tokens(query_for(capsule, agent) + " " + extra_query)
    scored = []
    for toks, s in _DOCS:
        if s["cancer"] not in (cancer, "all") or agent not in s["agents"]:
            continue
        if cancer == "lung":  # keep SCLC and NSCLC snippets apart
            is_sclc = s["id"].startswith("SCLC")
            if (capsule["derived"].get("histology_group") == "SCLC") != is_sclc and s["id"].startswith(("SCLC", "NSCLC")):
                continue
        if cancer == "breast" and not fits_subtype(s["id"], subtype, agent):
            continue
        scored.append((_bm25(q, toks), s))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:k]]
