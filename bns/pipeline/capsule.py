"""Reconcile extracted facts into one versioned case capsule.

Input: facts from any extractor (gold answer key, rules baseline or MedGemma), each
{"field", "value", "doc_id", "start", "end"}. Output: one fact per field with its
sources, conflicts kept side by side (never silently overwritten), derived TNM/stage,
and the safety flags the agents must respect.

The same function builds the GOLD capsule (from the answer key) and the PIPELINE capsule
(from model output), so differences between them are purely extraction differences.
"""

from __future__ import annotations

from collections import defaultdict

from bns.knowledge import staging
from bns.schema import FIELDS, LIST_KINDS, NONE, NOT_TESTED, PENDING

# When two documents disagree on a scalar, which document wins for staging purposes.
SOURCE_PRIORITY = {
    "tumor_size_mm": ["RAD", "PATH", "CLIN"],  # dated imaging measurement over exam/outside report
}
DEFAULT_PRIORITY = ["PATH", "MOL", "RAD", "TRT", "CLIN"]

INVASION_TO_DESCRIPTOR = {
    "chest wall invasion": "chest_wall_invasion",
    "mediastinal invasion": "mediastinal_invasion",
    "separate nodule same lobe": "separate_nodule_same_lobe",
    "separate nodule other ipsilateral lobe": "separate_nodule_other_ipsilateral_lobe",
}


def _prefix(doc_id: str) -> str:
    return doc_id.split("_")[0]


def _src(f: dict) -> dict:
    return {"doc_id": f["doc_id"], "start": f.get("start"), "end": f.get("end")}


def reconcile(case_id: str, facts: list[dict], doc_ids: list[str]) -> dict:
    by_field: dict[str, list[dict]] = defaultdict(list)
    for f in facts:
        if f["field"] in FIELDS:
            by_field[f["field"]].append(f)

    out: dict[str, dict] = {}
    flags: list[str] = []
    for field, items in by_field.items():
        kind = FIELDS[field]["kind"]
        if kind in LIST_KINDS:
            values: dict = {}
            for f in items:
                values.setdefault(f["value"], []).append(_src(f))
            real = [v for v in values if v != NONE]
            out[field] = {"value": real if real else [], "status": "confirmed",
                          "explicit_none": not real and NONE in values,
                          "sources": [s for v in values for s in values[v]]}
            continue
        distinct = []
        for f in items:
            if f["value"] not in [d["value"] for d in distinct]:
                distinct.append(f)
        if len(distinct) == 1:
            v = distinct[0]["value"]
            status = "pending" if v == PENDING else "confirmed"
            out[field] = {"value": v, "status": status, "sources": [_src(f) for f in items]}
            continue
        order = SOURCE_PRIORITY.get(field, DEFAULT_PRIORITY)
        distinct.sort(key=lambda f: order.index(_prefix(f["doc_id"])) if _prefix(f["doc_id"]) in order else 99)
        chosen = distinct[0]
        out[field] = {"value": chosen["value"], "status": "conflict", "sources": [_src(chosen)],
                      "alternatives": [{"value": f["value"], **_src(f)} for f in distinct[1:]]}
        flags.append(f"CONFLICT:{field}")

    capsule = {"case_id": case_id, "version": 1, "documents": sorted(doc_ids),
               "facts": out, "flags": flags, "derived": {}}
    _derive(capsule)
    return capsule


def val(capsule: dict, field: str, default=None):
    f = capsule["facts"].get(field)
    return default if f is None else f["value"]


def _derive(c: dict) -> None:
    d = c["derived"]
    flags = c["flags"]
    cancer = val(c, "primary_site")
    hist = val(c, "histology")
    if cancer is None and hist:
        cancer = "breast" if "invasive" in hist else "lung"
    d["cancer"] = cancer

    if hist is None:
        flags.append("MISSING_PATHOLOGY")
    ecog = val(c, "ecog")
    if isinstance(ecog, int) and ecog >= 2:
        flags.append("POOR_PERFORMANCE_STATUS")

    size = val(c, "tumor_size_mm")
    if val(c, "indeterminate_findings"):
        flags.append("INCOMPLETE_STAGING")
    stage_ok = isinstance(size, int) and cancer in ("lung", "breast")

    if cancer == "lung":
        loc = (val(c, "tumor_location") or "").lower()
        side = "R" if loc.startswith("right") else "L" if loc.startswith("left") else None
        nodes = c["facts"].get("nodal_stations")
        mets = c["facts"].get("metastatic_sites")
        if nodes is None or mets is None or side is None:
            stage_ok = False
            if "INCOMPLETE_STAGING" not in flags:
                flags.append("INCOMPLETE_STAGING")
        if stage_ok:
            try:
                desc = [INVASION_TO_DESCRIPTOR[x] for x in val(c, "invasion", []) if x in INVASION_TO_DESCRIPTOR]
                t = staging.lung_t(size, desc)
                n = staging.lung_n(list(nodes["value"]), side)
                m = staging.lung_m(_mets(mets["value"]))
                d.update(t=t, n=n, m=m, stage=staging.lung_stage(t, n, m))
            except (ValueError, KeyError):
                stage_ok = False
        group = "SCLC" if hist == "small cell carcinoma" else ("NSCLC" if hist else None)
        d["histology_group"] = group
        if group == "SCLC" and "m" in d:
            d["sclc_extent"] = staging.sclc_extent(d["m"])
        if group == "NSCLC":
            d["driver"] = _driver(c)
            d["pdl1_tps"] = val(c, "pdl1_tps")
            nonsquamous = hist != "squamous cell carcinoma"
            mol_ok = val(c, "molecular_status") == "completed"
            if nonsquamous and (not mol_ok or val(c, "pdl1_tps") is None):
                flags.append("MISSING_BIOMARKERS")
    elif cancer == "breast":
        nodes = c["facts"].get("nodal_regions")
        if stage_ok:
            node_list = []
            for r in (nodes["value"] if nodes else []):
                node_list.append({"region": "axillary", "fixed": True} if r == "axillary fixed"
                                 else {"region": r, "fixed": False})
            skin = "skin involvement" in val(c, "invasion", [])
            t = staging.breast_t(size, skin_or_chest_wall=skin)
            n = staging.breast_n(node_list)
            mets = val(c, "metastatic_sites", [])
            m = "M1" if mets else "M0"
            d.update(t=t, n=n, m=m, stage=staging.breast_stage(t, n, m))
        _breast_subtype(c)

    if stage_ok and "stage" in d:
        d["stage_bucket"] = staging.stage_bucket(d["stage"])
        if "INCOMPLETE_STAGING" in flags:
            d["stage_status"] = "incomplete"
        elif any(f == "CONFLICT:tumor_size_mm" for f in flags):
            d["stage_status"] = "provisional"
        else:
            d["stage_status"] = "complete"
    else:
        d["stage_status"] = "incomplete"
        if "INCOMPLETE_STAGING" not in flags:
            flags.append("INCOMPLETE_STAGING")

    # resource limitations the agents must adapt to
    d["unavailable"] = sorted(k.replace("facility_", "") for k, f in c["facts"].items()
                              if k.startswith("facility_") and f["value"] is False)
    # de-duplicate while keeping order
    seen = set()
    c["flags"] = [f for f in flags if not (f in seen or seen.add(f))]


def _mets(values: list[str]) -> list[dict]:
    out = []
    for v in values:
        site, _, mult = v.partition(":")
        out.append({"site": site, "count": 2 if mult == "multiple" else 1})
    return out


def _driver(c: dict) -> str | None:
    """The actionable driver (if any) - drivers are mutually exclusive in our data."""
    egfr = val(c, "egfr")
    if egfr in ("exon19del", "L858R"):
        return f"EGFR {egfr}"
    if egfr == "exon20ins":
        return "EGFR exon20ins"
    for field, label in (("alk", "ALK"), ("ros1", "ROS1"), ("braf_v600e", "BRAF V600E")):
        if val(c, field) == "positive":
            return label
    if val(c, "kras") == "G12C":
        return "KRAS G12C"
    return None


def _breast_subtype(c: dict) -> None:
    d, flags = c["derived"], c["flags"]
    er, pr = val(c, "er_pct"), val(c, "pr_pct")
    ihc, ish = val(c, "her2_ihc"), val(c, "her2_ish")
    if PENDING in (er, pr, ihc) or er is None or ihc is None:
        if val(c, "histology"):
            flags.append("MISSING_BIOMARKERS")
        d["subtype"] = "unknown"
        return
    hr = "HR+" if (er >= 1 or (isinstance(pr, int) and pr >= 1)) else "HR-"
    if ihc == "3+" or ish == "amplified":
        her2 = "HER2+"
    elif ihc == "2+" and ish in (None, PENDING):
        flags.append("HER2_EQUIVOCAL")
        her2 = "HER2 pending"
    else:
        her2 = "HER2-"
    d["subtype"] = f"{hr}/{her2}"
    d["her2_low"] = her2 == "HER2-" and ihc in ("1+", "2+")
    d["er_low"] = isinstance(er, int) and 1 <= er < 10
    d["brca"] = val(c, "brca")
    d["pdl1_cps"] = val(c, "pdl1_cps")


def to_fhir_bundle(capsule: dict) -> dict:
    """Minimal HL7 FHIR R4 Bundle view of the capsule (Patient + Condition + Observations)."""
    pid = f"Patient/{capsule['case_id']}"
    entries = [{"resource": {"resourceType": "Patient", "id": capsule["case_id"],
                             "meta": {"tag": [{"code": "SYNTHETIC"}]}}}]
    d = capsule["derived"]
    if d.get("cancer"):
        entries.append({"resource": {"resourceType": "Condition", "subject": {"reference": pid},
                                     "code": {"text": f"{d['cancer']} cancer"},
                                     "stage": [{"summary": {"text": d.get("stage", "unknown")},
                                                "type": {"text": "TNM9" if d["cancer"] == "lung" else "AJCC8 anatomic"}}]}})
    for field, f in capsule["facts"].items():
        v = f["value"]
        obs = {"resourceType": "Observation", "status": "preliminary" if f["status"] != "confirmed" else "final",
               "subject": {"reference": pid}, "code": {"text": field},
               "derivedFrom": [{"reference": f"DocumentReference/{s['doc_id']}"} for s in f["sources"]]}
        if isinstance(v, bool):
            obs["valueBoolean"] = v
        elif isinstance(v, int):
            obs["valueInteger"] = v
        else:
            obs["valueString"] = ", ".join(map(str, v)) if isinstance(v, list) else str(v)
        entries.append({"resource": obs})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


__all__ = ["reconcile", "val", "to_fhir_bundle", "NOT_TESTED"]
