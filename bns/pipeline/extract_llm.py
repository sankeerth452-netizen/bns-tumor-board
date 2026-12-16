"""MedGemma extraction: one schema-constrained prompt per document type.

The model returns {field, value, evidence}. Deterministic code then:
  1. rejects fields not allowed for that document type (and cancer, once known),
  2. splits list values the model joined ("a; b and c" -> three facts),
  3. grounds every fact: the evidence quote must appear in the report (allowing only
     case/spacing differences, or >=90% of its words for light paraphrase); otherwise the
     fact is rejected as fabricated evidence. Placeholder values ("pending", "not tested",
     "none") need a real quote, and "none" needs a negation word in its quote,
  4. normalises values (units read from the quote if the model dropped them, synonyms,
     enums), falling back to normalising the quote itself for list fields,
  5. records the quote's character span (provenance).
If the model's JSON is truncated or runs away, every complete fact object is salvaged.
Rejection reasons are kept per report; "fabricated" counts are reported on the website.
"""

from __future__ import annotations

import re

from bns.pipeline.llm import Client
from bns.pipeline.normalize import normalize
from bns.schema import DOC_TYPES, FIELDS, LIST_KINDS, NONE, NOT_TESTED, PENDING, fields_for

SYSTEM = (
    "You extract facts from ONE de-identified clinical report into JSON. Rules:\n"
    "1. Only extract what is written. Never guess, infer or fill gaps.\n"
    "2. 'evidence' must be an exact quote copied from the report (3-15 words).\n"
    "3. For an explicit negative finding such as 'no lymphadenopathy' or 'no distant metastases', "
    "output value 'none' with that sentence as evidence.\n"
    "4. Do not output symptoms the patient denies, or conditions marked uncertain ('?', 'possible').\n"
    "5. List fields: output ONE fact per item, never several items in one value.\n"
    "6. If a field is not mentioned, leave it out. Do not write 'pending', 'not tested' or 'none' "
    "unless the report says so."
)

PLACEHOLDERS = {PENDING, NOT_TESTED, NONE}
NEGATION = re.compile(r"\b(no|not|without|negative|none|nil|denies)\b", re.I)
# For nodes only, "normal"/"unremarkable" also states there is no disease ("axillary nodes are
# morphologically normal"). Kept field-specific so "normal" never licenses 'none' elsewhere.
NODE_NEGATION = re.compile(r"\b(no|not|without|negative|none|nil|normal|unremarkable)\b", re.I)
NODE_FIELDS = {"nodal_regions", "nodal_stations"}
SPLIT = re.compile(r"\s*(?:;|,|\band\b)\s*")


def _field_lines(doc_type: str, cancer: str | None) -> str:
    lines = []
    for f in fields_for(doc_type, cancer):
        spec = FIELDS[f]
        allowed = f" [allowed: {', '.join(spec['values'])}]" if "values" in spec else ""
        lines.append(f"- {f}: {spec['desc']}{allowed}")
    return "\n".join(lines)


def _schema(doc_type: str, cancer: str | None) -> dict:
    return {"type": "object",
            "properties": {"facts": {"type": "array", "maxItems": 40, "items": {
                "type": "object",
                "properties": {"field": {"type": "string", "enum": fields_for(doc_type, cancer)},
                               "value": {"type": "string", "maxLength": 80},
                               "evidence": {"type": "string", "maxLength": 160}},
                "required": ["field", "value", "evidence"]}}},
            "required": ["facts"]}


def build_messages(doc: dict, cancer: str | None = None) -> list[dict]:
    user = (f"Document type: {DOC_TYPES[doc['type']]}"
            + (f" (patient with {cancer} cancer)" if cancer else "") + "\n"
            f"Fields to extract:\n{_field_lines(doc['type'], cancer)}\n\n"
            f"REPORT:\n<<<\n{doc['text']}\n>>>\n\n"
            'Return JSON: {"facts": [{"field": "...", "value": "...", "evidence": "..."}]}')
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_WS = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9.%+<>-]+")


def _find(text: str, quote: str) -> tuple[int, int] | None:
    """Locate a quote in the report: exact, then case-insensitive, then whitespace-insensitive."""
    q = (quote or "").strip().strip(" .\"'")
    if len(q) < 3:
        return None
    i = text.find(q)
    if i < 0:
        i = text.lower().find(q.lower())
    if i >= 0:
        return i, i + len(q)
    pattern = r"\s+".join(re.escape(w) for w in _WS.split(q.lower()) if w)
    m = re.search(pattern, text.lower())
    return (m.start(), m.end()) if m else None


def _words(s: str) -> list[str]:
    """Lower-case words, a full stop at the end dropped ('metastases.' -> 'metastases'; '5.8' stays)."""
    return [w for w in (t.rstrip(".") for t in _WORD.findall((s or "").lower())) if w]


def _grounded(text: str, quote: str) -> bool:
    """Lenient check for paraphrased-but-real quotes: nearly every word must occur in the report.

    Words are compared without a full stop at their end. Until run 17 the stop was kept, so a quote joining two
    report sentences ("multiple hepatic metastases. multiple adrenal metastases") lost its last word ("metastases"
    against the report's "metastases."), fell to 5 of 6 words and was rejected as invented. In P217, P261 and P285
    that threw out every metastasis, the stage stayed incomplete and the whole board deferred."""
    words = _words(quote)
    if len(words) < 2:
        return False
    vocab = set(_words(text))
    return sum(w in vocab for w in words) / len(words) >= 0.9


COUNT_WORDS = re.compile(r"\b(single|solitary|one|multiple|several|numerous|metastases)\b", re.I)


def _site_count_from_quote(value: str, evidence: str) -> str:
    """An organ the model named without a count takes the count its own quote gives: 'adrenal' quoted as
    'multiple adrenal metastases' -> adrenal:multiple (it read as adrenal:single until run 17, as in P255 and
    P299). The quote is read clause by clause, so a joined quote gives each organ its own count."""
    site = value.partition(":")[0]
    for part in re.split(r"[.;\n]+", evidence or ""):
        v = normalize("metastatic_sites", part) if part.strip() else None
        if v and v.partition(":")[0] == site:
            return v
    return value


FACT_OBJ = re.compile(r'\{\s*"field"\s*:\s*"([^"]+)"\s*,\s*"value"\s*:\s*"([^"]*)"\s*,\s*"evidence"\s*:\s*"([^"]*)"\s*\}')


def _salvage_facts(raw: str) -> list[dict]:
    """Recover every complete fact object from a truncated / runaway JSON answer."""
    return [{"field": f, "value": v, "evidence": e} for f, v, e in FACT_OBJ.findall(raw or "")]


SIZE_IN_QUOTE = re.compile(r"(?<![\d.])((?:\d+(?:\.\d+)?\s*[x\u00d7]\s*)*\d+(?:\.\d+)?)\s*(cm|mm)\b", re.I)


def _quote_sizes_mm(evidence: str) -> list[int]:
    """Every size written in the quote, in mm: '3.1 cm' -> [31]; '2.4 x 1.8 cm' -> [24, 18]."""
    out = []
    for m in SIZE_IN_QUOTE.finditer(evidence or ""):
        mult = 10 if m.group(2).lower() == "cm" else 1
        out += [round(float(n) * mult) for n in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
    return out


def _size_mm(value: str, evidence: str) -> tuple[int | None, str]:
    """The size in mm, accepted only when a size written in the quote backs it.

    Models answer this mm field differently: some copy the number ('3.1', unit in the quote),
    some convert it themselves ('31'). Both are fine when the quote says 3.1 cm; a number the
    quote does not contain in either unit is rejected rather than guessed."""
    sizes = _quote_sizes_mm(evidence)
    own = SIZE_IN_QUOTE.search(value)
    if own:
        mm = round(float(own.group(1).split("x")[0].split("\u00d7")[0]) * (10 if own.group(2).lower() == "cm" else 1))
        return (mm, "") if not sizes or mm in sizes else (None, "size not backed by its quote")
    num = re.search(r"\d+(?:\.\d+)?", value)
    if not num:
        return None, "size without a number"
    if not sizes:
        return None, "size without a unit"
    v = float(num.group())
    if v == int(v) and int(v) in sizes:
        return int(v), ""                 # already in mm
    if round(v * 10) in sizes:
        return round(v * 10), ""          # a cm number, unit in the quote
    return None, "size not backed by its quote"


def _evidence_values(field: str, evidence: str, text: str, whole_found: bool) -> list:
    """Read a list field from the quote itself, clause by clause ('multiple intracranial
    metastases. multiple osseous metastases.' -> brain:multiple, bone:multiple). A clause
    counts only if that clause is itself in the report, so joined quotes stay grounded."""
    out = []
    for part in re.split(r"[.;\n]+", evidence):
        part = part.strip()
        v = normalize(field, part) if part and _find(text, part) else None
        if v is not None and v not in out:
            out.append(v)
    if out or not whole_found:
        return out
    whole = normalize(field, evidence)
    return [whole] if whole is not None else []


SEMICOLON_ONLY = {"prior_treatments", "toxicities", "indeterminate_findings"}  # items may contain "and"


def _candidates(field: str, raw_value: str) -> list[str]:
    if FIELDS[field]["kind"] in LIST_KINDS and raw_value.strip().lower() not in PLACEHOLDERS:
        splitter = re.compile(r"\s*;\s*") if field in SEMICOLON_ONLY else SPLIT
        parts = [p for p in splitter.split(raw_value) if p.strip()]
        return parts or [raw_value]
    return [raw_value]


def extract(client: Client, doc: dict, cancer: str | None = None) -> tuple[list[dict], dict]:
    obj = client.chat_json(build_messages(doc, cancer), _schema(doc["type"], cancer), tag=f"extract:{doc['doc_id']}")
    allowed = set(fields_for(doc["type"], cancer))
    text = doc["text"]
    facts, rejected, seen = [], [], set()
    salvaged = isinstance(obj, dict) and "_raw" in obj
    raw_facts = _salvage_facts(obj["_raw"]) if salvaged else (obj.get("facts", []) if isinstance(obj, dict) else [])
    for raw in raw_facts:
        if not isinstance(raw, dict):
            continue
        field, evidence = raw.get("field"), raw.get("evidence") or ""
        raw_value = str(raw.get("value", ""))
        if field not in allowed:
            rejected.append({"reason": "field not allowed for this report", **raw})
            continue
        span = _find(text, evidence)
        is_placeholder = raw_value.strip().lower() in PLACEHOLDERS
        if is_placeholder and span is None:
            rejected.append({"reason": "placeholder value with no supporting quote (invented)", **raw})
            continue
        if span is None and not _grounded(text, evidence):
            rejected.append({"reason": "quote not found in the report (fabricated evidence)", **raw})
            continue
        negation = NODE_NEGATION if field in NODE_FIELDS else NEGATION
        if raw_value.strip().lower() == NONE and not negation.search(evidence):
            rejected.append({"reason": "'none' without a negative statement in the quote", **raw})
            continue
        kind = FIELDS[field]["kind"]
        for cand in _candidates(field, raw_value):
            if field == "tumor_size_mm":
                mm, why = _size_mm(cand, evidence)
                if mm is None:
                    rejected.append({"reason": why, **raw})
                    continue
                cand = f"{mm} mm"
            if kind == "bool" and cand.strip().lower() in (NONE, "nil"):
                cand = "no"   # 'none' for 'Prior radiotherapy: no.' / 'PET-CT: not available' (quote checked above)
            values = [normalize(field, cand)]
            if field == "metastatic_sites" and values[0] and ":" not in cand and not COUNT_WORDS.search(cand):
                values = [_site_count_from_quote(values[0], evidence)]
            if values[0] is None and kind in LIST_KINDS:
                values = _evidence_values(field, evidence, text, span is not None)  # 'site:multiple' -> read the quote
            if not values or values[0] is None:
                rejected.append({"reason": "value failed normalisation", **raw, "value": cand})
                continue
            for value in values:
                _keep(facts, seen, text, doc["doc_id"], field, value, cand, raw, evidence, span)
    stats = {"returned": len(raw_facts), "kept": len(facts), "rejected": rejected, "salvaged": salvaged,
             "fabricated": sum(1 for r in rejected if "fabricated" in r["reason"] or "invented" in r["reason"]),
             "parse_ok": client.calls[-1].get("parse_ok", False) if client.calls else False,
             # the model's own answer, so a later checker change can be re-scored without the GPU
             "raw_facts": [{k: str(r.get(k, ""))[:200] for k in ("field", "value", "evidence")}
                           for r in raw_facts if isinstance(r, dict)][:60]}
    return facts, stats


def _keep(facts, seen, text, doc_id, field, value, cand, raw, evidence, span) -> None:
    key = (field, str(value))
    if key in seen:
        return
    seen.add(key)
    s = e = None
    verified = False
    item_span = _find(text, cand) if cand != str(raw.get("value", "")) else None
    if item_span:
        s, e = item_span
        verified = True
    elif span:
        s, e = span
        verified = True
    else:
        loc = _find(text, str(raw.get("value", "")))
        if loc:
            s, e = loc
    facts.append({"field": field, "value": value, "doc_id": doc_id, "start": s, "end": e,
                  "evidence": evidence, "verified": verified})


def detect_cancer(facts: list[dict], text: str) -> str | None:
    for f in facts:
        if f["field"] == "primary_site":
            return f["value"]
    low = text.lower()
    lung, breast = low.count("lung"), low.count("breast")
    return "lung" if lung > breast else "breast" if breast > lung else None
