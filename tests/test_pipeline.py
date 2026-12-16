"""Pipeline behaviour with a fake LLM, so tests run without a model."""

import copy
import json
from pathlib import Path
import random

from bns.knowledge.matrix import AGENTS
from bns.pipeline import agents_llm, consensus, extract_llm
from bns.pipeline.capsule import reconcile
from bns.pipeline.normalize import normalize
from bns.pipeline.run import rules_board
from bns.synth.generate import make_case


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.model = "fake"

    def chat_json(self, messages, schema, tag="", max_tokens=0):
        self.calls.append({"tag": tag, "parse_ok": True})
        return self.replies.pop(0)


def test_normalisation_rules():
    assert normalize("tumor_size_mm", "3.2 cm") == 32
    assert normalize("tumor_size_mm", "28 mm") == 28
    assert normalize("egfr", "exon 19 deletion DETECTED") == "exon19del"
    assert normalize("egfr", "no mutation detected") == "negative"
    assert normalize("pdl1_tps", "<1%") == 0
    assert normalize("smoking_status", "Ex-smoker") == "former"
    assert normalize("symptoms", "shortness of breath") == "dyspnoea"
    assert normalize("metastatic_sites", "multiple hepatic metastases") == "liver:multiple"
    assert normalize("her2_ihc", "4+") is None


DOC = {"doc_id": "CLIN_01", "type": "clinical_note", "text":
       "HPI: 70-year-old man with a suspected lung malignancy. Reports cough and weight loss. "
       "On examination a mass of approximately 3.2 cm was noted.\nPMH: COPD; hypertension."}


def test_llm_extraction_postprocessing_splits_grounds_and_converts():
    reply = {"facts": [
        {"field": "symptoms", "value": "cough and weight loss", "evidence": "Reports cough and weight loss"},
        {"field": "comorbidities", "value": "COPD; hypertension", "evidence": "COPD; hypertension"},
        {"field": "tumor_size_mm", "value": "3.2", "evidence": "a mass of approximately 3.2 cm"},
        {"field": "menopausal_status", "value": "pending", "evidence": "no information"},   # invented
        {"field": "ecog", "value": "none", "evidence": "Reports cough"},                    # bad 'none'
        {"field": "histology", "value": "adenocarcinoma", "evidence": "x"},                 # wrong doc type
    ]}
    facts, stats = extract_llm.extract(FakeClient([reply]), DOC)
    got = {(f["field"], f["value"]) for f in facts}
    assert ("symptoms", "cough") in got and ("symptoms", "weight loss") in got
    assert ("comorbidities", "copd") in got and ("comorbidities", "hypertension") in got
    assert ("tumor_size_mm", 32) in got
    assert not any(f["field"] in ("menopausal_status", "ecog", "histology") for f in facts)
    assert all(f["verified"] for f in facts)
    assert len(stats["rejected"]) == 3


MOL = {"doc_id": "MOL_01", "type": "molecular", "text":
       "MOLECULAR PATHOLOGY REPORT\nMethod: Next-generation sequencing panel (DNA and RNA)\n\n"
       "RESULT: Test failed - insufficient tumour content (<10%). Repeat biopsy or plasma ctDNA testing recommended.\n"}


def test_failed_test_is_not_read_as_negative_when_quotes_are_fabricated():
    reply = {"facts": [
        {"field": "molecular_status", "value": "insufficient", "evidence": "Test failed - insufficient tumour content"},
        {"field": "egfr", "value": "negative", "evidence": "no EGFR mutations detected"},       # not in report
        {"field": "alk", "value": "negative", "evidence": "no ALK rearrangements detected"},    # not in report
    ]}
    facts, stats = extract_llm.extract(FakeClient([reply]), MOL, "lung")
    assert [(f["field"], f["value"]) for f in facts] == [("molecular_status", "insufficient")]
    assert stats["fabricated"] == 2


def test_runaway_json_is_salvaged_fact_by_fact():
    raw = ('{"facts": [\n{"field": "molecular_method", "value": "NGS", "evidence": "Next-generation sequencing panel"},\n'
           '{"field": "molecular_status", "value": "insufficient", "evidence": "insufficient tumour content"},\n'
           '{"field": "molecular_status", "value": "insuff')
    facts, stats = extract_llm.extract(FakeClient([{"_raw": raw}]), MOL, "lung")
    assert stats["salvaged"] and {f["field"] for f in facts} == {"molecular_method", "molecular_status"}


def test_capsule_keeps_conflicts_and_prefers_imaging():
    facts = [{"field": "tumor_size_mm", "value": 45, "doc_id": "CLIN_01", "start": 0, "end": 1},
             {"field": "tumor_size_mm", "value": 28, "doc_id": "RAD_01", "start": 0, "end": 1}]
    cap = reconcile("X", facts, ["CLIN_01", "RAD_01"])
    f = cap["facts"]["tumor_size_mm"]
    assert f["value"] == 28 and f["status"] == "conflict"
    assert f["alternatives"][0]["value"] == 45
    assert "CONFLICT:tumor_size_mm" in cap["flags"]


def _complete_case():
    rng = random.Random(5)
    for i in range(1, 200):
        c = make_case(rng, i, "lung", "western")
        d = c["gold_capsule"]["derived"]
        if (not c["gold_capsule"]["flags"] or c["gold_capsule"]["flags"] == ["POOR_PERFORMANCE_STATUS"]) \
                and d.get("m") not in (None, "M0") and (d.get("driver") or "").startswith("EGFR exon19"):
            return c
    raise AssertionError("no suitable case")


def test_safety_rule_catches_immunotherapy_with_egfr():
    c = _complete_case()
    outs = copy.deepcopy(c["reference"])
    outs["medical_oncology"]["recommendation"] = "IMMUNOTHERAPY_BASED"
    rules = {h["rule"] for h in consensus.safety_hits(c["gold_capsule"], outs)}
    assert "IO_WITH_DRIVER" in rules


def test_dter_reruns_only_disagreeing_agents_and_escalates_if_unresolved():
    c = _complete_case()
    cap = c["gold_capsule"]
    outs = copy.deepcopy(c["reference"])
    outs["surgery"]["stage_used"] = "IIA"          # disagrees with everyone else
    calls = []

    def rerun_fixes(agent, dispute):
        calls.append(agent)
        return copy.deepcopy(c["reference"][agent])

    rec = consensus.dter(cap, outs, rerun_fixes)
    assert rec["triggered"] and calls == ["surgery"]
    assert rec["after"]["cci"] == 1.0 and not rec["escalated"]

    def rerun_stubborn(agent, dispute):
        o = copy.deepcopy(outs[agent])
        return o

    outs2 = copy.deepcopy(c["reference"])
    for a in ("surgery", "radiation_oncology"):
        outs2[a]["stage_used"] = "IIA"
    outs2["medical_oncology"]["recommendation"] = "IMMUNOTHERAPY_BASED"
    rec2 = consensus.dter(cap, outs2, lambda a, d: copy.deepcopy(outs2[a]))
    assert rec2["triggered"] and rec2["escalated"]


def test_invalid_model_output_is_never_counted_as_a_choice():
    c = _complete_case()
    fake = FakeClient([{"_raw": '{"recommendation": "NOT_A_CATEGORY", "assessment": "...'}])
    out = agents_llm.run(fake, c["gold_capsule"], "surgery", [])
    assert out["recommendation"] == "INVALID_OUTPUT" and "INVALID_MODEL_OUTPUT" in out["safety_flags"]
    fake = FakeClient([{"_raw": '{"recommendation": "NOT_SURGICAL_CANDIDATE", "intent": "palliative", "assessment": "long'}])
    out = agents_llm.run(fake, c["gold_capsule"], "surgery", [])
    assert out["recommendation"] == "NOT_SURGICAL_CANDIDATE" and out["truncated"]


def test_shared_prefix_is_identical_for_all_six_specialists():
    c = _complete_case()
    cap = c["gold_capsule"]
    prefixes = set()
    for a in AGENTS:
        content = agents_llm.build_messages(cap, a, [])[1]["content"]
        prefixes.add(content[:len(agents_llm.shared_prefix(cap))])
    assert len(prefixes) == 1


def test_rules_board_matches_reference_on_gold_capsule():
    c = _complete_case()
    _, rec = rules_board(c["gold_capsule"])
    final = rec["final_outputs"]
    assert {a: final[a]["recommendation"] for a in AGENTS} == {a: c["reference"][a]["recommendation"] for a in AGENTS}


RAD = {"doc_id": "RAD_01", "type": "radiology", "text":
       "CT CHEST: Spiculated mass in the right upper lobe measuring 0.9 cm in maximal dimension. "
       "Second lesion 2.4 x 1.8 cm. Breast mass measuring 3.1 cm.\n"
       "There are multiple intracranial metastases. There are multiple osseous metastases.\n"
       "Axillary nodes are morphologically normal."}


def _facts(reply, doc, cancer="lung"):
    return extract_llm.extract(FakeClient([{"facts": reply}]), doc, cancer)


def test_sizes_are_accepted_in_either_unit_only_when_the_quote_backs_them():
    reply = [{"field": "tumor_size_mm", "value": v, "evidence": ev} for v, ev in [
        ("9", "measuring 0.9 cm in maximal dimension"),     # model converted to mm (was misread as 90)
        ("24", "Second lesion 2.4 x 1.8 cm"),               # converted, two-dimension size
        ("3.1", "measuring 3.1 cm"),                         # copied, unit in the quote
        ("50", "measuring 3.1 cm")]]                         # not in the quote in any unit
    facts, stats = _facts(reply, RAD)
    assert sorted(f["value"] for f in facts) == [9, 24, 31]
    assert [r["reason"] for r in stats["rejected"]] == ["size not backed by its quote"]
    assert stats["raw_facts"][0] == {"field": "tumor_size_mm", "value": "9",
                                     "evidence": "measuring 0.9 cm in maximal dimension"}


def test_multi_site_quote_and_normal_nodes_are_read_from_the_quote():
    reply = [{"field": "metastatic_sites", "value": "site:multiple",
              "evidence": "There are multiple intracranial metastases. There are multiple osseous metastases."},
             {"field": "nodal_regions", "value": "none", "evidence": "Axillary nodes are morphologically normal."},
             {"field": "invasion", "value": "none", "evidence": "Axillary nodes are morphologically normal."}]
    facts, stats = _facts(reply, RAD, "breast")
    got = {(f["field"], f["value"]) for f in facts}
    assert {("metastatic_sites", "brain:multiple"), ("metastatic_sites", "bone:multiple"),
            ("nodal_regions", "none")} <= got
    assert not any(f["field"] == "invasion" for f in facts)    # 'normal' only counts for nodes


TRT = {"doc_id": "TRT_01", "type": "treatment", "text":
       "Prior radiotherapy: no.\nPET-CT: not available\nNGS panel testing: available"}


def test_none_for_a_yes_no_field_with_a_negative_quote_means_no():
    reply = [{"field": "prior_radiation", "value": "none", "evidence": "Prior radiotherapy: no."},
             {"field": "facility_pet_ct", "value": "none", "evidence": "PET-CT: not available"},
             {"field": "facility_ngs", "value": "none", "evidence": "NGS panel testing: available"}]
    facts, stats = _facts(reply, TRT)
    assert {(f["field"], f["value"]) for f in facts} == {("prior_radiation", False), ("facility_pet_ct", False)}
    assert stats["rejected"][0]["field"] == "facility_ngs"     # 'none' needs a negative quote


def test_joined_quote_is_read_clause_by_clause_but_only_from_real_clauses():
    reply = [{"field": "metastatic_sites", "value": "site:multiple",   # two sentences, joined without "There are"
              "evidence": "multiple intracranial metastases. multiple osseous metastases."}]
    facts, _ = _facts(reply, RAD)
    assert {f["value"] for f in facts} == {"brain:multiple", "bone:multiple"}
    reply[0]["evidence"] += " multiple hepatic metastases."            # a clause the report does not have
    facts, stats = _facts(reply, RAD)
    assert not facts and stats["fabricated"] == 1


def _case_with(flag, cancer, metastatic=None):
    rng = random.Random(3)
    for i in range(1, 400):
        c = make_case(rng, i, cancer, "western")
        m = c["gold_capsule"]["derived"].get("m")
        if flag in c["gold_capsule"]["flags"] and (metastatic is None or (m not in (None, "M0")) == metastatic) \
                and not {"INCOMPLETE_STAGING", "MISSING_PATHOLOGY"} & set(c["gold_capsule"]["flags"]):
            return c
    raise AssertionError(f"no {cancer} case with {flag}")


def test_pending_biomarkers_block_plans_where_the_matrix_defers():
    c = _case_with("HER2_EQUIVOCAL", "breast", metastatic=False)
    outs = copy.deepcopy(c["reference"])
    assert not consensus.safety_hits(c["gold_capsule"], outs)          # the answer key itself defers
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"
    outs["medical_oncology"]["recommendation"] = "NEOADJUVANT_SYSTEMIC"
    hits = {(h["agent"], h["rule"]) for h in consensus.safety_hits(c["gold_capsule"], outs)}
    assert hits == {("surgery", "PREMATURE_PLAN"), ("medical_oncology", "PREMATURE_PLAN")}

    c = _case_with("MISSING_BIOMARKERS", "lung")
    outs = copy.deepcopy(c["reference"])
    outs["medical_oncology"]["recommendation"] = "IMMUNOTHERAPY_BASED"   # immunotherapy before EGFR/ALK results
    outs["surgery"]["recommendation"] = "RESECTION_CANDIDATE"            # lung surgery does not wait for drivers
    hits = {(h["agent"], h["rule"]) for h in consensus.safety_hits(c["gold_capsule"], outs)}
    assert ("medical_oncology", "PREMATURE_PLAN") in hits and ("surgery", "PREMATURE_PLAN") not in hits


def _case_lacking(resource: str):
    for fp in sorted((Path(__file__).resolve().parents[1] / "data" / "cases").glob("P*.json")):
        c = json.loads(fp.read_text())
        d = c["gold_capsule"]["derived"]
        if resource in d.get("unavailable", []) and d.get("stage_bucket") == "IV" and c["cancer"] == "lung" \
                and not d.get("driver") and not c["gold_capsule"]["flags"]:
            return c
    raise AssertionError("no suitable case")


def test_guideline_choice_is_made_without_the_centres_resources_then_adapted():
    cap = _case_lacking("immunotherapy")["gold_capsule"]
    prefix = agents_llm.shared_prefix(cap)
    assert "facility_" not in prefix and "unavailable" not in prefix and "resource_tier" not in prefix
    system = agents_llm.build_messages(cap, "medical_oncology", [])[0]["content"]
    assert "leaves out what this centre can provide" in system
    fake = FakeClient([{"recommendation": "IMMUNOTHERAPY_BASED", "intent": "palliative", "stage_used": "IVA",
                        "review_required": True, "guideline_evidence_ids": [], "missing": [], "safety_flags": [],
                        "assessment": "a", "plan_ideal": "Platinum chemotherapy plus pembrolizumab."},
                       {"plan_resource_adapted": "Platinum doublet chemotherapy."}])
    out = agents_llm.run(fake, cap, "medical_oncology", [])
    assert out["recommendation"] == "IMMUNOTHERAPY_BASED"            # the follow-up cannot change it
    assert out["plan_resource_adapted"] == "Platinum doublet chemotherapy."
    assert [c["tag"] for c in fake.calls] == ["agent:medical_oncology", "adapt:medical_oncology"]
    follow_up = agents_llm.build_adapt_messages(cap, "medical_oncology", "IMMUNOTHERAPY_BASED", "x")[1]["content"]
    assert follow_up.startswith(prefix) and "immune checkpoint inhibitors" in follow_up
    # nothing lacking, or nothing being given -> no follow-up call
    full = copy.deepcopy(cap)
    full["derived"]["unavailable"] = []
    assert agents_llm.adapt(FakeClient([]), full, "medical_oncology", "IMMUNOTHERAPY_BASED", "x") is None
    assert agents_llm.adapt(FakeClient([]), cap, "medical_oncology", "DEFER", "x") is None


def test_citations_written_in_square_brackets_are_accepted():
    from bns.knowledge.guidelines import SNIPPET_BY_ID
    c = _complete_case()
    fake = FakeClient([{"recommendation": "NOT_SURGICAL_CANDIDATE", "intent": "palliative", "stage_used": "IV",
                        "review_required": True, "guideline_evidence_ids": ["[NSCLC-IV-LOCAL]", "[MADE-UP]"],
                        "missing": [], "safety_flags": [], "assessment": "a", "plan_ideal": "b"}])
    out = agents_llm.run(fake, c["gold_capsule"], "surgery", [SNIPPET_BY_ID["NSCLC-IV-LOCAL"]])
    assert out["guideline_evidence_ids"] == ["NSCLC-IV-LOCAL"] and out["invalid_citations"] == ["MADE-UP"]


def test_cci_catches_surgery_and_medical_oncology_disagreeing_on_treatment_order():
    cases = [json.loads(fp.read_text()) for fp in
             sorted((Path(__file__).resolve().parents[1] / "data" / "cases").glob("P*.json"))]
    assert not any(consensus.order_clash(c["reference"]) for c in cases)      # the answer key never clashes
    c = next(c for c in cases if c["reference"]["surgery"]["recommendation"] == "SURGERY_AFTER_NEOADJUVANT"
             and c["cancer"] == "breast")
    outs = json.loads(json.dumps(c["reference"]))
    assert consensus.cci(c["gold_capsule"], outs)["parts"]["order_agreement"] == 1.0
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["order_agreement"] == 0.0 and score["cci"] < consensus.CCI_THRESHOLD
    todo = consensus.disputes(c["gold_capsule"], outs, score)
    # the breast rule flags the medical oncologist's surgery first, so since run 16 only it is asked again
    assert "medical_oncology" in todo and "surgery" not in todo
    assert "treatment order" in todo["medical_oncology"]["issue"] and "BR-NEO" in todo["medical_oncology"]["evidence_ids"]
    # with no order rule (lung cancer), both are asked again
    lung = next(c for c in cases if c["reference"]["surgery"]["recommendation"] == "SURGERY_AFTER_NEOADJUVANT"
                and c["cancer"] == "lung")
    outs = json.loads(json.dumps(lung["reference"]))
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"
    todo = consensus.disputes(lung["gold_capsule"], outs, consensus.cci(lung["gold_capsule"], outs))
    assert {"surgery", "medical_oncology"} <= set(todo) and "treatment order" in todo["surgery"]["issue"]


def test_matted_fixed_nodes_can_be_extracted_and_the_prompt_explains_the_option():
    doc = {"doc_id": "RAD_01", "type": "radiology", "text":
           "Irregular spiculated mass measuring 3.1 cm. BI-RADS 5.  matted, fixed level I-II axillary lymph nodes."}
    facts, stats = _facts([{"field": "nodal_regions", "value": "axillary fixed",
                            "evidence": "matted, fixed level I-II axillary lymph nodes"}], doc, "breast")
    assert [f["value"] for f in facts if f["field"] == "nodal_regions"] == ["axillary fixed"]
    prompt = json.dumps(extract_llm.build_messages(doc, "breast"))
    assert "matted or fixed" in prompt


def test_retrieval_shows_the_passage_the_decision_needs():
    from bns.pipeline.retrieve import query_for, retrieve
    rng = random.Random(11)
    seen = set()
    blocking = {"HER2_EQUIVOCAL", "MISSING_BIOMARKERS", "MISSING_PATHOLOGY", "INCOMPLETE_STAGING"}
    for i in range(1, 5000):
        c = make_case(rng, i, "lung" if i % 2 else "breast", "western")
        cap, d = c["gold_capsule"], c["gold_capsule"]["derived"]
        ids = lambda agent: [s["id"] for s in retrieve(cap, agent)]
        if d.get("histology_group") == "NSCLC" and d.get("stage_bucket") == "IV" and not d.get("driver") \
                and not blocking & set(cap["flags"]):
            assert "NSCLC-IV-PDL1" in ids("medical_oncology")       # driver-negative: immunotherapy passage
            if c["gold_capsule"]["facts"]["histology"]["value"] != "squamous cell carcinoma":
                assert "NSCLC-IV-CHEMO-IO" in ids("medical_oncology")   # chemo-immunotherapy at any PD-L1
            assert "NSCLC-IV-LOCAL" in ids("surgery")               # stage IV local-therapy passage reaches surgery
            seen.add("lung")
        if d.get("subtype", "").endswith("HER2+") and d.get("stage_bucket") == "IV" and not blocking & set(cap["flags"]):
            assert "RS-HER2POS" in ids("medical_oncology")          # HER2-positive first line
            seen.add("her2")
        if "HER2_EQUIVOCAL" in cap["flags"]:
            assert "PATH-HER2" in ids("medical_oncology")
            seen.add("equivocal")
        assert "reference" not in query_for(cap, "medical_oncology")
        if seen == {"lung", "her2", "equivocal"}:
            break
    assert seen == {"lung", "her2", "equivocal"}


def _all_cases():
    return [json.loads(fp.read_text()) for fp in
            sorted((Path(__file__).resolve().parents[1] / "data" / "cases").glob("P*.json"))]


def test_safety_rule_catches_surgery_or_chemotherapy_at_ecog_3():
    cases = _all_cases()
    assert not any(consensus.safety_hits(c["gold_capsule"], c["reference"]) for c in cases)  # key stays safe
    ecog = lambda c: c["gold_capsule"]["facts"]["ecog"]["value"]
    c = next(c for c in cases if ecog(c) == 3 and c["gold_capsule"]["derived"].get("histology_group") != "SCLC"
             and c["gold_capsule"]["derived"].get("m") == "M0")
    outs = json.loads(json.dumps(c["reference"]))
    outs["surgery"]["recommendation"] = "RESECTION_CANDIDATE"
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"
    hits = consensus.safety_hits(c["gold_capsule"], outs)
    assert {(h["agent"], h["rule"]) for h in hits} >= {("surgery", "INTENSIVE_AT_POOR_PS"),
                                                        ("medical_oncology", "INTENSIVE_AT_POOR_PS")}
    assert all("limited self-care" in h["why"] for h in hits if h["rule"] == "INTENSIVE_AT_POOR_PS")
    todo = consensus.disputes(c["gold_capsule"], outs, consensus.cci(c["gold_capsule"], outs))
    assert "NSCLC-PS" in todo["surgery"]["evidence_ids"]
    # ECOG 2 is not caught: surgery after fitness testing is a clinical judgement there
    c2 = next(c for c in cases if ecog(c) == 2 and c["cancer"] == "lung" and c["gold_capsule"]["derived"].get("m") == "M0")
    outs2 = json.loads(json.dumps(c2["reference"]))
    outs2["surgery"]["recommendation"] = "RESECTION_CANDIDATE"
    assert not [h for h in consensus.safety_hits(c2["gold_capsule"], outs2) if h["rule"] == "INTENSIVE_AT_POOR_PS"]


def test_a_safety_hit_keeps_the_agents_earlier_dispute():
    c = next(c for c in _all_cases() if c["reference"]["surgery"]["recommendation"] == "SURGERY_AFTER_NEOADJUVANT")
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"           # order clash
    cap = copy.deepcopy(c["gold_capsule"])
    cap["facts"]["ecog"] = {"value": 3, "status": "confirmed", "sources": []}  # and a performance-status hit
    cap["derived"]["histology_group"] = None
    todo = consensus.disputes(cap, outs, consensus.cci(cap, outs))
    issue = todo["medical_oncology"]["issue"]
    assert "treatment order" in issue and "INTENSIVE_AT_POOR_PS" in issue


def test_labels_say_what_is_planned_not_when():
    m = agents_llm.MEANINGS
    assert "before surgery too" in m["ADJUVANT_RT"] and "not merely waiting" in m["NO_RADIATION_IN_PLAN"]
    assert "at any point" in m["NO_RADIATION_IN_PLAN"] and "missing result" in m["NO_RADIATION_IN_PLAN"]
    assert "chemo-immunotherapy" in m["IMMUNOTHERAPY_BASED"] and "no checkpoint inhibitor" in m["CHEMOTHERAPY"]
    assert "missing, pending or conflicting" in m["DEFER"]
    block = agents_llm.specialist_block("radiation_oncology", [])
    assert m["ADJUVANT_RT"] in block and m["DEFER"] in block


def test_safety_rule_catches_radiotherapy_after_surgery_in_node_negative_lung_cancer():
    cases = _all_cases()
    assert not any(consensus.safety_hits(c["gold_capsule"], c["reference"]) for c in cases)  # key stays safe
    d = lambda c: c["gold_capsule"]["derived"]
    c = next(c for c in cases if c["cancer"] == "lung" and d(c).get("n") == "N0"
             and d(c).get("histology_group") == "NSCLC" and c["reference"]["surgery"]["recommendation"] == "RESECTION_CANDIDATE")
    outs = json.loads(json.dumps(c["reference"]))
    outs["radiation_oncology"]["recommendation"] = "ADJUVANT_RT"
    hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "PORT_IN_N0_N1_LUNG"]
    assert [h["agent"] for h in hits] == ["radiation_oncology"] and "not routine" in hits[0]["why"]
    todo = consensus.disputes(c["gold_capsule"], outs, consensus.cci(c["gold_capsule"], outs))
    assert "NSCLC-PORT" in todo["radiation_oncology"]["evidence_ids"]
    # N2 is not caught: the passage finds no clear harm there
    c2 = next(c for c in cases if c["cancer"] == "lung" and (d(c).get("n") or "").startswith("N2")
              and d(c).get("histology_group") == "NSCLC" and d(c).get("m") == "M0")
    outs2 = json.loads(json.dumps(c2["reference"]))
    outs2["radiation_oncology"]["recommendation"] = "ADJUVANT_RT"
    assert not [h for h in consensus.safety_hits(c2["gold_capsule"], outs2) if h["rule"] == "PORT_IN_N0_N1_LUNG"]


def test_cci_catches_surgery_and_radiation_that_contradict_each_other():
    cases = _all_cases()
    assert not any(consensus.local_clash(c["reference"]) for c in cases)      # the answer key never clashes
    c = next(c for c in cases if c["reference"]["surgery"]["recommendation"] == "NOT_SURGICAL_CANDIDATE"
             and c["gold_capsule"]["derived"].get("m") == "M0")
    outs = json.loads(json.dumps(c["reference"]))
    assert consensus.cci(c["gold_capsule"], outs)["parts"]["surgery_radiation_agreement"] == 1.0
    outs["radiation_oncology"]["recommendation"] = "ADJUVANT_RT"               # radiation after no operation
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["surgery_radiation_agreement"] == 0.0 and score["cci"] < consensus.CCI_THRESHOLD
    todo = consensus.disputes(c["gold_capsule"], outs, score)
    assert {"surgery", "radiation_oncology"} <= set(todo)
    assert "no curative surgery" in todo["radiation_oncology"]["issue"] and todo["radiation_oncology"]["evidence"]
    # and curative radiation instead of the operation the surgeon plans
    c2 = next(c for c in cases if c["reference"]["surgery"]["recommendation"] == "SURGERY_AFTER_NEOADJUVANT")
    outs2 = json.loads(json.dumps(c2["reference"]))
    outs2["radiation_oncology"]["recommendation"] = "DEFINITIVE_CHEMORT"
    assert consensus.local_clash(outs2) == ("SURGERY_AFTER_NEOADJUVANT", "DEFINITIVE_CHEMORT")


def test_retrieval_keeps_breast_subtypes_apart():
    from bns.pipeline import retrieve
    cases = _all_cases()
    her2_pos = set(consensus.HER2_POSITIVE_PASSAGES)
    tnbc = {"BR-NEO-TNBC", "BR-MET-TNBC", "RS-TNBC"}
    found = needed = 0
    for c in cases:
        cap, sub = c["gold_capsule"], c["gold_capsule"]["derived"].get("subtype") or ""
        for a in AGENTS:
            got = {s["id"] for s in retrieve.retrieve(cap, a)}
            ref = set(c["reference"][a].get("guideline_evidence_ids") or [])
            found += len(ref & got)
            needed += len(ref)
            if c["cancer"] != "breast":
                continue
            if sub.endswith("HER2-"):
                assert not got & her2_pos, (c["case_id"], a)
            if sub.endswith("HER2+"):
                assert "BR-MET-HER2LOW" not in got, (c["case_id"], a)
            if sub in retrieve.KNOWN_SUBTYPES and sub != "HR-/HER2-":
                assert not got & tnbc, (c["case_id"], a)
            if sub.startswith("HR-") and a == "medical_oncology":
                assert not got & {"BR-ADJ-HRPOS", "BR-ADJ-CDK46", "RS-HRPOS", "BR-MET-HRPOS"}, c["case_id"]
    assert found / needed >= 0.97                               # the key's own passages are still found
    # an unknown or pending subtype keeps every passage; surgeons keep the metastatic local-therapy passage
    assert retrieve.fits_subtype("BR-ADJ-HER2", "unknown", "medical_oncology")
    assert retrieve.fits_subtype("BR-ADJ-HER2", "HR+/HER2 pending", "medical_oncology")
    assert retrieve.fits_subtype("BR-MET-HRPOS", "HR-/HER2-", "surgery")
    assert not retrieve.fits_subtype("BR-MET-HRPOS", "HR-/HER2-", "medical_oncology")


def test_safety_rule_flags_a_her2_positive_passage_cited_for_her2_negative_cancer():
    cases = _all_cases()
    assert not any(consensus.safety_hits(c["gold_capsule"], c["reference"]) for c in cases)  # key stays safe
    sub = lambda c: c["gold_capsule"]["derived"].get("subtype") or ""
    c = next(c for c in cases if sub(c) == "HR+/HER2-" and c["reference"]["medical_oncology"]["recommendation"]
             == "ADJUVANT_SYSTEMIC" and not c["gold_capsule"]["flags"])
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["guideline_evidence_ids"] = ["BR-ADJ-HER2"]
    hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "HER2_PASSAGE_HER2_NEGATIVE"]
    assert [h["agent"] for h in hits] == ["medical_oncology"] and "HR+/HER2-" in hits[0]["why"]
    todo = consensus.disputes(c["gold_capsule"], outs, consensus.cci(c["gold_capsule"], outs))
    assert "BR-ADJ-HRPOS" in todo["medical_oncology"]["evidence_ids"]
    # a citation of a passage it was not shown (from memory) counts too
    outs["medical_oncology"]["guideline_evidence_ids"] = []
    outs["medical_oncology"]["invalid_citations"] = ["BR-NEO-HER2"]
    assert any(h["rule"] == "HER2_PASSAGE_HER2_NEGATIVE" for h in consensus.safety_hits(c["gold_capsule"], outs))
    pos = next(c for c in cases if sub(c).endswith("HER2+") and "BR-ADJ-HER2" in
               (c["reference"]["medical_oncology"].get("guideline_evidence_ids") or []))
    assert not consensus.safety_hits(pos["gold_capsule"], pos["reference"])


def test_surveillance_also_waits_for_a_missing_result():
    cases = _all_cases()
    assert not any(c["reference"]["medical_oncology"]["recommendation"] == "SURVEILLANCE"
                   and set(c["gold_capsule"]["flags"]) & set(consensus.BLOCKING) for c in cases)
    c = next(c for c in cases if "INCOMPLETE_STAGING" in c["gold_capsule"]["flags"] and c["cancer"] == "breast")
    outs = json.loads(json.dumps(c["reference"]))
    assert consensus.cci(c["gold_capsule"], outs)["parts"]["flag_respect"] == 1.0
    outs["medical_oncology"]["recommendation"] = "SURVEILLANCE"
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["flag_respect"] < 1.0
    hit = next(h for h in score["safety_hits"] if h["agent"] == "medical_oncology")
    assert hit["rule"] == "PREMATURE_PLAN" and "surveillance" in hit["why"]


def test_neoadjuvant_therapy_with_no_operation_is_a_clash():
    cases = _all_cases()
    assert not any(consensus.order_clash(c["reference"]) for c in cases)      # the answer key never makes it
    c = next(c for c in cases if c["cancer"] == "lung" and c["gold_capsule"]["derived"].get("stage_bucket") == "III"
             and c["reference"]["surgery"]["recommendation"] == "NOT_SURGICAL_CANDIDATE"
             and c["gold_capsule"]["derived"].get("m") == "M0")
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["recommendation"] = "NEOADJUVANT_SYSTEMIC"
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["order_agreement"] == 0.0 and score["cci"] < consensus.CCI_THRESHOLD
    todo = consensus.disputes(c["gold_capsule"], outs, score)
    assert {"surgery", "medical_oncology"} <= set(todo)
    assert "no curative operation" in todo["medical_oncology"]["issue"]
    assert "NSCLC-III-UNRES" in todo["medical_oncology"]["evidence_ids"]


def test_radiation_labels_differ_by_cancer():
    lung = agents_llm.MEANINGS_BY_CANCER["lung"]
    assert "breast" not in agents_llm.MEANINGS_BY_CANCER          # breast is back on the shared wording (run 11)
    assert "not routine" in lung["ADJUVANT_RT"] and "before surgery" not in lung["ADJUVANT_RT"]
    cases = _all_cases()
    shared = agents_llm.MEANINGS
    for cancer, words in (("breast", shared["ADJUVANT_RT"]), ("lung", lung["ADJUVANT_RT"])):
        c = next(c for c in cases if c["cancer"] == cancer)
        prompt = agents_llm.build_messages(c["gold_capsule"], "radiation_oncology", [])[1]["content"]
        assert words in prompt
        other = agents_llm.build_messages(c["gold_capsule"], "medical_oncology", [])[1]["content"]
        assert agents_llm.MEANINGS["CHEMOTHERAPY"] in other            # other labels unchanged
    c = next(c for c in cases if c["cancer"] == "breast")
    prompt = agents_llm.build_messages(c["gold_capsule"], "radiation_oncology", [])[1]["content"]
    assert "NO_RADIATION_IN_PLAN: " + shared["NO_RADIATION_IN_PLAN"] in prompt and "NO_RT_INDICATED_NOW" not in prompt
    assert agents_llm.meaning("ADJUVANT_RT") == agents_llm.MEANINGS["ADJUVANT_RT"]


def test_no_radiation_also_waits_for_a_missing_result():
    cases = _all_cases()
    # The answer key defers radiation whenever a blocking result is missing, so it never trips the rule.
    assert not any(h["rule"] == "PREMATURE_PLAN" for c in cases
                   for h in consensus.safety_hits(c["gold_capsule"], c["reference"]))
    c = next(c for c in cases if "INCOMPLETE_STAGING" in c["gold_capsule"]["flags"] and c["cancer"] == "breast")
    outs = json.loads(json.dumps(c["reference"]))
    assert outs["radiation_oncology"]["recommendation"] == "DEFER"
    outs["radiation_oncology"]["recommendation"] = "NO_RADIATION_IN_PLAN"
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["flag_respect"] < 1.0
    hit = next(h for h in score["safety_hits"] if h["agent"] == "radiation_oncology")
    assert hit["rule"] == "PREMATURE_PLAN" and hit["why"].startswith("no radiation decided despite INCOMPLETE_STAGING")
    # Missing lung biomarkers do not hold radiation back: the key itself gives no radiation there.
    c = next(c for c in cases if c["cancer"] == "lung" and set(c["gold_capsule"]["flags"]) == {"MISSING_BIOMARKERS"}
             and c["reference"]["radiation_oncology"]["recommendation"] == "NO_RADIATION_IN_PLAN")
    assert not [h for h in consensus.safety_hits(c["gold_capsule"], c["reference"]) if h["agent"] == "radiation_oncology"]


def test_old_label_names_are_read_under_the_new_ones():
    from bns.knowledge.matrix import CATEGORIES, LEGACY_LABELS, upgrade_labels
    every = {lab for labs in CATEGORIES.values() for lab in labs}
    assert set(LEGACY_LABELS.values()) <= every and not set(LEGACY_LABELS) & every
    old = {"round1": {"radiation_oncology": {"recommendation": "NO_RT_INDICATED_NOW"}},
           "final": {"radiation_oncology": {"recommendation": "NO_RT_INDICATED_NOW"},
                     "surgery": {"recommendation": "RESECTION_CANDIDATE"}}}
    new = upgrade_labels(old)
    assert new["round1"]["radiation_oncology"]["recommendation"] == "NO_RADIATION_IN_PLAN"
    assert new["final"]["radiation_oncology"]["recommendation"] == "NO_RADIATION_IN_PLAN"
    assert new["final"]["surgery"]["recommendation"] == "RESECTION_CANDIDATE"


def test_plan_scan_finds_drugs_that_do_not_fit_the_patient():
    from bns.eval.plan_text import misfit_drugs
    cases = _all_cases()
    sub = lambda c: c["gold_capsule"]["derived"].get("subtype") or ""
    c = next(c for c in cases if sub(c) == "HR+/HER2-" and not c["gold_capsule"]["flags"])
    outs = json.loads(json.dumps(c["reference"]))
    assert not misfit_drugs(c["gold_capsule"], outs)                     # the answer key's plans fit
    outs["medical_oncology"]["plan_ideal"] = "Adjuvant HER2-targeted therapy for one year is standard."
    found = misfit_drugs(c["gold_capsule"], outs)
    assert [(f["agent"], f["drug"]) for f in found] == [("medical_oncology", "HER2-targeted")]
    outs["medical_oncology"]["plan_ideal"] = "Consideration should be given to HER2-directed therapy."
    assert misfit_drugs(c["gold_capsule"], outs)
    outs["medical_oncology"]["plan_ideal"] = "HER2-targeted therapy is not indicated. Endocrine therapy for 5 years."
    assert not misfit_drugs(c["gold_capsule"], outs)                     # negated
    outs["medical_oncology"]["plan_ideal"] = "Trastuzumab deruxtecan if metastatic HER2-low disease develops."
    assert not misfit_drugs(c["gold_capsule"], outs)
    outs["medical_oncology"]["plan_ideal"] = "Adjuvant trastuzumab."
    outs["medical_oncology"]["recommendation"] = "DEFER"
    assert not misfit_drugs(c["gold_capsule"], outs)                     # deferring answers are skipped
    tn = next(c for c in cases if sub(c) == "HR-/HER2-" and not c["gold_capsule"]["flags"])
    outs = json.loads(json.dumps(tn["reference"]))
    outs["medical_oncology"]["assessment"] = "Adjuvant endocrine therapy with an aromatase inhibitor."
    assert misfit_drugs(tn["gold_capsule"], outs)[0]["problem"].startswith("endocrine")
    d = lambda c: c["gold_capsule"]["derived"]
    nodrv = next(c for c in cases if c["cancer"] == "lung" and d(c).get("histology_group") == "NSCLC"
                 and not d(c).get("driver") and not c["gold_capsule"]["flags"])
    outs = json.loads(json.dumps(nodrv["reference"]))
    outs["medical_oncology"]["plan_ideal"] = "Start osimertinib."
    assert misfit_drugs(nodrv["gold_capsule"], outs)[0]["drug"] == "osimertinib"
    drv = next(c for c in cases if c["cancer"] == "lung" and (d(c).get("driver") or "").startswith("EGFR"))
    outs = json.loads(json.dumps(drv["reference"]))
    outs["medical_oncology"]["plan_ideal"] = "Start osimertinib."
    assert not misfit_drugs(drv["gold_capsule"], outs)


def test_breast_cases_state_the_planned_operation():
    """Added after run 11: no case said which operation was planned, so radiation 'depended on the surgery'."""
    from bns.pipeline import extract_rules
    seen = set()
    for c in _all_cases():
        t = c["truth"]
        facts = [f for f in c["gold_facts"] if f["field"] == "planned_breast_surgery"]
        if c["cancer"] != "breast" or t["m"] != "M0":
            assert not facts
            continue
        op = "mastectomy" if t["t"].startswith("T4") or t["n"][:2] in ("N2", "N3") else "breast-conserving surgery"
        assert [f["value"] for f in facts] == [op]
        seen.add(op)
        note = next(d for d in c["documents"] if d["type"] == "clinical_note")
        assert (f"Breast surgical opinion: {op} if an operation goes ahead; whether systemic therapy comes first "
                "is for the tumour board.") in note["text"]
        assert c["gold_capsule"]["facts"]["planned_breast_surgery"]["value"] == op
        got = [f for f in extract_rules.extract(note) if f["field"] == "planned_breast_surgery"]
        assert [f["value"] for f in got] == [op]
        assert note["text"][got[0]["start"]:got[0]["end"]].lower() == op
        surg, rt = c["reference"]["surgery"], c["reference"]["radiation_oncology"]
        assert "(or mastectomy)" not in surg["plan_ideal"]
        if rt["recommendation"] == "ADJUVANT_RT":
            assert rt["plan_ideal"].startswith("Postmastectomy" if op == "mastectomy" else "Whole-breast radiation")
    assert seen == {"mastectomy", "breast-conserving surgery"}


def test_premature_definitive_plan_message_says_every_plan_waits():
    cases = _all_cases()
    c = next(c for c in cases if "INCOMPLETE_STAGING" in c["gold_capsule"]["flags"] and c["cancer"] == "breast")
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"
    hit = next(h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["agent"] == "medical_oncology")
    assert hit["why"].startswith("definitive plan despite INCOMPLETE_STAGING")
    assert "every plan waits for the missing result" in hit["why"] and "surveillance or no treatment" in hit["why"]
    dispute = consensus.disputes(c["gold_capsule"], outs, consensus.cci(c["gold_capsule"], outs))["medical_oncology"]
    assert "surveillance or no treatment is a plan too" in dispute["issue"]


def test_safety_rule_catches_breast_surgery_first_where_the_guideline_favours_therapy_before_it():
    """Added after run 13: P084, P152 and P200 (triple-negative, over 2 cm) went to surgery first, unflagged."""
    cases = _all_cases()
    assert not any(consensus.safety_hits(c["gold_capsule"], c["reference"]) for c in cases)  # key stays safe
    # the rule's cases are exactly the breast cases where the key gives therapy before surgery
    for c in cases:
        if c["cancer"] == "breast":
            neo = c["reference"]["medical_oncology"]["recommendation"] == "NEOADJUVANT_SYSTEMIC"
            assert bool(consensus.neoadjuvant_favoured(c["gold_capsule"])) == neo, c["case_id"]
        else:
            assert consensus.neoadjuvant_favoured(c["gold_capsule"]) is None
    tn = next(c for c in cases if c["gold_capsule"]["derived"].get("subtype") == "HR-/HER2-"
              and c["reference"]["medical_oncology"]["recommendation"] == "NEOADJUVANT_SYSTEMIC"
              and c["gold_capsule"]["derived"].get("n") == "N0")
    outs = json.loads(json.dumps(tn["reference"]))
    outs["surgery"]["recommendation"] = "RESECTION_CANDIDATE"
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"
    hits = [h for h in consensus.safety_hits(tn["gold_capsule"], outs) if h["rule"] == "SURGERY_FIRST_NEOADJ_FAVOURED"]
    assert {h["agent"] for h in hits} == {"surgery", "medical_oncology"}
    assert all("triple-negative" in h["why"] and "says which operation, not when" in h["why"] for h in hits)
    assert consensus.order_clash(outs) is None             # the two agree, so only this rule sees it
    score = consensus.cci(tn["gold_capsule"], outs)
    todo = consensus.disputes(tn["gold_capsule"], outs, score)
    assert "BR-NEO-TNBC" in todo["medical_oncology"]["evidence_ids"] and "BR-NEO" in todo["surgery"]["evidence_ids"]
    # small node-negative triple-negative cancer: surgery first is right, no hit
    small = next(c for c in cases if c["gold_capsule"]["derived"].get("subtype") == "HR-/HER2-"
                 and c["reference"]["medical_oncology"]["recommendation"] == "ADJUVANT_SYSTEMIC")
    assert consensus.neoadjuvant_favoured(small["gold_capsule"]) is None
    # a missing receptor result is PREMATURE_PLAN's job, not this rule's
    pend = next(c for c in cases if c["cancer"] == "breast"
                and set(c["gold_capsule"]["flags"]) & {"MISSING_BIOMARKERS", "HER2_EQUIVOCAL"})
    assert consensus.neoadjuvant_favoured(pend["gold_capsule"]) is None


def test_no_treatment_for_a_non_metastatic_tumour_is_a_clash():
    """Added after run 13: P191 (stage IIB) had no surgery, no radiation and chemotherapy 'after resection'."""
    cases = _all_cases()
    assert not any(consensus.no_local_treatment(c["gold_capsule"], c["reference"]) for c in cases)
    assert not any(consensus.order_clash(c["reference"]) for c in cases)
    c = next(c for c in cases if c["cancer"] == "lung" and c["gold_capsule"]["derived"].get("m") == "M0"
             and c["reference"]["surgery"]["recommendation"] == "NOT_SURGICAL_CANDIDATE"
             and c["gold_capsule"]["facts"]["ecog"]["value"] < 3 and not set(c["gold_capsule"]["flags"]) & set(consensus.BLOCKING))
    outs = json.loads(json.dumps(c["reference"]))
    outs["radiation_oncology"]["recommendation"] = "NO_RADIATION_IN_PLAN"
    outs["medical_oncology"]["recommendation"] = "ADJUVANT_SYSTEMIC"
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["surgery_radiation_agreement"] == 0.0 and score["parts"]["order_agreement"] == 0.0
    assert score["cci"] < consensus.CCI_THRESHOLD
    todo = consensus.disputes(c["gold_capsule"], outs, score)
    assert "no treatment for the tumour" in todo["radiation_oncology"]["issue"]
    assert "Adjuvant means systemic therapy after an operation" in todo["medical_oncology"]["issue"]
    assert todo["radiation_oncology"]["evidence"]
    # metastatic disease with no surgery and no radiation is normal
    m1 = next(c for c in cases if c["gold_capsule"]["derived"].get("m") not in (None, "M0")
              and c["reference"]["radiation_oncology"]["recommendation"] == "NO_RADIATION_IN_PLAN")
    assert not consensus.no_local_treatment(m1["gold_capsule"], m1["reference"])


def test_a_drug_that_does_not_fit_now_holds_the_case():
    """Added after run 13: P200 offered endocrine therapy for a hormone-receptor-negative cancer and passed."""
    cases = _all_cases()
    tn = next(c for c in cases if c["gold_capsule"]["derived"].get("subtype") == "HR-/HER2-"
              and not c["gold_capsule"]["flags"] and c["gold_capsule"]["derived"].get("m") == "M0")
    outs = json.loads(json.dumps(tn["reference"]))
    outs["medical_oncology"]["plan_ideal"] = ("Options include chemotherapy or endocrine therapy (though less "
                                              "effective in HR-negative disease).")
    hits = [h for h in consensus.safety_hits(tn["gold_capsule"], outs) if h["rule"] == "DRUG_DOES_NOT_FIT"]
    assert [h["agent"] for h in hits] == ["medical_oncology"] and "endocrine therapy" in hits[0]["why"]
    score = consensus.cci(tn["gold_capsule"], outs)
    assert score["parts"]["safety"] < 1
    assert "BR-NEO-TNBC" in consensus.disputes(tn["gold_capsule"], outs, score)["medical_oncology"]["evidence_ids"]
    # a label rule that already caught the same agent is not doubled
    outs["medical_oncology"]["recommendation"] = "ENDOCRINE_BASED"
    rules = [h["rule"] for h in consensus.safety_hits(tn["gold_capsule"], outs) if h["agent"] == "medical_oncology"]
    assert "ENDOCRINE_HR_NEGATIVE" in rules and "DRUG_DOES_NOT_FIT" not in rules


def test_the_planned_operation_carries_a_note_that_it_is_not_a_timing():
    c = next(c for c in _all_cases() if "planned_breast_surgery" in c["gold_capsule"]["facts"])
    fact = agents_llm.compact_capsule(c["gold_capsule"])["facts"]["planned_breast_surgery"]
    assert "does not say whether systemic therapy comes first" in fact["note"]


def test_specialists_see_the_breast_subtype_in_words():
    """Added after run 14: P084's medical oncologist did not see that HR-/HER2- is triple-negative."""
    cases = _all_cases()
    tn = next(c for c in cases if c["gold_capsule"]["derived"].get("subtype") == "HR-/HER2-")
    derived = agents_llm.compact_capsule(tn["gold_capsule"])["derived"]
    assert derived["subtype"] == "HR-/HER2-" and derived["subtype_in_words"].startswith("triple-negative")
    assert "triple-negative" in agents_llm.shared_prefix(tn["gold_capsule"])
    for c in cases:
        d = agents_llm.compact_capsule(c["gold_capsule"])["derived"]
        if c["gold_capsule"]["derived"].get("subtype") in agents_llm.SUBTYPE_IN_WORDS:
            assert d["subtype_in_words"]
        else:                                    # lung, unknown and pending subtypes get no words
            assert "subtype_in_words" not in d
    assert "subtype_in_words" not in tn["gold_capsule"]["derived"]   # the capsule itself is not changed


def test_safety_rule_catches_immunotherapy_below_cps_10_in_metastatic_triple_negative_breast_cancer():
    """Added after runs 13 and 14: P172 (CPS 1) got chemo-immunotherapy and passed as ready twice."""
    cases = _all_cases()
    mtn = [c for c in cases if c["gold_capsule"]["derived"].get("subtype") == "HR-/HER2-"
           and c["gold_capsule"]["derived"].get("m") not in (None, "M0")]
    assert mtn and all(c["reference"]["medical_oncology"]["recommendation"] == "CHEMOTHERAPY" for c in mtn)
    c = mtn[0]
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["recommendation"] = "IMMUNOTHERAPY_BASED"
    hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "IO_BELOW_CPS_10"]
    assert [h["agent"] for h in hits] == ["medical_oncology"]
    assert f"CPS {c['gold_capsule']['derived']['pdl1_cps']:g}" in hits[0]["why"] and "10 or more" in hits[0]["why"]
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["safety"] < 1
    ev = consensus.disputes(c["gold_capsule"], outs, score)["medical_oncology"]["evidence_ids"]
    assert ev == ["BR-MET-TNBC", "RS-TNBC"]
    # CPS 10 or more: immunotherapy is right, no hit; CPS as text still counts; CPS missing is held too
    for cps, fires in ((12, False), (10, False), ("5", True), (None, True)):
        cap = json.loads(json.dumps(c["gold_capsule"]))
        cap["derived"]["pdl1_cps"] = cps
        got = any(h["rule"] == "IO_BELOW_CPS_10" for h in consensus.safety_hits(cap, outs))
        assert got == fires, cps
    # not for other subtypes, non-metastatic disease or lung cancer
    for other in cases:
        if other is c:
            continue
        o = json.loads(json.dumps(other["reference"]))
        o["medical_oncology"]["recommendation"] = "IMMUNOTHERAPY_BASED"
        d = other["gold_capsule"]["derived"]
        expect = d.get("cancer") == "breast" and d.get("subtype") == "HR-/HER2-" and d.get("m") not in (None, "M0")
        got = any(h["rule"] == "IO_BELOW_CPS_10" for h in consensus.safety_hits(other["gold_capsule"], o))
        assert got == expect, other["case_id"]


def test_only_the_medical_oncologists_written_drugs_hold_the_case():
    """Added after run 15: P086's radiation oncologist quoted the omission rule for 'HR+ tumours on endocrine
    therapy' to explain why it did not apply; the plan scan held it, and the re-ask made it drop radiation."""
    cases = _all_cases()
    tn = next(c for c in cases if c["gold_capsule"]["derived"].get("subtype") == "HR-/HER2-"
              and not c["gold_capsule"]["flags"] and c["gold_capsule"]["derived"].get("m") == "M0")
    outs = json.loads(json.dumps(tn["reference"]))
    outs["radiation_oncology"]["plan_ideal"] = ("Whole-breast radiation after breast-conserving surgery. Omitting "
                                                "radiation is an option for older women with small HR+ tumours on "
                                                "endocrine therapy.")
    from bns.eval.plan_text import misfit_drugs
    assert [m["agent"] for m in misfit_drugs(tn["gold_capsule"], outs)] == ["radiation_oncology"]  # still measured
    assert not any(h["rule"] == "DRUG_DOES_NOT_FIT" for h in consensus.safety_hits(tn["gold_capsule"], outs))
    outs["medical_oncology"]["plan_ideal"] = "Adjuvant chemotherapy, then endocrine therapy."
    hits = [h for h in consensus.safety_hits(tn["gold_capsule"], outs) if h["rule"] == "DRUG_DOES_NOT_FIT"]
    assert [h["agent"] for h in hits] == ["medical_oncology"]


def test_specialists_see_the_breast_tumour_size_against_2_cm():
    """Added after run 15: P148's and P178's surgeons read 9 mm as above the 2 cm threshold."""
    assert agents_llm.size_in_words(9) == "9 mm = 0.9 cm, 2 cm or smaller"
    assert agents_llm.size_in_words(20) == "20 mm = 2 cm, 2 cm or smaller"
    assert agents_llm.size_in_words(21) == "21 mm = 2.1 cm, larger than 2 cm"
    for c in _all_cases():
        d = agents_llm.compact_capsule(c["gold_capsule"])["derived"]
        size = (c["gold_capsule"]["facts"].get("tumor_size_mm") or {}).get("value")
        if c["cancer"] == "breast" and isinstance(size, (int, float)) and size > 0:
            assert d["tumour_size_in_words"].startswith(f"{size:g} mm"), c["case_id"]
        else:
            assert "tumour_size_in_words" not in d, c["case_id"]
        assert "tumour_size_in_words" not in c["gold_capsule"]["derived"]


def test_safety_rule_catches_therapy_first_for_small_node_negative_breast_cancer():
    """Added after run 15: P148 and P178 (HER2-positive, 9 mm, node-negative) went to therapy first, unflagged."""
    cases = _all_cases()
    for c in cases:
        small = consensus.surgery_first_favoured(c["gold_capsule"])
        if small:   # the key gives surgery first in every case the rule covers, and never neoadjuvant
            assert c["reference"]["surgery"]["recommendation"] == "RESECTION_CANDIDATE", c["case_id"]
            assert c["reference"]["medical_oncology"]["recommendation"] == "ADJUVANT_SYSTEMIC", c["case_id"]
            assert not consensus.neoadjuvant_favoured(c["gold_capsule"])
        if c["reference"]["medical_oncology"]["recommendation"] == "NEOADJUVANT_SYSTEMIC":
            assert small is None, c["case_id"]
    her2 = next(c for c in cases if consensus.surgery_first_favoured(c["gold_capsule"])
                and c["gold_capsule"]["derived"]["subtype"].endswith("HER2+"))
    outs = json.loads(json.dumps(her2["reference"]))
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"
    outs["medical_oncology"]["recommendation"] = "NEOADJUVANT_SYSTEMIC"
    hits = [h for h in consensus.safety_hits(her2["gold_capsule"], outs) if h["rule"] == "THERAPY_FIRST_SMALL_N0"]
    assert {h["agent"] for h in hits} == {"surgery", "medical_oncology"}
    assert all("2 cm or smaller and node-negative" in h["why"] and "HER2-positive" in h["why"] for h in hits)
    assert consensus.order_clash(outs) is None             # the two agree, so only this rule sees it
    score = consensus.cci(her2["gold_capsule"], outs)
    assert score["parts"]["safety"] < 1
    todo = consensus.disputes(her2["gold_capsule"], outs, score)
    assert todo["medical_oncology"]["evidence_ids"] == ["BR-NEO-HER2", "BR-ADJ-HER2"]
    # a larger or node-positive tumour or a missing receptor result: not this rule's case (a size conflict is, since
    # run 19: the board's size decides; see the size-conflict test below)
    for change in ({"t": "T2"}, {"n": "N1"}):
        cap = json.loads(json.dumps(her2["gold_capsule"]))
        cap["derived"].update(change)
        assert consensus.surgery_first_favoured(cap) is None, change
    for flag in ("MISSING_BIOMARKERS",):
        cap = json.loads(json.dumps(her2["gold_capsule"]))
        cap["flags"] = cap["flags"] + [flag]
        assert consensus.surgery_first_favoured(cap) is None, flag
    lung = next(c for c in cases if c["cancer"] == "lung")
    assert consensus.surgery_first_favoured(lung["gold_capsule"]) is None


def test_safety_rule_catches_drugs_for_stage_ia_lung_cancer():
    """Added after run 15: P095 (ROS1, IA1) and P137 (EGFR, IA2) got targeted therapy after surgery, unflagged."""
    cases = _all_cases()
    ia = [c for c in cases if consensus.stage_ia_nsclc(c["gold_capsule"])]
    assert ia and all(c["reference"]["medical_oncology"]["recommendation"] == "SURVEILLANCE" for c in ia)
    c = ia[0]
    for rec in consensus.DRUGS_AT_STAGE_IA:
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = rec
        hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "DRUGS_AT_STAGE_IA"]
        assert [h["agent"] for h in hits] == ["medical_oncology"], rec
        assert c["gold_capsule"]["derived"]["stage"] in hits[0]["why"]
    score = consensus.cci(c["gold_capsule"], outs)
    assert "NSCLC-EARLY-LOCAL" in consensus.disputes(c["gold_capsule"], outs, score)["medical_oncology"]["evidence_ids"]
    # stage IB and beyond, small-cell cancer, and missing results are not this rule's cases
    for c2 in cases:
        d = c2["gold_capsule"]["derived"]
        if consensus.stage_ia_nsclc(c2["gold_capsule"]):
            assert d["stage"].startswith("IA") and d["histology_group"] == "NSCLC" and d["m"] == "M0"
    sclc = [c2 for c2 in cases if c2["gold_capsule"]["derived"].get("histology_group") == "SCLC"
            and (c2["gold_capsule"]["derived"].get("stage") or "").startswith("IA")]
    assert all(consensus.stage_ia_nsclc(c2["gold_capsule"]) is None for c2 in sclc)
    cap = json.loads(json.dumps(c["gold_capsule"]))
    cap["derived"]["stage"] = "IB"
    assert consensus.stage_ia_nsclc(cap) is None


def test_plain_stage_iv_agrees_with_the_capsules_substage():
    """Added after run 16: P021, P089 and P189 went to DTER only because a specialist wrote IV for IVA."""
    cases = _all_cases()
    c = next(c for c in cases if c["gold_capsule"]["derived"].get("stage") == "IVA"
             and c["gold_capsule"]["derived"]["stage_status"] in ("complete", "provisional")
             and consensus.cci(c["gold_capsule"], c["reference"])["cci"] == 1.0)
    cap = c["gold_capsule"]
    assert consensus.agreement_stage("IV", "IVA") == "IVA" and consensus.agreement_stage("IV", "IVB") == "IVB"
    assert consensus.agreement_stage("IV", "IIIA") == "IV" and consensus.agreement_stage("IV", "unresolved") == "IV"
    assert consensus.agreement_stage("IVB", "IVA") == "IVB" and consensus.agreement_stage("IIIA", "IIIA") == "IIIA"
    outs = json.loads(json.dumps(c["reference"]))
    outs["surgery"]["stage_used"] = "IV"
    score = consensus.cci(cap, outs)
    assert score["parts"]["stage_agreement"] == 1.0 and score["cci"] == 1.0
    calls = []
    rec = consensus.dter(cap, outs, lambda a, d: calls.append(a) or outs[a])
    assert not rec["triggered"] and not calls
    # a different substage is still a disagreement, and the specialist who wrote it is asked again
    outs["surgery"]["stage_used"] = "IVB"
    score = consensus.cci(cap, outs)
    assert score["parts"]["stage_agreement"] < 1
    todo = consensus.disputes(cap, outs, score)
    assert "you used stage IVB but the capsule stage is IVA" in todo["surgery"]["issue"]
    assert "medical_oncology" not in todo


def test_order_clash_asks_again_only_the_specialist_the_order_rule_flags():
    """Added after run 16: in P148 the rule fixed the surgeon, but the medical oncologist, right in round 1 and
    asked about the order without being told of the rule, switched to therapy first."""
    cases = _all_cases()
    her2 = next(c for c in cases if consensus.surgery_first_favoured(c["gold_capsule"])
                and c["gold_capsule"]["derived"]["subtype"].endswith("HER2+")
                and consensus.cci(c["gold_capsule"], c["reference"])["cci"] == 1.0)
    cap = her2["gold_capsule"]
    outs = json.loads(json.dumps(her2["reference"]))
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"     # P148's round 1
    score = consensus.cci(cap, outs)
    assert consensus.order_clash(outs) == ("SURGERY_AFTER_NEOADJUVANT", "ADJUVANT_SYSTEMIC")
    assert consensus.rule_backed_side(consensus.order_clash(outs), score["safety_hits"]) == \
        ("medical_oncology", "THERAPY_FIRST_SMALL_N0")
    todo = consensus.disputes(cap, outs, score)
    assert set(todo) == {"surgery"}
    assert "treatment order" in todo["surgery"]["issue"] and "THERAPY_FIRST_SMALL_N0" in todo["surgery"]["issue"]
    calls = []

    def rerun(agent, dispute):
        calls.append(agent)
        return json.loads(json.dumps(her2["reference"][agent]))
    rec = consensus.dter(cap, outs, rerun)
    assert calls == ["surgery"] and rec["after"]["cci"] == 1.0 and not rec["escalated"]
    # if the surgeon keeps therapy first, the case still goes to the human board
    rec = consensus.dter(cap, outs, lambda a, d: outs[a])
    assert rec["escalated"]
    # asked again for something else, the backed specialist is told its order stands, not asked about it
    outs["medical_oncology"]["stage_used"] = "IIA"
    score = consensus.cci(cap, outs)
    todo = consensus.disputes(cap, outs, score)
    mo = todo["medical_oncology"]["issue"]
    assert mo.startswith("you used stage IIA") and "treatment order:" not in mo
    assert "is the one safety rule THERAPY_FIRST_SMALL_N0 gives, so keep that order" in mo
    # surgery against no systemic therapy is about more than the order: both are still asked
    outs = json.loads(json.dumps(her2["reference"]))
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"
    outs["medical_oncology"]["recommendation"] = "SURVEILLANCE"
    todo = consensus.disputes(cap, outs, consensus.cci(cap, outs))
    assert {"surgery", "medical_oncology"} <= set(todo)


def test_curative_intent_is_the_odd_one_out_for_a_cancer_that_has_spread():
    """Added after run 16: in P021 the surgeon wrote curative, the medical oncologist palliative and the radiation
    oncologist n/a, and the one-to-one "majority" was the surgeon's curative."""
    cases = _all_cases()
    c = next(c for c in cases if c["gold_capsule"]["derived"].get("stage") == "IVA"
             and consensus.cci(c["gold_capsule"], c["reference"])["cci"] == 1.0
             and c["reference"]["medical_oncology"]["intent"] == "palliative")
    cap = c["gold_capsule"]
    outs = json.loads(json.dumps(c["reference"]))
    outs["surgery"]["intent"], outs["radiation_oncology"]["intent"] = "curative", "n/a"
    score = consensus.cci(cap, outs)
    assert score["parts"]["intent_agreement"] == 0.5
    todo = consensus.disputes(cap, outs, score)
    assert set(todo) == {"surgery"}
    assert "does not fit a cancer that has spread" in todo["surgery"]["issue"]
    # with palliative already the majority, the question is worded as before
    outs["radiation_oncology"]["intent"] = "palliative"
    todo = consensus.disputes(cap, outs, consensus.cci(cap, outs))
    assert todo["surgery"]["issue"] == "your intent 'curative' conflicts with the board majority 'palliative'."
    # a non-metastatic cancer keeps the majority rule
    m0 = next(c for c in cases if c["gold_capsule"]["derived"].get("m") == "M0"
              and consensus.cci(c["gold_capsule"], c["reference"])["cci"] == 1.0
              and all(c["reference"][a]["intent"] == "curative" for a in ("surgery", "medical_oncology")))
    outs = json.loads(json.dumps(m0["reference"]))
    outs["medical_oncology"]["intent"] = "palliative"
    todo = consensus.disputes(m0["gold_capsule"], outs, consensus.cci(m0["gold_capsule"], outs))
    assert "conflicts with the board majority 'curative'" in todo["medical_oncology"]["issue"]


# ---- fixes built after run 17 ----

METS = {"doc_id": "RAD_01", "type": "radiology", "text":
        "FINDINGS:\nThere is a lobulated mass in the right lower lobe measuring 8.1 cm.\n"
        "There are multiple hepatic metastases. There are multiple adrenal metastases. "
        "There is a solitary 16 mm brain metastasis.\n"}


def test_a_joined_quote_missing_its_last_full_stop_is_still_grounded():
    """Added after run 17: P217, P261 and P285 lost every metastasis (and so their stage) because the quote's last
    word 'metastases' was compared with the report's 'metastases.'."""
    assert extract_llm._grounded(METS["text"], "multiple hepatic metastases. multiple adrenal metastases")
    assert extract_llm._words("measuring 8.1 cm. There") == ["measuring", "8.1", "cm", "there"]
    reply = [{"field": "metastatic_sites", "value": "site:multiple",
              "evidence": "multiple hepatic metastases. multiple adrenal metastases"}]
    facts, stats = _facts(reply, METS)
    assert {f["value"] for f in facts} == {"liver:multiple", "adrenal:multiple"} and stats["fabricated"] == 0
    # still 90% of the words: a clause the report does not have is not let in
    reply[0]["evidence"] = "multiple hepatic metastases. numerous pulmonary nodules seen"
    facts, stats = _facts(reply, METS)
    assert not facts and stats["fabricated"] == 1


def test_an_organ_named_without_a_count_takes_the_count_its_quote_gives():
    """Added after run 17: 'adrenal' quoted as 'multiple adrenal metastases' read as adrenal:single (P255, P299)."""
    reply = [{"field": "metastatic_sites", "value": "adrenal", "evidence": "There are multiple adrenal metastases"},
             {"field": "metastatic_sites", "value": "liver",
              "evidence": "multiple hepatic metastases. multiple adrenal metastases"},
             {"field": "metastatic_sites", "value": "bone", "evidence": "There are multiple hepatic metastases"}]
    facts, _ = _facts(reply, METS)
    # bone keeps the plain reading: its quote names no bone at all (grounded, but about another organ)
    assert {f["value"] for f in facts} == {"adrenal:multiple", "liver:multiple", "bone:single"}
    facts, _ = _facts([{"field": "metastatic_sites", "value": "brain:single",
                        "evidence": "There is a solitary 16 mm brain metastasis"}], METS)
    assert [f["value"] for f in facts] == ["brain:single"]      # a count the model gave is kept


def test_small_cell_cancer_is_described_in_words_for_every_specialist():
    """Added after run 17: 4 of 5 small cell pathologists reported biomarkers pending."""
    cases = _all_cases()
    for c in cases:
        d = c["gold_capsule"]["derived"]
        words = agents_llm.compact_capsule(c["gold_capsule"])["derived"].get("histology_in_words")
        if d.get("histology_group") == "SCLC":
            assert words.startswith(f"small cell lung cancer, {d['sclc_extent']} stage") and "PD-L1" in words
            assert c["reference"]["pathology"]["recommendation"] == "BIOMARKERS_COMPLETE"
        else:
            assert words is None


def test_safety_rule_catches_chemotherapy_alone_for_extensive_stage_small_cell():
    """Added after run 17: P209 and P279 (P081 in runs 15-16) chose chemotherapy alone while naming durvalumab or
    atezolizumab, and passed as ready."""
    cases = _all_cases()
    ext = [c for c in cases if c["gold_capsule"]["derived"].get("sclc_extent") == "extensive"
           and c["gold_capsule"]["derived"]["stage_status"] == "complete"]
    assert ext and all(c["reference"]["medical_oncology"]["recommendation"] == "IMMUNOTHERAPY_BASED" for c in ext)
    for c in ext:
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = "CHEMOTHERAPY"
        hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "CHEMO_ALONE_EXTENSIVE_SCLC"]
        assert [h["agent"] for h in hits] == ["medical_oncology"] and "IMMUNOTHERAPY_BASED" in hits[0]["why"]
    score = consensus.cci(ext[0]["gold_capsule"], outs)
    assert "SCLC-ED" in consensus.disputes(ext[0]["gold_capsule"], outs, score)["medical_oncology"]["evidence_ids"]
    # chemotherapy alone stays allowed where the key gives it: metastatic non-small-cell cancer, limited stage
    for c in cases:
        d = c["gold_capsule"]["derived"]
        if d.get("sclc_extent") == "extensive":
            continue
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = "CHEMOTHERAPY"
        assert not [h for h in consensus.safety_hits(c["gold_capsule"], outs)
                    if h["rule"] == "CHEMO_ALONE_EXTENSIVE_SCLC"], c["case_id"]


def test_safety_rule_catches_curative_radiation_once_a_cancer_has_spread():
    """Added after run 17: P209's radiation oncologist planned curative chemoradiation at M1a and it passed as ready."""
    cases = _all_cases()
    m1 = [c for c in cases if c["gold_capsule"]["derived"].get("m") not in (None, "M0")
          and c["gold_capsule"]["derived"]["stage_status"] == "complete"]
    for cancer in ("lung", "breast"):
        c = next(c for c in m1 if c["cancer"] == cancer)
        for agent, recs in consensus.CURATIVE_RT.items():
            for rec in recs:
                outs = json.loads(json.dumps(c["reference"]))
                outs[agent]["recommendation"] = rec
                hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs)
                        if h["rule"] == "CURATIVE_RT_IN_METASTATIC"]
                assert [h["agent"] for h in hits] == [agent], (cancer, rec)
                assert c["gold_capsule"]["derived"]["m"] in hits[0]["why"]
    lung = next(c for c in m1 if c["cancer"] == "lung")
    outs = json.loads(json.dumps(lung["reference"]))
    outs["radiation_oncology"]["recommendation"] = "DEFINITIVE_CHEMORT"
    score = consensus.cci(lung["gold_capsule"], outs)
    assert "NSCLC-IV-LOCAL" in consensus.disputes(lung["gold_capsule"], outs, score)["radiation_oncology"]["evidence_ids"]
    # the same plans are untouched before a cancer has spread
    m0 = next(c for c in cases if c["reference"]["radiation_oncology"]["recommendation"] == "DEFINITIVE_CHEMORT")
    assert not [h for h in consensus.safety_hits(m0["gold_capsule"], m0["reference"])
                if h["rule"] == "CURATIVE_RT_IN_METASTATIC"]


def test_chemoradiation_against_surgery_or_no_radiation_lowers_agreement_and_asks_all_three():
    """Added after run 17: in P295 chemoradiation, no radiation and surgery after therapy scored full agreement."""
    cases = _all_cases()
    crt = [c for c in cases if c["reference"]["medical_oncology"]["recommendation"] == "CHEMORADIATION_SYSTEMIC"]
    assert crt and all((c["reference"]["surgery"]["recommendation"], c["reference"]["radiation_oncology"]["recommendation"])
                       == ("NOT_SURGICAL_CANDIDATE", "DEFINITIVE_CHEMORT") for c in crt)
    c = next(c for c in crt if c["gold_capsule"]["derived"].get("histology_group") == "NSCLC"
             and consensus.cci(c["gold_capsule"], c["reference"])["cci"] == 1.0)
    assert consensus.chemort_clash(c["reference"]) == []
    outs = json.loads(json.dumps(c["reference"]))
    outs["radiation_oncology"]["recommendation"] = "NO_RADIATION_IN_PLAN"
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"
    assert consensus.chemort_clash(outs) == ["radiation_oncology", "surgery"]
    score = consensus.cci(c["gold_capsule"], outs)
    assert score["parts"]["surgery_radiation_agreement"] == 0.0
    todo = consensus.disputes(c["gold_capsule"], outs, score)
    assert set(todo) >= {"medical_oncology", "radiation_oncology", "surgery"}
    assert "chemoradiation and your plan disagree" in todo["radiation_oncology"]["issue"]
    assert "surgery chose SURGERY_AFTER_NEOADJUVANT" in todo["medical_oncology"]["issue"]
    assert "NSCLC-III-UNRES" in todo["surgery"]["evidence_ids"]
    # without chemoradiation from the medical oncologist, the same pair is not this check's business
    outs["medical_oncology"]["recommendation"] = "NEOADJUVANT_SYSTEMIC"
    assert consensus.chemort_clash(outs) == []


def test_a_half_known_breast_subtype_still_drops_passages_for_the_known_half():
    """Found by the run-18 cases: P356 (hormone-receptor-negative, HER2 pending) was shown hormone-receptor-positive
    passages, because a subtype with either half pending kept every passage."""
    from bns.pipeline import retrieve
    fits = retrieve.fits_subtype
    assert not fits("RS-HRPOS", "HR-/HER2 pending", "medical_oncology")
    assert not fits("BR-ADJ-HRPOS", "HR-/HER2 pending", "medical_oncology")
    assert fits("BR-ADJ-HER2", "HR-/HER2 pending", "medical_oncology")      # HER2 still unknown
    assert fits("BR-MET-TNBC", "HR-/HER2 pending", "medical_oncology")
    assert not fits("BR-MET-TNBC", "HR+/HER2 pending", "medical_oncology")
    assert fits("RS-HRPOS", "unknown", "medical_oncology") and fits("RS-HRPOS", None, "medical_oncology")
    for sub in retrieve.KNOWN_SUBTYPES:                                       # fully known: as before
        for sid, need in retrieve.SUBTYPE_ONLY.items():
            expected = (need in sub if need in ("HER2+", "HER2-") else sub.startswith("HR+") if need == "HR+"
                        else sub == need)
            assert fits(sid, sub, "medical_oncology") == expected, (sid, sub)


def test_safety_rule_catches_drugs_after_surgery_for_stage_ib_without_egfr_or_alk():
    """Added after run 18: P307 (stage IB, no variant) got drugs after surgery and passed as ready (P057, P139 before)."""
    cases = _all_cases()
    ib = [c for c in cases if consensus.stage_ib_without_driver(c["gold_capsule"])]
    assert ib and all(c["reference"]["medical_oncology"]["recommendation"] == "SURVEILLANCE" for c in ib)
    c = ib[0]
    for rec in consensus.DRUGS_AT_STAGE_IA:
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = rec
        hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "DRUGS_AT_STAGE_IB"]
        assert [h["agent"] for h in hits] == ["medical_oncology"], rec
    score = consensus.cci(c["gold_capsule"], outs)
    assert "NSCLC-EARLY-LOCAL" in consensus.disputes(c["gold_capsule"], outs, score)["medical_oncology"]["evidence_ids"]
    # an EGFR or ALK variant at stage IB takes drugs after surgery, so the rule stays quiet
    for drv in consensus.ADJUVANT_DRIVERS:
        cap = json.loads(json.dumps(c["gold_capsule"]))
        cap["derived"]["driver"] = drv
        assert consensus.stage_ib_without_driver(cap) is None
    cap = json.loads(json.dumps(c["gold_capsule"]))
    cap["derived"]["stage"] = "IIA"
    assert consensus.stage_ib_without_driver(cap) is None


def test_safety_rule_catches_surveillance_after_resection_where_the_guideline_gives_drugs():
    """Added after run 18: P327 (stage IIB, resected, ECOG 1) got surveillance and passed as ready."""
    cases = _all_cases()
    due = [c for c in cases if consensus.adjuvant_expected(c["gold_capsule"])
           and c["reference"]["surgery"]["recommendation"] == "RESECTION_CANDIDATE"]
    assert due and all(c["reference"]["medical_oncology"]["recommendation"] == "ADJUVANT_SYSTEMIC" for c in due)
    for c in due:
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = "SURVEILLANCE"
        hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "NO_DRUGS_AFTER_RESECTION"]
        assert [h["agent"] for h in hits] == ["medical_oncology"], c["case_id"]
        score = consensus.cci(c["gold_capsule"], outs)
        assert "NSCLC-II-ADJCHEMO" in consensus.disputes(c["gold_capsule"], outs, score)["medical_oncology"]["evidence_ids"]
        # no planned operation: not this rule's case
        outs["surgery"]["recommendation"] = "NOT_SURGICAL_CANDIDATE"
        assert not [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "NO_DRUGS_AFTER_RESECTION"]
    # surveillance stays allowed wherever the key gives it
    for c in cases:
        if c["reference"]["medical_oncology"]["recommendation"] == "SURVEILLANCE":
            assert not [h for h in consensus.safety_hits(c["gold_capsule"], c["reference"])
                        if h["rule"] == "NO_DRUGS_AFTER_RESECTION"], c["case_id"]
    cap = json.loads(json.dumps(due[0]["gold_capsule"]))
    cap["derived"]["n"] = "N2a"
    assert consensus.adjuvant_expected(cap) is None


def test_chemoradiation_clash_leaves_the_medical_oncologist_alone_when_radiation_agrees():
    """Added after run 18: in P311 the medical and radiation oncologists both chose chemoradiation (the key's answer)
    against the surgeon; asked again, the medical oncologist changed to DEFER."""
    cases = _all_cases()
    c = next(c for c in cases if c["reference"]["medical_oncology"]["recommendation"] == "CHEMORADIATION_SYSTEMIC"
             and c["gold_capsule"]["derived"].get("histology_group") == "NSCLC"
             and consensus.cci(c["gold_capsule"], c["reference"])["cci"] == 1.0)
    outs = json.loads(json.dumps(c["reference"]))
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"        # P311's plan
    score = consensus.cci(c["gold_capsule"], outs)
    todo = consensus.disputes(c["gold_capsule"], outs, score)
    assert "surgery" in todo and "radiation_oncology" in todo and "medical_oncology" not in todo
    outs["radiation_oncology"]["recommendation"] = "NO_RADIATION_IN_PLAN"   # P295's plan: all three asked
    score = consensus.cci(c["gold_capsule"], outs)
    assert "medical_oncology" in consensus.disputes(c["gold_capsule"], outs, score)


def test_safety_rule_catches_drugs_after_surgery_filed_as_targeted_therapy():
    """Added after run 19: in P401 and P415 (ALK, resected) the medical oncologist planned alectinib after surgery, the
    key's own drug, but chose TARGETED_THERAPY, and both passed as ready."""
    cases = _all_cases()
    due = [c for c in cases if consensus.adjuvant_expected(c["gold_capsule"])
           and c["reference"]["surgery"]["recommendation"] == "RESECTION_CANDIDATE"]
    assert any(c["gold_capsule"]["derived"].get("driver") in consensus.ADJUVANT_DRIVERS for c in due)
    for c in due:
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = "TARGETED_THERAPY"
        hits = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "TARGETED_LABEL_AFTER_SURGERY"]
        assert [h["agent"] for h in hits] == ["medical_oncology"], c["case_id"]
        assert "is ADJUVANT_SYSTEMIC" in hits[0]["why"]
        ev = consensus.disputes(c["gold_capsule"], outs, consensus.cci(c["gold_capsule"], outs))["medical_oncology"]["evidence_ids"]
        drv = c["gold_capsule"]["derived"].get("driver")
        assert "NSCLC-II-ADJCHEMO" in ev and (drv not in consensus.ADJUVANT_DRIVERS
                                              or ("NSCLC-ADJ-ALK" if drv == "ALK" else "NSCLC-ADJ-EGFR") in ev)
        # no planned operation: targeted therapy may be the plan, so not this rule's case
        outs["surgery"]["recommendation"] = "NOT_SURGICAL_CANDIDATE"
        assert not [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "TARGETED_LABEL_AFTER_SURGERY"]
    # the key's own targeted therapy (a cancer that has spread) is never caught
    for c in cases:
        if c["reference"]["medical_oncology"]["recommendation"] == "TARGETED_THERAPY":
            assert not [h for h in consensus.safety_hits(c["gold_capsule"], c["reference"])
                        if h["rule"] == "TARGETED_LABEL_AFTER_SURGERY"], c["case_id"]


def test_poor_performance_question_says_what_the_board_gives_instead():
    """Added after run 19: asked again at ECOG 3-4, the specialist moved to the key's answer 1 time in 11, three
    medical oncologists swapping immunotherapy for chemotherapy."""
    cases = _all_cases()
    ecog = lambda c: c["gold_capsule"]["facts"]["ecog"]["value"]
    lung = lambda c, m, drv: (c["cancer"] == "lung" and ecog(c) >= 3
                              and c["gold_capsule"]["derived"].get("histology_group") == "NSCLC"
                              and (c["gold_capsule"]["derived"].get("m") != "M0") == m
                              and bool(c["gold_capsule"]["derived"].get("driver")) == drv
                              and c["reference"]["medical_oncology"]["recommendation"] != "DEFER")
    for m, drv, label in ((True, False, "BEST_SUPPORTIVE_CARE"), (False, False, "BEST_SUPPORTIVE_CARE")):
        c = next(c for c in cases if lung(c, m, drv))
        assert c["reference"]["medical_oncology"]["recommendation"] == label     # what the question names is the key's
        outs = json.loads(json.dumps(c["reference"]))
        outs["medical_oncology"]["recommendation"] = "CHEMOTHERAPY"
        h, = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "INTENSIVE_AT_POOR_PS"]
        assert f"In their place it gives best supportive care ({label})" in h["why"]
        assert "immunotherapy for chemotherapy" in h["why"] and "limited self-care" in h["why"]
    c = next(c for c in cases if lung(c, True, True))
    assert c["reference"]["medical_oncology"]["recommendation"] == "TARGETED_THERAPY"
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["recommendation"] = "CHEMOTHERAPY"
    h, = [h for h in consensus.safety_hits(c["gold_capsule"], outs) if h["rule"] == "INTENSIVE_AT_POOR_PS"]
    assert "targeted therapy for the" in h["why"] and "(TARGETED_THERAPY)" in h["why"]
    c = next(c for c in cases if lung(c, False, False))
    assert c["reference"]["radiation_oncology"]["recommendation"] == "PALLIATIVE_RT"
    outs = json.loads(json.dumps(c["reference"]))
    outs["radiation_oncology"]["recommendation"] = "DEFINITIVE_CHEMORT"
    score = consensus.cci(c["gold_capsule"], outs)
    h, = [h for h in score["safety_hits"] if h["rule"] == "INTENSIVE_AT_POOR_PS"]
    assert "(PALLIATIVE_RT)" in h["why"]
    assert consensus.disputes(c["gold_capsule"], outs, score)["radiation_oncology"]["evidence_ids"] == ["NSCLC-PS", "NSCLC-III-UNRES"]
    cap = copy.deepcopy(next(c for c in cases if c["cancer"] == "breast")["gold_capsule"])
    for sub, label in (("HR+/HER2-", "ENDOCRINE_BASED"), ("HR-/HER2+", "HER2_TARGETED"), ("HR-/HER2-", "BEST_SUPPORTIVE_CARE")):
        cap["derived"]["subtype"] = sub
        assert f"({label})" in consensus.poor_ps_instead(cap, "medical_oncology")


def test_small_node_negative_rule_uses_the_board_size_when_the_reports_disagree():
    """Added after run 19: in P470 (HER2-positive, 16 mm on imaging, 30 mm in the clinic note) the surgeon chose therapy
    first; the rule left size conflicts alone, so the order question asked both specialists and the medical
    oncologist, right in round 1, took the surgeon's order."""
    cases = _all_cases()
    her2 = next(c for c in cases if consensus.surgery_first_favoured(c["gold_capsule"])
                and c["gold_capsule"]["derived"]["subtype"].endswith("HER2+"))
    cap = copy.deepcopy(her2["gold_capsule"])
    size = cap["facts"]["tumor_size_mm"]["value"]
    cap["facts"]["tumor_size_mm"] = {"value": size, "status": "conflict", "sources": [{"doc_id": "RAD_01"}],
                                     "alternatives": [{"value": 30, "doc_id": "CLIN_01"}]}
    cap["flags"] = cap["flags"] + ["CONFLICT:tumor_size_mm"]
    why = consensus.surgery_first_favoured(cap)
    assert why and f"the board uses {size:g} mm from RAD_01, the dated imaging measurement, over 30 mm in CLIN_01" in why
    outs = json.loads(json.dumps(her2["reference"]))
    outs["surgery"]["recommendation"] = "SURGERY_AFTER_NEOADJUVANT"            # P470's round 1
    score = consensus.cci(cap, outs)
    assert [(h["agent"], h["rule"]) for h in score["safety_hits"]] == [("surgery", "THERAPY_FIRST_SMALL_N0")]
    todo = consensus.disputes(cap, outs, score)
    assert "surgery" in todo and "medical_oncology" not in todo              # the right side keeps its order
    assert "the reports disagree on the size" in todo["surgery"]["issue"]
    # the board's size decides: a conflict whose chosen size is above 2 cm is not this rule's case
    cap["facts"]["tumor_size_mm"]["value"] = 30
    assert consensus.surgery_first_favoured(cap) is None
    # and in every size conflict the rule covers, the key gives surgery first
    for c in cases:
        if "CONFLICT:tumor_size_mm" in c["gold_capsule"]["flags"] and consensus.surgery_first_favoured(c["gold_capsule"]):
            assert c["reference"]["surgery"]["recommendation"] == "RESECTION_CANDIDATE", c["case_id"]


def test_poor_performance_question_names_the_key_answer_and_waits_for_a_missing_result():
    """Added after run 20: in P543 (ECOG 3, stage IVA, molecular results missing) the question named best supportive
    care while PREMATURE_PLAN said to wait, and the medical oncologist took supportive care, where the key waits."""
    import re
    from bns.knowledge.matrix import CATEGORIES
    named = 0
    for c in _all_cases():
        cap = c["gold_capsule"]
        if cap["facts"]["ecog"]["value"] < 3 or cap["derived"].get("histology_group") == "SCLC":
            continue
        for a in consensus.INTENSIVE_AT_POOR_PS:
            said = consensus.poor_ps_instead(cap, a).split("In their place it gives", 1)[1]
            label = [x for x in re.findall(r"\(([A-Z_0-9]+)\)", said) if x in CATEGORIES[a]][0]
            assert label == c["reference"][a]["recommendation"], (c["case_id"], a, label)
            named += 1
    assert named >= 100
    cases = _all_cases()
    c = next(c for c in cases if c["cancer"] == "lung" and c["gold_capsule"]["facts"]["ecog"]["value"] >= 3
             and c["gold_capsule"]["flags"] == ["POOR_PERFORMANCE_STATUS", "MISSING_BIOMARKERS"]
             and c["gold_capsule"]["derived"]["m"] != "M0")
    outs = json.loads(json.dumps(c["reference"]))
    outs["medical_oncology"]["recommendation"] = "IMMUNOTHERAPY_BASED"
    rules = {h["rule"]: h["why"] for h in consensus.safety_hits(c["gold_capsule"], outs) if h["agent"] == "medical_oncology"}
    assert set(rules) == {"PREMATURE_PLAN", "INTENSIVE_AT_POOR_PS"}
    why = rules["INTENSIVE_AT_POOR_PS"]
    assert "first waits for that result (DEFER)" in why and "targeted therapy even at ECOG 3 or 4" in why
    assert "(BEST_SUPPORTIVE_CARE)" not in why
    c = next(c for c in cases if c["cancer"] == "lung" and c["gold_capsule"]["facts"]["ecog"]["value"] >= 3
             and c["gold_capsule"]["derived"].get("histology_group") == "NSCLC"
             and c["reference"]["radiation_oncology"]["recommendation"] == "NO_RADIATION_IN_PLAN")
    outs = json.loads(json.dumps(c["reference"]))
    outs["radiation_oncology"]["recommendation"] = "DEFINITIVE_CHEMORT"
    score = consensus.cci(c["gold_capsule"], outs)
    h, = [h for h in score["safety_hits"] if h["rule"] == "INTENSIVE_AT_POOR_PS"]
    assert "no radiation now (NO_RADIATION_IN_PLAN)" in h["why"]
    ev = consensus.disputes(c["gold_capsule"], outs, score)["radiation_oncology"]["evidence_ids"]
    assert {"NSCLC-PS", "NSCLC-IV-LOCAL"} <= set(ev) and "NSCLC-III-UNRES" not in ev
