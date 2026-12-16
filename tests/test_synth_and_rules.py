import random

import pytest

from bns.eval.metrics import extraction_scores
from bns.knowledge.matrix import CATEGORIES
from bns.pipeline.consensus import safety_hits
from bns.pipeline.extract_rules import extract
from bns.synth.generate import make_case


@pytest.fixture(scope="module")
def cases():
    rng = random.Random(123)
    return [make_case(rng, i, "lung" if i % 2 else "breast", "western") for i in range(1, 61)]


def test_answer_key_spans_point_at_planted_text(cases):
    for c in cases:
        docs = {d["doc_id"]: d["text"] for d in c["documents"]}
        for f in c["gold_facts"]:
            assert docs[f["doc_id"]][f["start"]:f["end"]] == f["text"]


def test_documented_stage_matches_truth_when_reports_are_complete(cases):
    for c in cases:
        cap = c["gold_capsule"]
        if cap["derived"]["stage_status"] == "complete":
            assert cap["derived"]["stage"] == c["truth"]["stage"], c["case_id"]


def test_scenarios_raise_the_expected_flags(cases):
    for c in cases:
        flags = set(c["gold_capsule"]["flags"])
        if "indeterminate_lesion" in c["scenarios"] or "missing_pathology" in c["scenarios"]:
            assert flags & {"INCOMPLETE_STAGING", "MISSING_PATHOLOGY"}
        if "size_conflict" in c["scenarios"]:
            assert "CONFLICT:tumor_size_mm" in flags
        if "her2_equivocal" in c["scenarios"] and "missing_pathology" not in c["scenarios"]:
            assert "HER2_EQUIVOCAL" in flags


def test_reference_answers_are_valid_and_safe(cases):
    for c in cases:
        for agent, out in c["reference"].items():
            assert out["recommendation"] in CATEGORIES[agent]
        assert safety_hits(c["gold_capsule"], c["reference"]) == []


def test_reference_defers_when_staging_incomplete(cases):
    for c in cases:
        if "INCOMPLETE_STAGING" in c["gold_capsule"]["flags"]:
            for a in ("surgery", "medical_oncology", "radiation_oncology"):
                assert c["reference"][a]["recommendation"] == "DEFER"


def test_rules_extractor_recovers_the_answer_key(cases):
    for c in cases:
        pred = [f for d in c["documents"] for f in extract(d)]
        sc = extraction_scores(c["gold_facts"], pred)
        assert sc["fn"] == 0 and sc["fp"] == 0, (c["case_id"], sc)
