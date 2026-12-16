"""Generate the synthetic BNS case set.

    python -m bns.synth.generate --n 200 --seed 7 --population western

Writes data/cases/<case_id>.json (truth, documents, answer key, gold capsule,
reference answers) and data/index.json (summary used by the website).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from bns.knowledge import staging
from bns.pipeline.capsule import reconcile
from bns.pipeline.run import rules_board
from bns.synth.documents import render_case
from bns.synth.patient import add_history, make_breast, make_lung

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def assign_scenarios(rng: random.Random, p: dict) -> set[str]:
    s: set[str] = set()
    if p["m"] == "M0" and rng.random() < 0.14:
        s.add("indeterminate_lesion")
    if rng.random() < 0.12:
        s.add("size_conflict")
    if (p["cancer"] == "lung" and p.get("histology_group") == "NSCLC"
            and p["histology"] != "squamous cell carcinoma"
            and staging.stage_bucket(p["stage"]) in ("III", "IV") and rng.random() < 0.22):
        s.add("missing_molecular")
    if p["cancer"] == "breast" and p["her2_ihc"] == "2+" and p["her2_ish"] == "not amplified" and rng.random() < 0.35:
        s.add("her2_equivocal")
    if p["cancer"] == "breast" and p.get("receptors_unknown"):
        s.add("receptors_pending")
    if rng.random() < 0.05:
        s.add("missing_pathology")
    if p["facility"]["tier"] in ("limited", "basic"):
        s.add("resource_limited")
    return s


def conflict_size(p: dict) -> int:
    tfun = staging.lung_t if p["cancer"] == "lung" else staging.breast_t
    base = p["tumor_size_mm"]
    for delta in (14, -12, 20, -18, 28, 9, -8):
        cand = base + delta
        if cand >= 5 and tfun(cand) != tfun(base):
            return cand
    return base + 30


def make_case(rng: random.Random, idx: int, cancer: str, population: str) -> dict:
    case_id = f"P{idx:03d}"
    p = make_lung(rng, case_id, population) if cancer == "lung" else make_breast(rng, case_id, population)
    add_history(rng, p)
    scen = assign_scenarios(rng, p)
    if "size_conflict" in scen:
        p["conflict_size_mm"] = conflict_size(p)
    docs = render_case(p, scen, rng)
    gold_facts = [f for d in docs for f in d["facts"]]
    capsule = reconcile(case_id, gold_facts, [d["doc_id"] for d in docs])
    # Reference = the locked guideline matrix on the GOLD capsule, after the same
    # board consistency step (DTER) the pipeline goes through.
    _, record = rules_board(capsule)
    reference = record.pop("final_outputs")
    return {
        "case_id": case_id, "synthetic": True, "cancer": cancer,
        "scenarios": sorted(scen), "truth": p,
        "documents": [{k: v for k, v in d.items() if k != "facts"} for d in docs],
        "gold_facts": gold_facts, "gold_capsule": capsule, "reference": reference,
        "reference_board": {"cci_before": record["before"]["cci"], "cci_after": record["after"]["cci"],
                            "dter_triggered": record["triggered"], "escalated": record["escalated"]},
    }


def summarise(case: dict) -> dict:
    t, cap = case["truth"], case["gold_capsule"]
    return {
        "case_id": case["case_id"], "cancer": case["cancer"], "age": t["age"], "sex": t["sex"],
        "histology": t["histology"], "true_stage": t["stage"],
        "documented_stage": cap["derived"].get("stage"), "stage_status": cap["derived"]["stage_status"],
        "subtype": t.get("subtype") or (t.get("drivers") and next(
            (k for k, v in t["drivers"].items() if v not in ("negative",)), None)) or t.get("histology_group"),
        "tier": t["facility"]["tier"], "scenarios": case["scenarios"], "flags": cap["flags"],
        "n_documents": len(case["documents"]),
        "reference": {a: r["recommendation"] for a, r in case["reference"].items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--population", choices=["western", "asian"], default="western")
    ap.add_argument("--out", default=str(DATA))
    ap.add_argument("--first", type=int, default=1, help="number of the batch's first case")
    ap.add_argument("--append", action="store_true",
                    help="add this batch to the cases already in --out (numbered from --first) instead of replacing them")
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    prev = json.loads((out / "index.json").read_text()) if a.append else None
    if prev is None:
        for old in (out / "cases").glob("P*.json"):
            old.unlink()
    elif a.first <= max(int(x["case_id"][1:]) for x in prev["cases"]):
        raise SystemExit(f"--first {a.first} would overwrite cases already in {out}/cases")
    summaries = []
    for i in range(a.first, a.first + a.n):
        cancer = "lung" if i % 2 else "breast"
        case = make_case(rng, i, cancer, a.population)
        (out / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=1))
        summaries.append(summarise(case))
    batch = {"first": a.first, "n": a.n, "seed": a.seed, "population": a.population}
    if prev is None:     # one batch: the original index format, so the seed-7 set keeps its fingerprint
        cases = summaries
        index = {"n": len(cases), "seed": a.seed, "population": a.population}
    else:                # later batches: new cases from a new seed, after the ones already used
        cases = prev["cases"] + summaries
        batches = prev.get("batches") or [{"first": 1, "n": prev["n"], "seed": prev["seed"],
                                           "population": prev["population"]}]
        index = {"n": len(cases), "seed": prev["seed"], "population": prev["population"],
                 "batches": batches + [batch]}
    scen = Counter(s for x in cases for s in x["scenarios"])
    index.update({"scenario_counts": dict(scen), "cases": cases})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {len(summaries)} cases (P{a.first:03d}-P{a.first + a.n - 1:03d}, seed {a.seed}) to {out}/cases; "
          f"{len(cases)} in all  scenarios={dict(scen)}")


def generator_info(index: dict) -> dict:
    """The recipe for the case set in data/index.json, as the cloud bundle carries it."""
    if index.get("batches"):
        return {"batches": index["batches"]}
    return {"n": index["n"], "seed": index["seed"], "population": index["population"]}


def rebuild(generator: dict, out: str | Path = DATA) -> None:
    """Rebuild the case set from its recipe: the first batch, then any later ones."""
    for b in generator.get("batches") or [{"first": 1, **generator}]:
        args = ["--n", str(b["n"]), "--seed", str(b["seed"]), "--population", b["population"], "--out", str(out)]
        main(args + (["--first", str(b["first"]), "--append"] if b["first"] != 1 else []))


if __name__ == "__main__":
    main()
