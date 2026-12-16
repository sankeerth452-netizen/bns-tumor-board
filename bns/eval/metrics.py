"""Evaluation against the answer key (the PDF's section 8 metrics, on synthetic data).

Extraction: precision / recall / F1 over (document, field, value) triples; numeric exact
match; negation handling (explicit 'none' findings); provenance fidelity (predicted span
overlaps the gold span).
Board: flag detection vs the gold capsule; specialist concordance with the locked
reference (round 1 and after DTER); unsafe discordance; CCI; DTER and escalation rates;
latency median / p95; calls per case.
Written plans: drugs that do not fit the patient (bns.eval.plan_text), which the label score cannot see.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from bns.eval.plan_text import misfit_drugs
from bns.knowledge.matrix import AGENTS, upgrade_labels
from bns.pipeline.consensus import safety_hits
from bns.pipeline.normalize import norm_for_compare
from bns.schema import FIELDS, NONE

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
CASES = ROOT / "data" / "cases"


def _key(f):
    return (f["doc_id"], f["field"], json.dumps(norm_for_compare(f["field"], f["value"])))


def extraction_scores(gold: list[dict], pred: list[dict]) -> dict:
    g = {_key(f): f for f in gold}
    p = {_key(f): f for f in pred}
    tp_keys = g.keys() & p.keys()
    per_field = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for k in tp_keys:
        per_field[k[1]]["tp"] += 1
    for k in p.keys() - g.keys():
        per_field[k[1]]["fp"] += 1
    for k in g.keys() - p.keys():
        per_field[k[1]]["fn"] += 1
    numeric = [k for k in g if FIELDS[k[1]]["kind"] in ("int", "int_or_pending")]
    neg = [k for k in g if json.loads(k[2]) == NONE]
    prov_ok = prov_n = 0
    for k in tp_keys:
        gs, ps = g[k], p[k]
        if ps.get("start") is None:
            prov_n += 1
            continue
        prov_n += 1
        if ps["start"] < gs["end"] and gs["start"] < ps["end"]:
            prov_ok += 1
    return {"tp": len(tp_keys), "fp": len(p.keys() - g.keys()), "fn": len(g.keys() - p.keys()),
            "numeric_total": len(numeric), "numeric_hit": sum(1 for k in numeric if k in p),
            "negation_total": len(neg), "negation_hit": sum(1 for k in neg if k in p),
            "prov_ok": prov_ok, "prov_n": prov_n, "per_field": dict(per_field)}


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, int(round(q * (len(xs) - 1))))
    return round(xs[i], 2)


def evaluate_run(name: str) -> dict:
    folder = RUNS / name
    files = sorted(folder.glob("P*.json"))
    tot = defaultdict(int)
    per_field = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    agent_r1 = defaultdict(lambda: [0, 0])
    agent_final = defaultdict(lambda: [0, 0])
    flag_tp = flag_fp = flag_fn = 0
    unsafe_r1 = unsafe_final = 0
    unsafe_rules = defaultdict(int)
    cci_before, cci_after, latencies, calls = [], [], [], []
    dter_n = esc_n = 0
    invalid_r1 = invalid_final = truncated = 0
    fabricated = salvaged = reports = 0
    misfit_n = misfit_ready = 0
    per_case = []
    model = None
    for fp in files:
        res = upgrade_labels(json.loads(fp.read_text()))
        model = res.get("model")
        case = json.loads((CASES / fp.name).read_text())
        ex = extraction_scores(case["gold_facts"], res["extracted_facts"])
        for k in ("tp", "fp", "fn", "numeric_total", "numeric_hit", "negation_total", "negation_hit",
                  "prov_ok", "prov_n"):
            tot[k] += ex[k]
        for f, v in ex["per_field"].items():
            for kk in v:
                per_field[f][kk] += v[kk]
        gold_flags = set(case["gold_capsule"]["flags"])
        pred_flags = set(res["capsule"]["flags"])
        flag_tp += len(gold_flags & pred_flags)
        flag_fp += len(pred_flags - gold_flags)
        flag_fn += len(gold_flags - pred_flags)
        matches = {}
        for a in AGENTS:
            ref = case["reference"][a]["recommendation"]
            agent_r1[a][0] += res["round1"][a]["recommendation"] == ref
            agent_r1[a][1] += 1
            ok = res["final"][a]["recommendation"] == ref
            agent_final[a][0] += ok
            agent_final[a][1] += 1
            matches[a] = ok
        # unsafe discordance judged against the GOLD capsule (the truth as documented)
        h1 = safety_hits(case["gold_capsule"], res["round1"])
        h2 = safety_hits(case["gold_capsule"], res["final"])
        unsafe_r1 += len(h1)
        unsafe_final += len(h2)
        for h in h2:
            unsafe_rules[h["rule"]] += 1
        misfit = misfit_drugs(case["gold_capsule"], res["final"])
        misfit_n += len(misfit)
        misfit_ready += len(misfit) if str(res["board"]["status"]).startswith("READY") else 0
        for st in (res.get("extraction_stats") or {}).values():
            fabricated += st.get("fabricated", 0)
            salvaged += bool(st.get("salvaged"))
            reports += 1
        invalid_r1 += sum(o["recommendation"] == "INVALID_OUTPUT" for o in res["round1"].values())
        invalid_final += sum(o["recommendation"] == "INVALID_OUTPUT" for o in res["final"].values())
        truncated += sum(bool(o.get("truncated")) for o in res["final"].values())
        cci_before.append(res["dter"]["before"]["cci"])
        cci_after.append(res["dter"]["after"]["cci"])
        dter_n += res["dter"]["triggered"]
        esc_n += res["dter"]["escalated"]
        latencies.append(res["timing"]["total_s"])
        calls.append(len(res.get("calls", [])))
        ep, er, ef = _prf(ex["tp"], ex["fp"], ex["fn"])
        per_case.append({"case_id": res["case_id"], "cancer": case["cancer"], "extraction_f1": ef,
                         "concordance": round(sum(matches.values()) / len(AGENTS), 3),
                         "cci_before": res["dter"]["before"]["cci"], "cci_after": res["dter"]["after"]["cci"],
                         "dter": res["dter"]["triggered"], "escalated": res["dter"]["escalated"],
                         "unsafe": len(h2), "seconds": res["timing"]["total_s"], "status": res["board"]["status"],
                         "misfit_drugs": [{k: m[k] for k in ("agent", "problem", "drug")} for m in misfit]})
    n = len(files)
    p, r, f = _prf(tot["tp"], tot["fp"], tot["fn"])
    fpf = {}
    for field, v in sorted(per_field.items()):
        fp_, fr_, ff_ = _prf(v["tp"], v["fp"], v["fn"])
        fpf[field] = {"precision": fp_, "recall": fr_, "f1": ff_, "support": v["tp"] + v["fn"]}
    agree = lambda d: {a: round(d[a][0] / d[a][1], 3) for a in AGENTS if d[a][1]}  # noqa: E731
    overall = lambda d: round(sum(v[0] for v in d.values()) / max(1, sum(v[1] for v in d.values())), 3)  # noqa: E731
    fl = _prf(flag_tp, flag_fp, flag_fn)
    headline = {
        "run": name, "model": model, "cases": n,
        "extraction_precision": p, "extraction_recall": r, "extraction_f1": f,
        "numeric_exact_match": round(tot["numeric_hit"] / tot["numeric_total"], 3) if tot["numeric_total"] else None,
        "negation_recall": round(tot["negation_hit"] / tot["negation_total"], 3) if tot["negation_total"] else None,
        "provenance_fidelity": round(tot["prov_ok"] / tot["prov_n"], 3) if tot["prov_n"] else None,
        "flag_precision": fl[0], "flag_recall": fl[1],
        "concordance_round1": overall(agent_r1), "concordance_final": overall(agent_final),
        "unsafe_round1": unsafe_r1, "unsafe_final": unsafe_final,
        "misfit_drug_plans_final": misfit_n, "misfit_drug_plans_on_ready_cases": misfit_ready,
        "invalid_outputs_round1": invalid_r1, "invalid_outputs_final": invalid_final,
        "truncated_outputs_final": truncated,
        "fabricated_quotes_rejected": fabricated, "reports_salvaged": salvaged, "reports_extracted_by_llm": reports,
        "cci_mean_before": round(statistics.mean(cci_before), 3) if n else None,
        "cci_mean_after": round(statistics.mean(cci_after), 3) if n else None,
        "dter_rate": round(dter_n / n, 3) if n else None, "escalation_rate": round(esc_n / n, 3) if n else None,
        "latency_median_s": _pct(latencies, 0.5), "latency_p95_s": _pct(latencies, 0.95),
        "calls_per_case": round(statistics.mean(calls), 1) if n else None,
    }
    return {"headline": headline, "per_field": fpf, "concordance_by_agent_round1": agree(agent_r1),
            "concordance_by_agent_final": agree(agent_final), "unsafe_by_rule": dict(unsafe_rules),
            "per_case": per_case}


def write_summary(name: str) -> dict:
    s = evaluate_run(name)
    (RUNS / name / "summary.json").write_text(json.dumps(s, indent=1))
    return s
