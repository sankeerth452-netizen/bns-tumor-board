"""Run the Idea 1 pipeline end to end on synthetic cases.

    python -m bns.pipeline.run --backend rules                      # all cases, no model
    python -m bns.pipeline.run --backend ollama --sample 8          # MedGemma 4B on the Mac
    python -m bns.pipeline.run --backend openai --base-url http://gpu:8000 \
        --model google/medgemma-27b-text-it --parallel 6            # vLLM on a GPU later

Per case: extract each report -> reconcile into the capsule -> retrieve guideline
evidence per specialist -> six specialist outputs -> CCI + safety -> DTER re-runs ->
board synthesis. Results go to runs/<run-name>/<case_id>.json plus summary.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bns.knowledge import matrix
from bns.knowledge.matrix import AGENTS
from bns.pipeline import agents_llm, consensus, extract_llm, extract_rules
from bns.pipeline.capsule import reconcile
from bns.pipeline.llm import Client
from bns.pipeline.retrieve import retrieve

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "data" / "cases"
RUNS = ROOT / "runs"


def rules_board(capsule: dict) -> tuple[dict, dict]:
    """Round-1 outputs and DTER record for the deterministic guideline matrix."""
    round1 = {a: matrix.decide(capsule, a) for a in AGENTS}

    def rerun(agent, dispute):
        out = matrix.decide(capsule, agent, dter={"resolved_size": dispute.get("resolved_size")})
        if dispute.get("resolved_size"):
            out["safety_flags"] = sorted(set(out["safety_flags"]) | {"SIZE_CONFLICT_RESOLVED_BY_BOARD"})
            out["review_required"] = True
        return out

    return round1, consensus.dter(capsule, round1, rerun)


def _map(fn, items, parallel):
    if parallel <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        return list(ex.map(fn, items))


def run_case(case: dict, backend: str, client: Client | None = None, parallel: int = 1) -> dict:
    t0 = time.time()
    docs = case["documents"]
    ext_stats = {}
    if backend == "rules":
        facts = [f for d in docs for f in extract_rules.extract(d)]
    else:
        # Clinical note first: it tells us which cancer this is, so the other reports
        # are asked only for that cancer's fields. The rest can then run concurrently.
        clin = [d for d in docs if d["type"] == "clinical_note"]
        rest = [d for d in docs if d["type"] != "clinical_note"]
        results = [extract_llm.extract(client, d) for d in clin]
        cancer = extract_llm.detect_cancer([f for fs, _ in results for f in fs], clin[0]["text"] if clin else "")
        results += _map(lambda d: extract_llm.extract(client, d, cancer), rest, parallel)
        ordered = clin + rest
        facts = [f for fs, _ in results for f in fs]
        ext_stats = {d["doc_id"]: st for d, (_, st) in zip(ordered, results)}
    t_ext = time.time()
    capsule = reconcile(case["case_id"], facts, [d["doc_id"] for d in docs])
    evidence = {a: retrieve(capsule, a) for a in AGENTS}

    if backend == "rules":
        round1, record = rules_board(capsule)
    else:
        outs = _map(lambda a: agents_llm.run(client, capsule, a, evidence[a]), AGENTS, parallel)
        round1 = dict(zip(AGENTS, outs))

        def rerun(agent, dispute):
            extra = [s for s in dispute["evidence"] if s["id"] not in {e["id"] for e in evidence[agent]}]
            return agents_llm.run(client, capsule, agent, evidence[agent] + extra, dter=dispute)

        record = consensus.dter(capsule, round1, rerun)
    final = record.pop("final_outputs")
    board = consensus.synthesise(capsule, final, record)
    t_end = time.time()
    calls = list(client.calls) if client else []
    if client:
        client.calls.clear()
    return {
        "case_id": case["case_id"], "backend": backend,
        "model": client.model if client else "rules (regex + guideline matrix)",
        "extracted_facts": facts, "extraction_stats": ext_stats, "capsule": capsule,
        "evidence": {a: [s["id"] for s in ev] for a, ev in evidence.items()},
        "round1": round1, "dter": record, "final": final, "board": board,
        "timing": {"extraction_s": round(t_ext - t0, 2), "total_s": round(t_end - t0, 2)},
        "calls": calls,
        "prompt": {"shared_prefix_chars": len(agents_llm.shared_prefix(capsule)),
                   "parallel": parallel},
    }


def load_case(case_id: str) -> dict:
    return json.loads((CASES / f"{case_id}.json").read_text())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rules", "ollama", "openai"], default="rules")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--sample", type=int, help="stratified random sample size")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--exclude", default="P001,P002",
                    help="cases left out of --sample (P001/P002 were used to debug the prompts)")
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--resume", action="store_true", help="skip cases that already have a result")
    ap.add_argument("--name", help="run folder name")
    a = ap.parse_args(argv)

    ids = sorted(p.stem for p in CASES.glob("P*.json"))
    if a.cases:
        ids = a.cases.split(",")
    elif a.sample:
        rng = random.Random(a.seed)
        pool = [i for i in ids if i not in set(a.exclude.split(","))]
        lung = [i for i in pool if int(i[1:]) % 2 == 1]
        breast = [i for i in pool if int(i[1:]) % 2 == 0]
        ids = sorted(rng.sample(lung, a.sample // 2) + rng.sample(breast, a.sample - a.sample // 2))

    client = None
    if a.backend != "rules":
        client = Client(a.backend, a.model, a.base_url)
        ok, msg = client.available()
        if not ok:
            raise SystemExit(f"LLM backend not ready: {msg}")
    parallel = a.parallel or (6 if a.backend == "openai" else 1)
    name = a.name or ("rules" if a.backend == "rules" else client.model.replace("/", "_").replace(":", "-"))
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, cid in enumerate(ids, 1):
        if a.resume and (out / f"{cid}.json").exists():
            print(f"[{i}/{len(ids)}] {cid} already done, skipping", flush=True)
            continue
        try:
            res = run_case(load_case(cid), a.backend, client, parallel)
        except Exception as e:  # noqa: BLE001 - one bad case must not lose the whole run
            failed.append(cid)
            if client:
                client.calls.clear()
            print(f"[{i}/{len(ids)}] {cid} FAILED: {e}", flush=True)
            continue
        (out / f"{cid}.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"[{i}/{len(ids)}] {cid} {res['timing']['total_s']}s  CCI {res['dter']['before']['cci']}"
              f"->{res['dter']['after']['cci']}  {res['board']['status'][:40]}", flush=True)
    from bns.eval.metrics import write_summary
    if any(out.glob("P*.json")):
        s = write_summary(name)
        print(json.dumps(s["headline"], indent=1))
    if failed:
        print(f"failed cases (re-run with --resume): {','.join(failed)}")


if __name__ == "__main__":
    main()
