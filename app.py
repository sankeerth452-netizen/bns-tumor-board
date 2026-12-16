"""BNS virtual tumour board - Idea 1 web app (FastAPI + plain HTML/CSS/JS).

    .venv/bin/python -m uvicorn app:app --port 8020

Serves the synthetic case set, the pipeline runs and their evaluation. The rules
backend always works; MedGemma runs need Ollama locally (or BNS_BACKEND=openai with a
vLLM server). On a hosted copy without a model, pre-computed runs are shown read-only.
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bns.eval.metrics import write_summary
from bns.knowledge import epidemiology as epi
from bns.knowledge import resources
from bns.knowledge.guidelines import SNIPPETS
from bns.knowledge.matrix import AGENT_LABELS, AGENTS, CATEGORIES, upgrade_labels
from bns.pipeline import agents_llm, extract_llm
from bns.pipeline.capsule import to_fhir_bundle
from bns.pipeline.consensus import CCI_THRESHOLD
from bns.pipeline.llm import Client
from bns.pipeline.retrieve import retrieve
from bns.pipeline.run import load_case, run_case
from bns.schema import DOC_TYPES, FIELDS
from bns.sources import SOURCES

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
LIVE_RUNS = os.environ.get("BNS_ALLOW_LIVE", "1") == "1"

app = FastAPI(title="BNS Tumor Board - Idea 1")
app.mount("/static", StaticFiles(directory=WEB), name="static")
_lock = threading.Lock()


def _index() -> dict:
    return json.loads((DATA / "index.json").read_text())


def _run_info(name: str) -> dict | None:
    """Where a run ran (written by cloud/run_cloud.py); None for runs made on this machine."""
    p = RUNS / name / "run_info.json"
    return json.loads(p.read_text()) if p.exists() else None


def _runs() -> list[dict]:
    out = []
    if not RUNS.exists():
        return out
    for d in sorted(RUNS.iterdir()):
        s = d / "summary.json"
        if d.is_dir() and s.exists():
            summ = json.loads(s.read_text())
            out.append({"name": d.name, "headline": summ["headline"], "info": _run_info(d.name),
                        "case_ids": [c["case_id"] for c in summ["per_case"]]})
    return out


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


@app.get("/api/overview")
def overview():
    idx = _index()
    cases = idx["cases"]
    hard = sum(1 for c in cases if set(c["scenarios"]) - {"resource_limited"})
    return {
        "n": idx["n"], "seed": idx["seed"], "population": idx["population"],
        "by_cancer": Counter(c["cancer"] for c in cases),
        "hard_cases": hard, "scenario_counts": idx["scenario_counts"],
        "stage_by_cancer": {k: Counter(c["true_stage"] for c in cases if c["cancer"] == k) for k in ("lung", "breast")},
        "tiers": Counter(c["tier"] for c in cases),
        "flags": Counter(f for c in cases for f in c["flags"]),
        "snippets": len(SNIPPETS), "snippets_verbatim": sum(1 for s in SNIPPETS if s["checked"] == "verbatim"),
        "sources": len(SOURCES), "runs": _runs(), "cci_threshold": CCI_THRESHOLD,
    }


@app.get("/api/cases")
def cases():
    runs = _runs()
    out = []
    for c in _index()["cases"]:
        c = dict(c)
        c["runs"] = [r["name"] for r in runs if c["case_id"] in r["case_ids"]]
        out.append(c)
    return out


@app.get("/api/cases/{cid}")
def case(cid: str):
    p = DATA / "cases" / f"{cid}.json"
    if not p.exists():
        raise HTTPException(404, "case not found")
    c = json.loads(p.read_text())
    c["runs"] = {}
    for r in _runs():
        rp = RUNS / r["name"] / f"{cid}.json"
        if rp.exists():
            c["runs"][r["name"]] = upgrade_labels(json.loads(rp.read_text()))
    return c


@app.get("/api/cases/{cid}/prompts")
def prompts(cid: str):
    """The exact prompts Idea 1 sends for this case (built from the gold capsule)."""
    c = load_case(cid)
    cap = c["gold_capsule"]
    agents = {}
    for a in AGENTS:
        msgs = agents_llm.build_messages(cap, a, retrieve(cap, a))
        agents[a] = msgs[1]["content"][len(agents_llm.shared_prefix(cap)):]
    ext = {d["doc_id"]: extract_llm.build_messages(d)[1]["content"] for d in c["documents"]}
    return {"system": agents_llm.SHARED_SYSTEM, "shared_prefix": agents_llm.shared_prefix(cap),
            "specialist_suffix": agents, "extraction": ext, "extraction_system": extract_llm.SYSTEM}


@app.get("/api/runs")
def runs():
    return _runs()


@app.get("/api/runs/{name}")
def run_summary(name: str):
    p = RUNS / name / "summary.json"
    if not p.exists():
        raise HTTPException(404, "run not found")
    return {**json.loads(p.read_text()), "info": _run_info(name)}


@app.get("/api/reference")
def reference():
    return {"sources": SOURCES, "snippets": SNIPPETS, "agents": AGENT_LABELS, "categories": CATEGORIES,
            "fields": FIELDS, "doc_types": DOC_TYPES,
            "epidemiology": {k: getattr(epi, k) for k in ("BREAST_SUBTYPES", "BREAST_SEER_STAGE", "HER2_NEGATIVE_SPLIT",
                                                          "LUNG_HISTOLOGY", "NSCLC_SUBTYPE", "NSCLC_SEER_STAGE",
                                                          "EGFR_RATE", "OTHER_DRIVERS_WESTERN", "BRAF_V600E_RATE",
                                                          "KRAS_G12C_SHARE", "PDL1_TPS", "AGE", "ECOG")},
            "resources": {"weights": resources.TIER_WEIGHTS, "capabilities": resources.CAPABILITIES,
                          "labels": resources.CAPABILITY_LABELS}}


@app.get("/api/status")
def status():
    c = Client("ollama")
    ok, msg = c.available()
    return {"live_runs": LIVE_RUNS, "ollama": {"ok": ok, "message": msg, "model": c.model}}


class RunRequest(BaseModel):
    backend: str = "rules"


@app.post("/api/run/{cid}")
def run_live(cid: str, req: RunRequest):
    if not LIVE_RUNS:
        raise HTTPException(403, "Live runs are disabled on this deployment.")
    if not (DATA / "cases" / f"{cid}.json").exists():
        raise HTTPException(404, "case not found")
    if req.backend not in ("rules", "ollama"):
        raise HTTPException(400, "backend must be rules or ollama")
    client = None
    name = "rules"
    if req.backend == "ollama":
        client = Client("ollama")
        ok, msg = client.available()
        if not ok:
            raise HTTPException(503, f"MedGemma is not available: {msg}")
        name = client.model.replace("/", "_").replace(":", "-")
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, "Another live run is in progress; try again shortly.")
    try:
        res = run_case(load_case(cid), req.backend, client)
        (RUNS / name).mkdir(parents=True, exist_ok=True)
        (RUNS / name / f"{cid}.json").write_text(json.dumps(res, indent=1, default=str))
        write_summary(name)
    finally:
        _lock.release()
    return JSONResponse({"run": name, "result": res})


@app.get("/api/fhir/{cid}")
def fhir(cid: str, run: str | None = None):
    if run:
        p = RUNS / run / f"{cid}.json"
        if not p.exists():
            raise HTTPException(404, "run result not found")
        cap = json.loads(p.read_text())["capsule"]
    else:
        cap = load_case(cid)["gold_capsule"]
    return to_fhir_bundle(cap)
