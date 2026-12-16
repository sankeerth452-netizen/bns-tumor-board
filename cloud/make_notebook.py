"""Build the one-file cloud notebook: the project code is packed inside it and the 200
synthetic cases are rebuilt on the cloud machine, so the notebook is the only upload
(and stays under Kaggle's 1 MB limit).

    .venv/bin/python cloud/make_notebook.py        # -> cloud/dist/BNS_MedGemma_cloud.ipynb
    .venv/bin/python cloud/make_notebook.py --models medgemma:27b --cases P050,P052,... --suffix -40 \
        --out cloud/dist/BNS_MedGemma_27b_40cases.ipynb   # one model, a fixed case list, its own run name

Rebuild after changing code or regenerating data: the results carry the bundle's data
hash, and cloud/import_results.py refuses results scored against different cases.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bns.fingerprint import code_files, code_hash, data_hash  # noqa: E402
from bns.synth.generate import generator_info  # noqa: E402

DIST = ROOT / "cloud" / "dist"
NOTEBOOK = DIST / "BNS_MedGemma_cloud.ipynb"


def build_bundle() -> tuple[bytes, dict]:
    """Code only: Kaggle refuses notebooks over 1 MB, so the cases are rebuilt there from the
    generator with the same settings, and run_cloud.py checks the data fingerprint matches."""
    idx = json.loads((ROOT / "data" / "index.json").read_text())
    info = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "code_hash": code_hash(), "data_hash": data_hash(), "cases": idx["n"],
            "generator": generator_info(idx)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in code_files():
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr("BUNDLE_INFO.json", json.dumps(info, indent=1))
    return buf.getvalue(), info


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str, title: str | None = None, hidden: bool = False) -> dict:
    meta = {"cellView": "form"} if hidden else {}
    src = (f"#@title {title}\n" if title else "") + text.strip("\n") + "\n"
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


INTRO = """
# BNS tumour board, Idea 1: MedGemma on a free cloud GPU

This notebook runs the tumour-board pipeline on **synthetic** lung and breast cancer cases (no real patients)
with MedGemma, then saves a results file per model to bring back to the local website.
The project code is packed inside this notebook and the synthetic cases are rebuilt from it (same seeds, checked by fingerprint), so nothing else needs uploading.

{plan}

**Kaggle (free, recommended: it has room for 27B):** in the right-hand panel set *Accelerator* to **GPU T4 x2**
and *Internet* to **On** (Kaggle asks for phone verification once). Then *Save Version > Save & Run All (Commit)*,
which keeps running after you close the tab. When it finishes, the zips are in the version's *Output*.

**Google Colab (free):** *Runtime > Change runtime type >* **T4 GPU**, then *Runtime > Run all*. Colab's single
15 GB GPU runs 4B only; the 27B step stops itself with a message. The browser downloads the zip at the end.

Ollama's `medgemma:27b` is the 4-bit **text-and-image** 27B. The design PDF names the text-only 27B at full
precision; that run belongs on the A100.
"""

SETTINGS = """
MODELS = {models!r}  # run in this order; 27B needs Kaggle's GPU T4 x2
SAMPLE = {sample}  #@param {{type:"integer"}}
CASES = {cases!r}  # a fixed list of case ids; when set it replaces SAMPLE
RUN_SUFFIX = {suffix!r}  # results go to runs/<model>-cloud<RUN_SUFFIX>
DRY_RUN = False  # True = no GPU or model, rules only (used to test this notebook)
"""

DEFAULT_PLAN = ("It runs **MedGemma 4B first** (the same 4-bit model as on the Mac, about 15 minutes), then "
                "**MedGemma 27B** (about an hour). Each model's results are saved as soon as it finishes, so a "
                "problem with 27B never loses the 4B results.")

UNPACK = """
import base64, io, json, os, shutil, zipfile
from pathlib import Path

BUNDLE_B64 = \"\"\"
{b64}
\"\"\"

if Path("/kaggle/working").exists():
    WORK = Path("/kaggle/working/bns")
elif Path("/content").exists():
    WORK = Path("/content/bns")
else:
    WORK = Path.cwd() / "bns-cloud"
shutil.rmtree(WORK, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(BUNDLE_B64.split())))).extractall(WORK)
BUNDLE = json.loads((WORK / "BUNDLE_INFO.json").read_text())
print(f"Project code unpacked to {{WORK}} (code {{BUNDLE['code_hash']}}, built {{BUNDLE['built_at']}})")
"""

RUN = """
import subprocess, sys
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else WORK.parent
RESULTS, PROBLEMS = [], []
for model in MODELS:
    print(f"\\n===== {model} =====", flush=True)
    cmd = [sys.executable, "-u", "cloud/run_cloud.py", "--model", model, "--out", str(OUT)]
    cmd += ["--cases", CASES] if CASES else ["--sample", str(SAMPLE)]
    if DRY_RUN:
        cmd += ["--dry-run", "--name", "cloud-dry-run-" + model.replace(":", "-")]
    elif RUN_SUFFIX:
        cmd += ["--name", model.replace(":", "-") + "-cloud" + RUN_SUFFIX]
    proc = subprocess.Popen(cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="")
        if line.startswith("RESULTS_ZIP="):
            RESULTS.append(Path(line.strip().split("=", 1)[1]))
    if proc.wait() != 0:
        PROBLEMS.append(model)
print(f"\\nDone. Results: {[r.name for r in RESULTS]}")
if PROBLEMS:
    print(f"Stopped early: {PROBLEMS}. The message above each one says why; the other results are fine.")
"""

DOWNLOAD = """
try:
    from google.colab import files
    for r in RESULTS:
        files.download(str(r))
    print("Downloading the results to your computer.")
except ImportError:
    for r in RESULTS:
        print(f"Results saved: {r}")
    if Path("/kaggle/working").exists():
        print("On Kaggle, download them from this version's Output section.")
print("Then put them in your Downloads folder and tell Claude; it will bring them into the local site.")
"""


def build_notebook(models: list[str] | None = None, sample: int = 8, cases: str = "", suffix: str = "",
                   plan: str = DEFAULT_PLAN, run_title: str = "4B about 15 min, then 27B about an hour"
                   ) -> tuple[dict, dict]:
    blob, info = build_bundle()
    b64 = base64.b64encode(blob).decode()
    lines = "\n".join(b64[i:i + 120] for i in range(0, len(b64), 120))
    models = models or ["medgemma:4b", "medgemma:27b"]
    cells = [
        _md(INTRO.format(plan=plan)),
        _code(SETTINGS.format(models=models, sample=sample, cases=cases, suffix=suffix), "Settings"),
        _code(UNPACK.format(b64=lines), "1. Unpack the project code", hidden=True),
        _code(RUN, f"2. Run MedGemma on the cases ({run_title})"),
        _code(DOWNLOAD, "3. Download the results"),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    return nb, info


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="comma-separated, run in order (default 4B then 27B)")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--cases", default="", help="fixed comma-separated case ids (replaces --sample)")
    ap.add_argument("--suffix", default="", help="run name suffix, e.g. -40 -> runs/medgemma-27b-cloud-40")
    ap.add_argument("--plan", help="what the intro says this notebook runs")
    ap.add_argument("--run-title", help="time estimate shown on the run cell")
    ap.add_argument("--out", default=str(NOTEBOOK))
    a = ap.parse_args(argv)
    kw = {}
    if a.plan:
        kw["plan"] = a.plan
    if a.run_title:
        kw["run_title"] = a.run_title
    nb, info = build_notebook(a.models.split(",") if a.models else None, a.sample, a.cases, a.suffix, **kw)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1))
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, code {info['code_hash']}, data {info['data_hash']})")
    return out


if __name__ == "__main__":
    main()
