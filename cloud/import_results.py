"""Bring a cloud results zip into the local site.

    .venv/bin/python cloud/import_results.py ~/Downloads/bns-results-medgemma-4b-cloud.zip [--replace]

Checks before copying anything: every file sits under runs/<one name>/ with a plain file
name (no paths that could escape the folder), each case result names a case that exists
here, and the cases were the same ones this copy has (data hash in run_info.json). The
summary is then recomputed locally against the local answer key.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bns.fingerprint import data_hash  # noqa: E402

# runs/<name>/<file>; macOS renames the outer folder to "runs-2" etc. when re-zipping a copy.
MEMBER = re.compile(r"^runs(?:-\d+)?/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+\.(?:json|log))$")
MAX_BYTES = 50_000_000


class ImportProblem(ValueError):
    pass


def _junk(filename: str) -> bool:
    """Files macOS adds when it re-zips a folder (resource forks, Finder settings)."""
    base = filename.rsplit("/", 1)[-1]
    return filename.startswith("__MACOSX/") or base.startswith("._") or base == ".DS_Store"


def check_zip(z: zipfile.ZipFile) -> tuple[str, list[zipfile.ZipInfo]]:
    names, keep = set(), []
    for m in z.infolist():
        if m.is_dir() or _junk(m.filename):
            continue
        hit = MEMBER.match(m.filename)
        if not hit or ".." in m.filename:
            raise ImportProblem(f"unexpected file in the zip: {m.filename!r}")
        if m.file_size > MAX_BYTES:
            raise ImportProblem(f"file too large: {m.filename}")
        names.add(hit.group(1))
        keep.append(m)
    if len(names) != 1:
        raise ImportProblem(f"expected one run folder, found {sorted(names) or 'none'}")
    name = names.pop()
    if name in ("rules", "gold"):
        raise ImportProblem(f"refusing to overwrite the built-in run {name!r}")
    return name, keep


def import_zip(zip_path: Path, runs_dir: Path | None = None, replace: bool = False) -> dict:
    from bns.eval import metrics

    runs_dir = runs_dir or metrics.RUNS
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as tmp:
        name, members = check_zip(z)
        src = Path(tmp) / "runs" / name
        src.mkdir(parents=True)
        for m in members:          # only the checked files, written under fixed names
            (src / MEMBER.match(m.filename).group(2)).write_bytes(z.read(m))
        info_p = src / "run_info.json"
        info = json.loads(info_p.read_text()) if info_p.exists() else {}
        cases = sorted(src.glob("P*.json"))
        if not cases:
            log = (src / "ollama.log").read_text()[-1500:] if (src / "ollama.log").exists() else ""
            raise ImportProblem(f"the run produced no case results. Run info: {json.dumps(info)[:600]}\n{log}")
        theirs = (info.get("bundle") or {}).get("data_hash")
        if theirs and theirs != data_hash():
            raise ImportProblem("these results were made from a different set of cases than this copy has "
                                f"(cloud {theirs}, here {data_hash()}); rebuild the notebook and run it again")
        for p in cases:
            res = json.loads(p.read_text())
            if res.get("case_id") != p.stem or not (metrics.CASES / p.name).exists():
                raise ImportProblem(f"{p.name} does not match a local case")
            missing = {"round1", "final", "capsule", "dter", "board"} - res.keys()
            if missing:
                raise ImportProblem(f"{p.name} is missing {sorted(missing)}")
        dest = runs_dir / name
        if dest.exists():
            if not replace:
                raise ImportProblem(f"runs/{name} already exists; pass --replace to overwrite it")
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    old = metrics.RUNS
    metrics.RUNS = runs_dir
    try:
        summary = metrics.write_summary(name)
    finally:
        metrics.RUNS = old
    return {"name": name, "info": info, "headline": summary["headline"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args(argv)
    try:
        out = import_zip(a.zip.expanduser(), replace=a.replace)
    except ImportProblem as e:
        raise SystemExit(f"Not imported: {e}")
    info, h = out["info"], out["headline"]
    gpu = ", ".join(g["name"] for g in info.get("gpus", [])) or "no GPU"
    print(f"Imported runs/{out['name']}: {h['cases']} cases from {info.get('where', '?')} ({gpu})")
    print(json.dumps(h, indent=1))


if __name__ == "__main__":
    main()
