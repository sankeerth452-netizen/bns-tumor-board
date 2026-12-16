"""Run the MedGemma evaluation on a free cloud GPU (Google Colab or Kaggle).

The notebook calls this; it also works on any Linux machine with an NVIDIA GPU:

    python cloud/run_cloud.py --model medgemma:4b --sample 8
    python cloud/run_cloud.py --model medgemma:27b --sample 8      # Kaggle, GPU T4 x2
    python cloud/run_cloud.py --dry-run --sample 8                  # no GPU, rules backend

Steps: check the GPU -> install Ollama if missing -> start it -> download the model ->
load it and check it sits fully on the GPU -> run bns.pipeline.run on the same stratified
sample a local `--sample N` would pick -> record where it ran (run_info.json) -> zip
runs/<name> so it can be imported into the local site with cloud/import_results.py.
Only the standard library is used here, so it works before anything is installed.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OLLAMA = "http://127.0.0.1:11434"
NUM_CTX = 8192          # must match bns.pipeline.llm.Client, or Ollama reloads the model per call
GPU_MEMORY_NEEDED_GB = {"4b": 6, "27b": 21}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check)


def where() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "Kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "COLAB_GPU" in os.environ:
        return "Google Colab"
    return {"Darwin": "a Mac", "Linux": "a Linux machine", "Windows": "a Windows PC"}.get(platform.system(), "this machine")


def gpus() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in out.strip().splitlines():
        name, _, mem = line.rpartition(",")
        if name.strip():
            found.append({"name": name.strip(), "memory_gb": round(int(mem.strip()) / 1024, 1)})
    return found


def _get(path: str, timeout: float = 5) -> dict:
    with urllib.request.urlopen(f"{OLLAMA}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def _post(path: str, body: dict, timeout: float = 900):
    req = urllib.request.Request(f"{OLLAMA}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def ollama_up() -> bool:
    try:
        _get("/api/version", timeout=2)
        return True
    except (urllib.error.URLError, OSError):
        return False


def install_ollama() -> None:
    if shutil.which("ollama"):
        return
    print("Installing Ollama (about a minute)...", flush=True)
    no_net = ("Could not install Ollama. The notebook probably has no internet access.\n"
              "  Kaggle: Settings > Internet > On (Kaggle asks for phone verification once), then run again.")
    try:
        if shutil.which("apt-get"):
            # The installer unpacks a .tar.zst, and Colab/Kaggle images ship without zstd.
            sh("apt-get update -qq && apt-get install -y -qq zstd pciutils lshw > /dev/null")
        sh("curl -fsSL https://ollama.com/install.sh | sh > /dev/null")
    except subprocess.CalledProcessError:
        raise SystemExit(no_net) from None
    if not shutil.which("ollama"):
        raise SystemExit(no_net)


def start_ollama(parallel: int, log_path: Path) -> subprocess.Popen | None:
    if ollama_up():
        print("Ollama is already running (its own parallel setting applies).", flush=True)
        return None
    env = dict(os.environ, OLLAMA_NUM_PARALLEL=str(parallel), OLLAMA_KEEP_ALIVE="2h",
               OLLAMA_HOST="127.0.0.1:11434")
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    atexit.register(proc.terminate)   # also on an early stop, so a later run never inherits this server
    for _ in range(60):
        if ollama_up():
            return proc
        time.sleep(1)
    raise SystemExit(f"Ollama did not start; see {log_path}")


def pull(model: str) -> None:
    print(f"Downloading {model} (first time only)...", flush=True)
    last: dict[str, int] = {}
    with _post("/api/pull", {"model": model}, timeout=7200) as r:
        for line in r:
            ev = json.loads(line)
            if "error" in ev:
                raise SystemExit(f"Could not download {model}: {ev['error']}")
            total, done, digest = ev.get("total"), ev.get("completed"), ev.get("digest", "")
            if total and done and total > 50_000_000:
                p = int(100 * done / total)
                if p >= last.get(digest, -10) + 10:
                    print(f"  {model}: {p}% of {total / 1e9:.1f} GB", flush=True)
                    last[digest] = p
            elif ev.get("status") == "success":
                print(f"  {model}: downloaded", flush=True)


def load_and_check(model: str) -> dict:
    """Load the model with the context size the pipeline uses; report how much is on the GPU."""
    with _post("/api/generate", {"model": model, "keep_alive": "2h", "options": {"num_ctx": NUM_CTX}}) as r:
        r.read()
    tags = {m["name"]: m for m in _get("/api/tags")["models"]}
    tag = tags.get(model) or tags.get(model + ":latest") or {}
    ps = next((m for m in _get("/api/ps")["models"] if m["name"] in (model, model + ":latest")), {})
    share = round(ps["size_vram"] / ps["size"], 3) if ps.get("size") else None
    details = tag.get("details", {})
    return {"model_digest": (tag.get("digest") or "")[:12], "quantization": details.get("quantization_level"),
            "parameter_size": details.get("parameter_size"), "family": details.get("family"),
            "loaded_size_gb": round(ps.get("size", 0) / 1e9, 1), "gpu_share": share,
            "ollama_version": _get("/api/version").get("version")}


def prepare_cases(bundle: dict | None) -> None:
    """Rebuild the synthetic cases from the generator (the notebook carries code only) and
    prove they are byte-for-byte the ones the local site scores against."""
    from bns.fingerprint import data_hash

    if bundle is None:          # running from the project folder itself: its data/ is the truth
        return
    if not (ROOT / "data" / "index.json").exists():
        g = bundle["generator"]
        seeds = ", ".join(str(b["seed"]) for b in g.get("batches") or [g])
        print(f"Rebuilding the {bundle['cases']} synthetic cases (seed {seeds})...", flush=True)
        from bns.synth.generate import rebuild
        rebuild(g)
    got = data_hash()
    if got != bundle["data_hash"]:
        raise SystemExit(f"The rebuilt cases differ from the Mac's (fingerprint {got}, expected "
                         f"{bundle['data_hash']}), so the scores would not be comparable. Tell Claude.")
    print(f"Cases match the Mac's copy (fingerprint {got}).", flush=True)


def zip_results(name: str, out_dir: Path, log_path: Path | None) -> Path:
    run_dir = ROOT / "runs" / name
    if log_path and log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()[-400:]
        (run_dir / "ollama.log").write_text("\n".join(lines) + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"bns-results-{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run_dir.iterdir()):
            if f.is_file():
                z.write(f, f"runs/{name}/{f.name}")
    return zpath


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma:4b")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--cases", help="comma-separated case ids instead of a sample")
    ap.add_argument("--parallel", type=int, help="requests at once (default 6 for 4B, 2 for 27B)")
    ap.add_argument("--name", help="run name (default <model>-cloud)")
    ap.add_argument("--out", default=str(ROOT), help="folder for the results zip")
    ap.add_argument("--dry-run", action="store_true", help="no GPU or model: rules backend, to test the plumbing")
    ap.add_argument("--force", action="store_true", help="run even if the GPU looks too small")
    a = ap.parse_args(argv)

    size = "27b" if "27b" in a.model else "4b"
    parallel = a.parallel or (6 if size == "4b" else 2)
    name = a.name or ("cloud-dry-run" if a.dry_run else f"{a.model.replace('/', '_').replace(':', '-')}-cloud")
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle_file = ROOT / "BUNDLE_INFO.json"
    info = {"where": where(), "gpus": [], "model": None if a.dry_run else a.model, "backend": "ollama",
            "parallel": parallel, "sample": None if a.cases else a.sample, "cases": a.cases,
            "bundle": json.loads(bundle_file.read_text()) if bundle_file.exists() else None,
            "python": platform.python_version(), "started_at": now()}
    log_path = ROOT / "ollama.log"
    server = None
    try:
        import httpx  # noqa: F401 - the pipeline's only dependency; Colab and Kaggle ship it
    except ImportError:
        sh(f"{sys.executable} -m pip install -q 'httpx>=0.27'")
    prepare_cases(info["bundle"])

    if a.dry_run:
        info.update(backend="rules", where=f"{info['where']} (dry run, no model)")
        log_path = None
    else:
        info["gpus"] = gpus()
        if not info["gpus"]:
            raise SystemExit("No GPU found.\n  Colab: Runtime > Change runtime type > T4 GPU > Save, then Run all again.\n"
                             "  Kaggle: Settings > Accelerator > GPU T4 x2, then Run all again.")
        vram = sum(g["memory_gb"] for g in info["gpus"])
        print(f"GPU: {', '.join(g['name'] + ' ' + str(g['memory_gb']) + ' GB' for g in info['gpus'])}", flush=True)
        if vram < GPU_MEMORY_NEEDED_GB[size] and not a.force:
            raise SystemExit(f"{a.model} needs about {GPU_MEMORY_NEEDED_GB[size]} GB of GPU memory and this machine "
                             f"has {vram:.0f} GB, so part of it would run on the CPU and crawl. "
                             "For 27B use Kaggle with GPU T4 x2 (two 15 GB cards).")
        install_ollama()
        server = start_ollama(parallel, log_path)
        pull(a.model)
        info.update(load_and_check(a.model))
        print(f"Model loaded: {info['loaded_size_gb']} GB, {round(100 * (info['gpu_share'] or 0))}% on the GPU, "
              f"{parallel} requests at once.", flush=True)
        if (info["gpu_share"] or 0) < 0.99:
            print("WARNING: part of the model is on the CPU, so it will be slow and the timings are not "
                  "representative.", flush=True)
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=1))

    from bns.pipeline import run as runner
    args = ["--backend", info["backend"], "--name", name, "--resume"]
    args += ["--cases", a.cases] if a.cases else ["--sample", str(a.sample)]
    if not a.dry_run:
        args += ["--model", a.model, "--base-url", OLLAMA, "--parallel", str(parallel)]
    t0 = time.time()
    runner.main(args)
    done = sorted(p.stem for p in run_dir.glob("P*.json"))
    info.update(finished_at=now(), wall_seconds=round(time.time() - t0, 1), cases_done=len(done), case_ids=done)
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=1))
    zpath = zip_results(name, Path(a.out), log_path)
    if server:
        # Free the GPU so the next model in the notebook starts clean with its own settings.
        server.terminate()
        server.wait(timeout=30)
    print(f"\nFinished {len(done)} cases in {info['wall_seconds'] / 60:.1f} min. Results: {zpath}", flush=True)
    print(f"RESULTS_ZIP={zpath}", flush=True)
    return zpath


if __name__ == "__main__":
    main()
