"""The cloud notebook bundle and the results importer (no GPU or model needed)."""

import base64
import io
import json
import re
import zipfile

import pytest

from bns.pipeline.run import load_case, run_case
from cloud import import_results
from bns.fingerprint import data_hash
from bns.synth import generate
from cloud.make_notebook import ROOT, build_bundle, build_notebook


def test_bundle_carries_code_only_and_the_recipe_for_the_cases():
    blob, info = build_bundle()
    names = set(zipfile.ZipFile(io.BytesIO(blob)).namelist())
    assert {"bns/pipeline/run.py", "bns/fingerprint.py", "cloud/run_cloud.py", "BUNDLE_INFO.json"} <= names
    assert not any(n.startswith("data/") or "__pycache__" in n for n in names)
    index = json.loads((ROOT / "data" / "index.json").read_text())
    assert info["data_hash"] == data_hash() and info["generator"] == generate.generator_info(index)
    first = (info["generator"].get("batches") or [info["generator"]])[0]
    assert {k: first[k] for k in ("n", "seed", "population")} == {"n": 200, "seed": 7, "population": "western"}


def test_notebook_fits_kaggle_1mb_limit():
    nb, _ = build_notebook()
    assert len(json.dumps(nb, indent=1).encode()) < 900_000


def test_generator_rebuilds_the_exact_case_set(tmp_path):
    """The cloud rebuilds the cases instead of shipping them; they must be byte-identical."""
    index = json.loads((ROOT / "data" / "index.json").read_text())
    generate.rebuild(generate.generator_info(index), tmp_path / "data")
    assert data_hash(tmp_path) == data_hash()


def test_a_later_batch_leaves_the_first_one_untouched(tmp_path):
    """A new seed's cases are added after P200: the seed-7 cases every earlier run used stay byte-identical."""
    generate.main(["--n", "200", "--seed", "7", "--population", "western", "--out", str(tmp_path / "data")])
    for i in (1, 77, 200):
        cid = f"P{i:03d}"
        assert (tmp_path / "data" / "cases" / f"{cid}.json").read_bytes() == \
            (ROOT / "data" / "cases" / f"{cid}.json").read_bytes()
    generate.main(["--n", "4", "--seed", "99", "--population", "western", "--out", str(tmp_path / "data"),
                   "--first", "201", "--append"])
    index = json.loads((tmp_path / "data" / "index.json").read_text())
    assert index["n"] == 204 and [b["first"] for b in index["batches"]] == [1, 201]
    assert [c["case_id"] for c in index["cases"][-4:]] == ["P201", "P202", "P203", "P204"]
    assert (tmp_path / "data" / "cases" / "P001.json").read_bytes() == (ROOT / "data" / "cases" / "P001.json").read_bytes()
    with pytest.raises(SystemExit):     # a batch may not overwrite cases already there
        generate.main(["--n", "2", "--seed", "5", "--out", str(tmp_path / "data"), "--first", "203", "--append"])


def test_notebook_embeds_a_bundle_that_unpacks():
    nb, info = build_notebook()
    assert nb["nbformat"] == 4 and all(isinstance(c["source"], list) for c in nb["cells"])
    src = "".join(nb["cells"][2]["source"])
    b64 = re.search(r'BUNDLE_B64 = """\n(.*?)\n"""', src, re.S).group(1)
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(b64.split()))))
    assert json.loads(z.read("BUNDLE_INFO.json"))["code_hash"] == info["code_hash"]



def test_notebook_can_run_one_model_on_a_fixed_case_list_under_its_own_name():
    nb, _ = build_notebook(["medgemma:27b"], cases="P050,P052", suffix="-40", plan="27B only.")
    settings = "".join(nb["cells"][1]["source"])
    ns = {}
    exec(settings.split("#@title Settings", 1)[-1], ns)
    assert ns["MODELS"] == ["medgemma:27b"] and ns["CASES"] == "P050,P052" and ns["RUN_SUFFIX"] == "-40"
    run = "".join(nb["cells"][3]["source"])
    assert '["--cases", CASES] if CASES' in run and '"-cloud" + RUN_SUFFIX' in run
    assert "27B only." in "".join(nb["cells"][0]["source"])
    default = "".join(build_notebook()[0]["cells"][1]["source"])
    assert "MODELS = ['medgemma:4b', 'medgemma:27b']" in default and "CASES = ''" in default

def _results_zip(tmp_path, name="medgemma-4b-cloud", cases=("P003", "P004"), info=None, extra=None):
    zpath = tmp_path / "res.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for cid in cases:
            z.writestr(f"runs/{name}/{cid}.json", json.dumps(run_case(load_case(cid), "rules"), default=str))
        z.writestr(f"runs/{name}/run_info.json", json.dumps(info or {
            "where": "Google Colab", "gpus": [{"name": "Tesla T4", "memory_gb": 15.0}],
            "bundle": {"data_hash": data_hash()}}))
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return zpath


def test_import_scores_results_locally(tmp_path):
    out = import_results.import_zip(_results_zip(tmp_path), runs_dir=tmp_path / "runs")
    assert out["name"] == "medgemma-4b-cloud" and out["headline"]["cases"] == 2
    assert (tmp_path / "runs" / "medgemma-4b-cloud" / "summary.json").exists()
    with pytest.raises(import_results.ImportProblem, match="already exists"):
        import_results.import_zip(_results_zip(tmp_path), runs_dir=tmp_path / "runs")


def test_import_rejects_paths_that_escape_the_run_folder(tmp_path):
    bad = _results_zip(tmp_path, extra={"runs/medgemma-4b-cloud/../../app.py.json": "{}"})
    with pytest.raises(import_results.ImportProblem, match="unexpected file"):
        import_results.import_zip(bad, runs_dir=tmp_path / "runs")
    mac = _results_zip(tmp_path, extra={"__MACOSX/runs/medgemma-4b-cloud/._P003.json": "x",
                                        "runs/medgemma-4b-cloud/.DS_Store": "x"})
    renamed = tmp_path / "renamed.zip"
    with zipfile.ZipFile(mac) as src, zipfile.ZipFile(renamed, "w") as dst:
        for m in src.infolist():
            dst.writestr(m.filename.replace("runs/", "runs-2/", 1), src.read(m))
    assert import_results.import_zip(renamed, runs_dir=tmp_path / "ren")["headline"]["cases"] == 2
    assert import_results.import_zip(mac, runs_dir=tmp_path / "mac")["headline"]["cases"] == 2
    bad = _results_zip(tmp_path, name="rules")
    with pytest.raises(import_results.ImportProblem, match="built-in"):
        import_results.import_zip(bad, runs_dir=tmp_path / "runs")


def test_import_refuses_results_made_from_other_cases(tmp_path):
    z = _results_zip(tmp_path, info={"where": "Kaggle", "bundle": {"data_hash": "0000"}})
    with pytest.raises(import_results.ImportProblem, match="different set of cases"):
        import_results.import_zip(z, runs_dir=tmp_path / "runs")
