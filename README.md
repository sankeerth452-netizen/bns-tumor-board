# BNS Tumour Board — Idea 1 (shared MedGemma)

A research prototype of the BNS text-only virtual tumour board for **lung and breast cancer**,
built as described in *BNS Design Option 01: Shared MedGemma backbone*:

> one frozen medical LLM does both clinical extraction and the six specialist agents;
> facts are extracted once into a shared case capsule that all six agents reuse.

Everything runs on **synthetic patients** generated from published statistics and guideline
rules, with an answer key written alongside every case. Nothing here is medical advice and
no clinical performance is claimed.

## Results so far (16 December 2026)

Full write-up: [docs/BNS_Tumour_Board_Detailed_Report.pdf](docs/BNS_Tumour_Board_Detailed_Report.pdf) (10 pages).

MedGemma 27B (Ollama `medgemma:27b`, 4-bit, on Kaggle 2 x T4) playing all six specialists:

| Run | Cases | New to the fixes? | Matches the answer key | Sent to the human board |
|---|---|---|---|---|
| 9 | 40 new cases from P001–P200 (seed 7) | yes | 81.3% | 6 of 40 |
| 13 | 40 held-out cases from P001–P200 | yes | 87.1% | 9 of 40 |
| 15 | the last 78 unseen cases from P001–P200 | yes | 86.8% | 23 of 78 |
| 17 | P201–P300 (seed 2026) | yes | 88.2% | 22 of 100 |
| 18 | P301–P400 (seed 2027) | yes | 91.3% | 17 of 100 |
| 19 | P401–P500 (seed 2028) | yes | 87.2% | 26 of 100 |
| 20 | P501–P600 (seed 2029) | yes | 92.3% | 16 of 100 |
| **17–20 pooled** | **400 new patients, 2,400 decisions** | yes | **89.7%** (95% range 88.2–91.2) | 81 of 400 |

- Runs 17–20: no plan that a safety rule flags passed as ready, and every case sent to the
  human board had a real mismatch (no false alarms). Extraction F1 is 98–99%.
- Many remaining mismatches are open guideline questions for the clinical lead, not clear errors.
- Run 21 (`cloud/make_notebook.py`, P601–P700, seed 2030) is built but not yet run.
- Every run's raw outputs are in `runs/<name>/`; `runs/rules/` is the rules-only check on P001–P200: it reproduces the answer key (100%).
- These are synthetic cases built from the same guidelines as the answer key, so this measures
  guideline-following, not care of real patients.

## Run it locally

```bash
uv venv --python 3.12 .venv
uv pip install -p .venv/bin/python -r requirements-dev.txt

.venv/bin/python -m bns.synth.generate --n 200 --seed 7          # synthetic cases + answer key
.venv/bin/python -m bns.pipeline.run --backend rules             # baseline, no model needed
.venv/bin/python -m uvicorn app:app --port 8020                  # website at http://localhost:8020
.venv/bin/python -m pytest -q                                    # tests
```

MedGemma 4B on a laptop (Ollama):

```bash
ollama pull medgemma:4b
.venv/bin/python -m bns.pipeline.run --backend ollama --sample 8   # leaves out P001/P002 (used for debugging)
```

An 8 GB laptop slows to a crawl while MedGemma runs, so real runs go to a free cloud GPU instead.

### MedGemma on a free cloud GPU (Google Colab or Kaggle)

```bash
.venv/bin/python cloud/make_notebook.py      # -> cloud/dist/BNS_MedGemma_cloud.ipynb (code + cases packed inside)
```

1. Open https://colab.research.google.com and choose *File > Upload notebook* > `cloud/dist/BNS_MedGemma_cloud.ipynb`.
2. Choose *Runtime > Change runtime type* > **T4 GPU** > *Save*, then *Runtime > Run all* (choose *Run anyway* if warned).
3. Keep the tab open. At the end the browser downloads `bns-results-medgemma-4b-cloud.zip` (about 10 to 20 min for 8 cases).
4. Bring it into the site:

```bash
.venv/bin/python cloud/import_results.py ~/Downloads/bns-results-medgemma-4b-cloud.zip
```

The notebook installs Ollama, downloads the model, checks the whole model sits on the GPU,
runs the same 8 cases a local `--sample 8` would pick, and records the GPU, model build and
settings in `run_info.json`. The site shows this next to the scores. The importer checks
the zip only holds `runs/<name>/` files, and that the results came from the same cases
(data hash). It then recomputes the scores here against the local answer key.

The notebook runs `MODELS = ["medgemma:4b", "medgemma:27b"]` in order and saves one zip per model.
On Colab's single 15 GB GPU the 27B step stops itself with a message. For **27B**, use Kaggle:
*File > Import notebook*, set *Accelerator* to **GPU T4 x2** and turn *Internet* on (Kaggle asks for
phone verification once), then *Save Version > Save & Run All (Commit)*, which keeps running after
you close the tab. Download both zips from the version's *Output*.
Ollama's `medgemma:27b` is the 4-bit **text-and-image** 27B (17 GB). The design names the text-only
27B at full precision, so treat 27B runs on Kaggle as a preview, not the final measurement.
Gemma 3's sliding-window attention also stops Ollama reusing the shared prompt prefix. Measure
prefix caching on vLLM, as below.

`python cloud/run_cloud.py --dry-run` runs the same steps with the rules backend and no GPU.

MedGemma 27B on a GPU later (vLLM; only the settings change):

```bash
vllm serve google/medgemma-27b-text-it --enable-prefix-caching
.venv/bin/python -m bns.pipeline.run --backend openai --base-url http://GPU_HOST:8000 \
    --model google/medgemma-27b-text-it --parallel 6
```

27B needs about 54 GB at full precision (design PDF); a 40 GB A100 needs a validated
quantised build or two GPUs. MedGemma is used under Google's Health AI Developer
Foundations terms.

## How the dummy data is made ("answers first, text second")

1. `bns/synth/patient.py` samples a true patient from cited distributions
   (SEER breast subtypes, CDC/SEER stage mix, EGFR 12.8% European vs 49.1% Asian, ...).
2. Stage is computed with real rules: lung **TNM 9th edition** (in force since Jan 2025),
   breast **AJCC 8th edition anatomic** stage (`bns/knowledge/staging.py`).
3. `bns/synth/documents.py` writes five report types with varied wording, abbreviations,
   cm/mm, negation and uncertainty, recording the exact character span of every fact.
4. Hard scenarios are injected: indeterminate lesions, conflicting tumour sizes, failed
   molecular tests, HER2 equivocal, receptors pending, no tissue yet, resource-limited centres.
5. Reference specialist opinions come from a locked guideline matrix
   (`bns/knowledge/matrix.py`) run through the same board step as the pipeline.

Every number and rule points at `bns/sources.py`. Values we could not source are marked
`ASSUMPTION` and listed on the website's *Synthetic data* page.

## Guideline sources and licences

The agents only read sources whose terms allow it: mainly **NCI PDQ** (US government,
copyright-free with credit). **NCCN** (licence excludes AI development/testing/training) and
**NICE** (AI use needs written permission and a licence) are deliberately excluded. Each
snippet in `bns/knowledge/guidelines.py` records whether it was checked word-for-word against
the source page, came from a summary, or is a placeholder.

## Pipeline (per case)

```
reports -> extract once per report (MedGemma + deterministic unit/spelling rules + quote grounding)
        -> case capsule (sources kept, conflicts flagged, stage computed)
        -> guideline retrieval per specialist (BM25 over the snippet library)
        -> six specialists on ONE model (shared capsule prefix + specialist suffix)
        -> CCI + safety rules -> DTER targeted re-runs -> board synthesis -> clinician review
```

**CCI and DTER are not defined in the design PDFs.** This build uses labelled working
definitions (`bns/pipeline/consensus.py`): CCI = mean of stage agreement, intent agreement,
flag respect and safety; DTER = re-run only the disagreeing specialists with targeted evidence,
escalate if CCI stays below 0.85 or a safety rule still fires. Replace them once defined.

## Honest caveats

- The rules baseline was written alongside the report templates, so its near-perfect score is
  a ceiling and a plumbing check, not real-world accuracy.
- MedGemma 4B on an 8 GB laptop is for checking the pipeline; the 27B model on a GPU is the real test.
- Reference opinions are a coarse rulebook for testing and need clinician review.
- Synthetic reports are cleaner than real ones; next step is real de-identified text
  (e.g. TCGA-Reports pathology reports).

## Layout

```
bns/sources.py              every external source + AI-use licence status
bns/schema.py               the fact schema (fields, allowed values, report types)
bns/knowledge/              staging, epidemiology, resources, guideline snippets, guideline matrix
bns/synth/                  patient sampler, report writer, generator CLI
bns/pipeline/               LLM client, extraction, capsule, retrieval, agents, CCI/DTER, runner
bns/eval/metrics.py         scoring against the answer key
cloud/                      one-file Colab/Kaggle notebook builder, GPU runner, results importer
app.py, web/                FastAPI site (plain HTML/CSS/JS)
data/                       generated cases (data/cases/P###.json) and index
runs/<name>/                pipeline outputs per case + summary.json
```
