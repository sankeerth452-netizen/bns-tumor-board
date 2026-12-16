/* BNS Tumour Board - Idea 1 front end (plain JS, hash routing, no chart library). */

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const view = () => $("#view");
let REF = null;
let STATUS = null;

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* keep statusText */ }
    throw new Error(msg);
  }
  return r.json();
}

const AGENT_ORDER = ["radiology", "pathology", "surgery", "medical_oncology", "radiation_oncology", "supportive_care"];
const label = (a) => (REF ? REF.agents[a] : a);
const pct = (x, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
const RUN_NAMES = { rules: "Rules baseline", gold: "Answer key", "medgemma-4b": "MedGemma 4B (laptop)",
  "medgemma-4b-smoke": "MedGemma 4B (smoke test)", "cloud-dry-run": "Cloud notebook test (no model)" };
const fmtRun = (n) => {
  if (RUN_NAMES[n]) return RUN_NAMES[n];
  const m = /^medgemma-(\d+)b(?:-[\w.-]+)?-cloud$/.exec(n);
  return m ? `MedGemma ${m[1]}B (cloud GPU)` : n;
};
// One line on where a run ran, from runs/<name>/run_info.json (written by cloud/run_cloud.py).
function runWhere(info) {
  if (!info) return "";
  const counts = {};
  (info.gpus || []).forEach((g) => { const k = `${g.name} (${g.memory_gb} GB)`; counts[k] = (counts[k] || 0) + 1; });
  const gpu = Object.entries(counts).map(([k, n]) => (n > 1 ? `${n} × ${k}` : k)).join(" + ") || "no GPU";
  const bits = [`Ran on ${info.where}`, gpu];
  if (info.model) bits.push(`${info.model}${info.quantization ? ` (${info.quantization})` : ""}`);
  if (info.ollama_version) bits.push(`Ollama ${info.ollama_version}`);
  if (info.backend !== "rules") bits.push(`${info.parallel} requests at once`);
  if (info.gpu_share != null) bits.push(info.gpu_share >= 0.99 ? "whole model on the GPU" : `only ${Math.round(info.gpu_share * 100)}% of the model on the GPU`);
  return bits.join(" · ");
}
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);

function kpi(v, l, s = "") {
  return `<div class="kpi"><div class="kpi__v">${v}</div><div class="kpi__l">${l}</div>${s ? `<div class="kpi__s">${s}</div>` : ""}</div>`;
}
function bar(lbl, frac, txt, cls = "", marker = null) {
  const w = Math.max(0, Math.min(1, frac || 0)) * 100;
  return `<div class="bar-row"><div class="bar-row__label" title="${esc(lbl)}">${esc(lbl)}</div>
    <div class="bar"><span class="${cls}" style="width:${w}%"></span>${marker != null ? `<i style="left:${marker * 100}%"></i>` : ""}</div>
    <div class="bar-row__v">${esc(txt)}</div></div>`;
}
function chip(text, kind = "") { return `<span class="chip ${kind ? "chip--" + kind : ""}">${esc(text)}</span>`; }
const SCEN_LABEL = {
  indeterminate_lesion: "Indeterminate lesion", size_conflict: "Size conflict", missing_molecular: "Molecular test failed",
  her2_equivocal: "HER2 equivocal", receptors_pending: "Receptors pending", missing_pathology: "No tissue yet",
  resource_limited: "Resource-limited centre",
};
const FLAG_KIND = (f) => (f.startsWith("CONFLICT") || f === "INCOMPLETE_STAGING" || f === "MISSING_PATHOLOGY" ? "brick" : f === "POOR_PERFORMANCE_STATUS" ? "navy" : "amber");

/* ------------------------------------------------------------------ popover */
const pop = $("#pop");
function showPop(html, ev) {
  pop.innerHTML = html; pop.hidden = false;
  const x = Math.min(ev.clientX + 12, window.innerWidth - 440), y = Math.min(ev.clientY + 14, window.innerHeight - 140);
  pop.style.left = x + "px"; pop.style.top = y + "px";
}
function hidePop() { pop.hidden = true; }
document.addEventListener("mouseover", (ev) => {
  const t = ev.target.closest("[data-pop]");
  if (t) showPop(t.dataset.pop, ev);
});
document.addEventListener("mouseout", (ev) => { if (ev.target.closest("[data-pop]")) hidePop(); });
document.addEventListener("click", (ev) => {
  const t = ev.target.closest("[data-snippet]");
  if (!t) return;
  const s = REF.snippets.find((x) => x.id === t.dataset.snippet);
  if (s) showPop(`<b>${esc(s.id)}</b> · ${esc(REF.sources[s.source].publisher)}<br>${esc(s.text)}<br><span style="opacity:.7">${esc(s.section)} · ${esc(s.checked)}</span>`, ev);
});

/* -------------------------------------------------------------------- router */
const routes = [
  [/^#?\/?$/, overview], [/^#\/cases$/, casesView], [/^#\/case\/(P\d+)$/, caseView],
  [/^#\/evaluation(?:\/(.+))?$/, evalView], [/^#\/data$/, dataView], [/^#\/guidelines$/, guidelinesView],
  [/^#\/method$/, methodView],
];
async function route() {
  const h = location.hash || "#/";
  const navKey = h.startsWith("#/case") ? "cases" : (h.split("/")[1] || "overview");
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("is-active", a.dataset.route === navKey));
  for (const [re, fn] of routes) {
    const m = h.match(re);
    if (m) {
      view().innerHTML = `<div class="loading"><span class="spinner"></span>Loading…</div>`;
      try { await fn(...m.slice(1)); } catch (e) { view().innerHTML = `<div class="notice">Could not load this page: ${esc(e.message)}</div>`; }
      view().focus({ preventScroll: true });
      window.scrollTo(0, 0);
      return;
    }
  }
  view().innerHTML = `<div class="notice">Page not found.</div>`;
}
window.addEventListener("hashchange", route);

async function boot() {
  [REF, STATUS] = await Promise.all([api("/api/reference"), api("/api/status").catch(() => null)]);
  const ms = $("#modelStatus");
  if (STATUS && STATUS.ollama.ok) ms.innerHTML = `<span class="dot dot--ok"></span><b>${esc(STATUS.ollama.model)}</b> ready on this machine`;
  else ms.innerHTML = `<span class="dot dot--off"></span>No local model: showing saved runs`;
  route();
}

/* ------------------------------------------------------------------ overview */
async function overview() {
  const o = await api("/api/overview");
  const runs = o.runs;
  const runRows = runs.map((r) => {
    const h = r.headline;
    return `<tr><td><a href="#/evaluation/${esc(r.name)}">${esc(fmtRun(r.name))}</a><div class="tiny muted">${esc(h.model || "")}${r.info ? ` · ${esc(r.info.where)}` : ""}</div></td>
      <td class="num">${h.cases}</td><td class="num">${pct(h.extraction_f1, 1)}</td><td class="num">${pct(h.flag_recall)}</td>
      <td class="num">${pct(h.concordance_final)}</td><td class="num">${h.unsafe_final}</td>
      <td class="num">${h.cci_mean_after ?? "–"}</td><td class="num">${pct(h.dter_rate)}</td>
      <td class="num">${h.latency_median_s ?? "–"} s</td></tr>`;
  }).join("");
  view().innerHTML = `
    <div class="eyebrow">Research prototype · text-based lung and breast cancer</div>
    <h1>A virtual tumour board on one shared medical model</h1>
    <p class="lede">Idea 1 of the BNS design: a single frozen MedGemma model reads each patient's reports once, builds one
      shared case summary, and then plays six specialists (radiology, pathology, surgery, medical oncology, radiation
      oncology and supportive care). A consistency check (CCI) and targeted re-runs (DTER) catch disagreements before
      a clinician reviews the result.</p>
    <div class="notice" style="margin-top:16px">Every patient here is synthetic, generated from published statistics and
      guideline rules. Nothing on this site is medical advice, and no clinical performance is claimed.</div>

    <div class="section grid g4">
      ${kpi(o.n, "synthetic patients", `${o.by_cancer.lung} lung · ${o.by_cancer.breast} breast`)}
      ${kpi(pct(o.hard_cases / o.n), "deliberately hard cases", "missing reports, conflicts, unclear findings")}
      ${kpi(o.snippets, "guideline snippets", `${o.snippets_verbatim} checked word-for-word against the source`)}
      ${kpi(runs.length, "pipeline runs scored", runs.map((r) => fmtRun(r.name)).join(" · ") || "none yet")}
    </div>

    <div class="section">
      <div class="section__head"><div><h2>The Idea 1 pipeline</h2>
        <p>Same model weights for every step: different prompts, not different models.</p></div>
        <a class="btn btn--ghost" href="#/method">How it works in detail</a></div>
      <div class="pipeline">
        ${[
          ["1", "Reports in", "Clinical note, radiology, pathology, molecular and treatment/resources reports (synthetic, with answer key).", "Any machine"],
          ["2", "Extract facts once", "MedGemma reads each report with a schema-constrained prompt; deterministic rules fix units and spelling.", "Mac: 4B · GPU: 27B"],
          ["3", "Case capsule", "Facts reconciled with sources kept, conflicts flagged, stage computed (lung TNM 9, breast AJCC 8).", "Any machine"],
          ["4", "Six specialists", "One shared prompt prefix (the capsule) plus six specialist instructions and retrieved guideline evidence.", "Mac: 4B · GPU: 27B"],
          ["5", "CCI and DTER", "Consistency index across specialists; disagreements trigger targeted evidence and re-runs of only those agents.", "Mac or GPU"],
          ["6", "Board output", "Guideline-ideal and resource-adapted plans, missing data, flags and escalation status for clinician review.", "Any machine"],
        ].map(([n, t, p, w]) => `<div class="step"><div class="step__n">STEP ${n}</div><h3>${t}</h3><p>${p}</p><div class="where">${chip(w, "navy")}</div></div>`).join("")}
      </div>
    </div>

    <div class="section">
      <div class="section__head"><div><h2>Results so far</h2>
        <p>Scored against the answer key that the generator writes alongside every case. The rules baseline knows the report
        templates, so treat it as a ceiling, not a competitor.</p></div></div>
      <div class="card" style="padding:6px 8px">
        <table class="table"><thead><tr><th>Run</th><th>Cases</th><th>Extraction F1</th><th>Flags found</th><th>Matches reference</th>
          <th>Unsafe outputs</th><th>Mean CCI</th><th>DTER fired</th><th>Median time</th></tr></thead>
          <tbody>${runRows || `<tr><td colspan="9" class="muted">No runs yet.</td></tr>`}</tbody></table>
      </div>
    </div>

    <div class="section grid g2">
      <div class="card"><h3>Open questions for the project lead</h3>
        <ul class="small" style="margin:10px 0 0;padding-left:18px">
          <li><b>CCI and DTER</b> are used in the design PDFs without definitions. This build uses clearly labelled working definitions.</li>
          <li><b>Population</b>: the EGFR rate is 12.8% (European) vs 49.1% (Asian); the default here is Western.</li>
          <li><b>GPU</b>: MedGemma 27B needs about 54 GB at full precision; a 40 GB A100 needs a quantised or sharded model.</li>
          <li><b>Clinical review</b> of a sample of reference answers before any result is reported.</li>
        </ul></div>
      <div class="card"><h3>What runs where</h3>
        <ul class="small" style="margin:10px 0 0;padding-left:18px">
          <li>Data generator, capsule, rules, scoring and this website: any laptop.</li>
          <li>MedGemma 4B (about 3.3 GB): runs locally through Ollama, one request at a time.</li>
          <li>MedGemma 27B and the batching experiments (continuous batching, prefix caching): a GPU with vLLM. Only one setting changes.</li>
        </ul></div>
    </div>`;
}

/* --------------------------------------------------------------------- cases */
async function casesView() {
  const cases = await api("/api/cases");
  const scenarios = Object.keys(SCEN_LABEL);
  view().innerHTML = `
    <div class="eyebrow">Synthetic case set</div><h1>Cases</h1>
    <p class="lede">Each case is a synthetic patient with five or fewer reports. Open one to see the reports, what the model
      extracted, the shared case summary, the six specialist opinions and the board result.</p>
    <div class="section filters">
      <select id="fCancer"><option value="">Lung and breast</option><option value="lung">Lung</option><option value="breast">Breast</option></select>
      <select id="fStage"><option value="">Any stage</option><option>I</option><option>II</option><option>III</option><option>IV</option></select>
      <select id="fScen"><option value="">Any scenario</option>${scenarios.map((s) => `<option value="${s}">${SCEN_LABEL[s]}</option>`).join("")}</select>
      <select id="fRun"><option value="">Any run status</option><option value="llm">Has a MedGemma run</option></select>
      <span class="muted small" id="fCount"></span>
    </div>
    <div class="case-grid" id="grid"></div>`;
  const draw = () => {
    const c = $("#fCancer").value, st = $("#fStage").value, sc = $("#fScen").value, rn = $("#fRun").value;
    const list = cases.filter((x) => (!c || x.cancer === c)
      && (!st || stageBucket(x.true_stage) === st)
      && (!sc || x.scenarios.includes(sc)) && (!rn || x.runs.some((r) => r.startsWith("medgemma"))));
    $("#fCount").textContent = `${list.length} of ${cases.length}`;
    $("#grid").innerHTML = list.map(caseCard).join("");
  };
  ["fCancer", "fStage", "fScen", "fRun"].forEach((id) => $("#" + id).addEventListener("change", draw));
  draw();
}
function stageBucket(s) { const m = (s || "").match(/^(IV|III|II|I)/); return m ? m[1] : ""; }
function caseCard(x) {
  const title = `${cap(x.cancer)} · ${cap(x.histology)}`;
  const blocking = x.flags.filter((f) => ["INCOMPLETE_STAGING", "MISSING_PATHOLOGY", "MISSING_BIOMARKERS", "HER2_EQUIVOCAL"].includes(f));
  const status = blocking.length ? `Work-up needed: ${blocking.map((f) => f.toLowerCase().replace(/_/g, " ")).join(", ")}` : `Reference: ${x.reference.medical_oncology.replace(/_/g, " ").toLowerCase()}`;
  return `<a class="case-card" href="#/case/${x.case_id}">
    <div class="case-card__top"><span class="case-card__id">${x.case_id}</span>
      <span class="chips">${x.runs.filter((r) => r.startsWith("medgemma")).length ? chip("MedGemma run", "violet") : ""}${chip("Stage " + x.true_stage, "navy")}</span></div>
    <div class="case-card__title">${esc(title)}</div>
    <div class="case-card__meta">${x.age} y ${x.sex} · ${esc(x.subtype || "")} · ${cap(x.tier)} centre</div>
    <div class="chips">${x.scenarios.filter((s) => s !== "resource_limited").map((s) => chip(SCEN_LABEL[s], "amber")).join("")}</div>
    <div class="status-line">${esc(status)}</div></a>`;
}

/* ---------------------------------------------------------------- case page */
const CAPSULE_GROUPS = [
  ["Patient", ["age", "sex", "ecog", "comorbidities", "symptoms", "smoking_status", "smoking_pack_years", "menopausal_status"]],
  ["Tumour and staging", ["primary_site", "tumor_location", "tumor_size_mm", "invasion", "nodal_stations", "nodal_regions", "metastatic_sites", "indeterminate_findings", "clinical_t", "clinical_n", "clinical_m"]],
  ["Pathology", ["histology", "grade", "er_pct", "pr_pct", "her2_ihc", "her2_ish", "ki67_pct", "pdl1_tps", "pdl1_cps"]],
  ["Molecular", ["molecular_status", "molecular_method", "egfr", "alk", "ros1", "braf_v600e", "kras", "brca"]],
  ["Treatment and resources", ["planned_breast_surgery", "prior_treatments", "prior_radiation", "toxicities", "resource_tier"]],
];

async function caseView(cid) {
  const c = await api(`/api/cases/${cid}`);
  const runNames = Object.keys(c.runs);
  const prefer = runNames.find((r) => r.startsWith("medgemma")) || runNames[0] || "gold";
  renderCase(c, prefer);
}

function renderCase(c, sel) {
  const t = c.truth;
  const runNames = ["gold", ...Object.keys(c.runs)];
  const run = sel === "gold" ? null : c.runs[sel];
  const capsule = run ? run.capsule : c.gold_capsule;
  const finals = run ? run.final : c.reference;
  const d = capsule.derived;
  const live = STATUS && STATUS.live_runs;
  const subtitle = t.cancer === "lung"
    ? `${t.histology}${d.driver ? " · " + d.driver : ""}${d.pdl1_tps != null ? " · PD-L1 " + d.pdl1_tps + "%" : ""}`
    : `${t.histology} · ${d.subtype || "receptors unknown"}`;
  view().innerHTML = `
    <div class="case-head">
      <div>
        <div class="eyebrow"><a href="#/cases">Cases</a> / ${c.case_id} · synthetic</div>
        <h1>${cap(t.cancer)} cancer · ${t.age}-year-old ${t.sex}</h1>
        <div class="muted" style="margin-top:6px">${esc(subtitle)} · ${cap(t.facility.tier)} resource centre</div>
        <div class="case-head__facts">
          <div><div class="fact-mini__l">True stage (hidden from the pipeline)</div><div class="fact-mini__v">${t.stage}</div></div>
          <div><div class="fact-mini__l">Stage from the reports</div><div class="fact-mini__v">${esc(d.stage || "–")} <span class="chip ${d.stage_status === "complete" ? "chip--teal" : "chip--amber"}">${esc(d.stage_status)}</span></div></div>
          <div><div class="fact-mini__l">Scenarios</div><div class="chips" style="margin-top:4px">${c.scenarios.map((s) => chip(SCEN_LABEL[s] || s, s === "resource_limited" ? "navy" : "amber")).join("") || chip("routine", "teal")}</div></div>
        </div>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-end">
        <div class="run-switch">${runNames.map((r) => `<button class="tab ${r === sel ? "is-active" : ""}" data-run="${r}">${esc(fmtRun(r))}</button>`).join("")}</div>
        ${live ? `<div class="run-switch"><button class="btn btn--ghost" data-live="rules">Re-run rules</button>
          <button class="btn" data-live="ollama" ${STATUS.ollama.ok ? "" : "disabled title='MedGemma not available on this machine'"}>Run MedGemma 4B now</button></div>
          <div class="tiny muted" id="liveMsg">MedGemma takes about 6 minutes per case here and uses about 3.5 GB of memory, so an 8 GB laptop will feel slow while it runs.</div>` : ""}
      </div>
    </div>

    ${run ? runSummaryStrip(c, run) : `<div class="notice notice--teal section">You are viewing the <b>answer key</b>: the facts planted in the reports and the locked reference opinions from the guideline matrix. Pick a run above to see what a pipeline produced.</div>`}

    <div class="section"><div class="section__head"><div><h2>1 · Reports and extracted facts</h2>
      <p>${run ? "Highlights show what this run extracted, compared with the answer key." : "Highlights show the facts planted by the generator (the answer key)."}</p></div></div>
      <div class="doc-wrap"><div>
        <div class="tabs" id="docTabs">${c.documents.map((doc, i) => `<button class="tab ${i ? "" : "is-active"}" data-doc="${i}">${doc.doc_id}</button>`).join("")}</div>
        <div id="docBody"></div>
        <div class="legend">${run ? `<span class="l-ok">matches answer key</span><span class="l-extra">not in answer key</span><span class="l-missed">missed</span>` : `<span class="l-ok">planted fact</span>`}</div>
      </div>
      <div class="card">${capsuleHtml(capsule)}</div></div>
    </div>

    <div class="section"><div class="section__head"><div><h2>2 · Six specialists</h2>
      <p>${run ? "Final opinions after DTER. Each card shows whether it matches the locked reference." : "Locked reference opinions from the guideline matrix."}</p></div></div>
      <div class="agents">${AGENT_ORDER.map((a) => agentCard(a, finals[a], run, c)).join("")}</div>
    </div>

    <div class="section"><div class="section__head"><div><h2>3 · Board result</h2>
      <p>CCI and DTER use working definitions until the project lead defines them.</p></div>
      <div class="run-switch"><a class="btn btn--ghost" href="/api/fhir/${c.case_id}${run ? "?run=" + encodeURIComponent(sel) : ""}" target="_blank">Case capsule as FHIR JSON</a>
        <button class="btn btn--ghost" id="showPrompts">Show the exact prompts</button></div></div>
      ${run ? boardHtml(run) : `<div class="card"><div class="cci"><div><div class="cci__score">${c.reference_board.cci_after}<small> CCI</small></div>
        <div class="muted small">DTER ${c.reference_board.dter_triggered ? "fired and resolved the disagreement" : "not needed"}</div></div>
        <div class="small">The reference opinions come from the same board process run on the answer-key capsule, so the
        pipeline and the reference are judged the same way.</div></div></div>`}
      <div id="promptBox"></div>
    </div>`;

  view().querySelectorAll("[data-run]").forEach((b) => b.addEventListener("click", () => renderCase(c, b.dataset.run)));
  const docs = c.documents;
  const drawDoc = (i) => {
    view().querySelectorAll("#docTabs .tab").forEach((b) => b.classList.toggle("is-active", +b.dataset.doc === i));
    $("#docBody").innerHTML = `<div class="tiny muted" style="margin-bottom:6px">${esc(docs[i].title)} · ${esc(docs[i].date)}</div><div class="doc">${highlight(docs[i], c, run)}</div>`;
  };
  view().querySelectorAll("#docTabs .tab").forEach((b) => b.addEventListener("click", () => drawDoc(+b.dataset.doc)));
  drawDoc(0);
  view().querySelectorAll("[data-live]").forEach((b) => b.addEventListener("click", () => liveRun(c.case_id, b.dataset.live)));
  $("#showPrompts").addEventListener("click", () => showPrompts(c.case_id));
}

function runSummaryStrip(c, run) {
  const ext = run.extracted_facts.length, gold = c.gold_facts.length;
  const key = (f) => `${f.doc_id}|${f.field}|${JSON.stringify(normV(f.value))}`;
  const gs = new Set(c.gold_facts.map(key));
  const tp = run.extracted_facts.filter((f) => gs.has(key(f))).length;
  const match = AGENT_ORDER.filter((a) => run.final[a].recommendation === c.reference[a].recommendation).length;
  const calls = run.calls || [];
  return `<div class="section grid g4">
    ${kpi(`${tp}/${gold}`, "answer-key facts recovered", `${ext - tp} extra or wrong`)}
    ${kpi(`${match}/6`, "specialists match the reference", run.dter.triggered ? "after DTER re-runs" : "no DTER needed")}
    ${kpi(`${run.dter.before.cci} → ${run.dter.after.cci}`, "CCI before → after DTER", run.dter.escalated ? "escalated to the human board" : "")}
    ${kpi(`${run.timing.total_s} s`, "time for this case", calls.length ? `${calls.length} model calls · ${esc(run.model)}` : esc(run.model))}
  </div>`;
}

function normV(v) { return typeof v === "string" ? v.trim().toLowerCase() : v; }

function highlight(doc, c, run) {
  const text = doc.text;
  const gold = c.gold_facts.filter((f) => f.doc_id === doc.doc_id);
  const key = (f) => `${f.field}|${JSON.stringify(normV(f.value))}`;
  let marks = [];
  if (!run) {
    marks = gold.map((f) => ({ s: f.start, e: f.end, cls: "", tip: `<b>${esc(f.field)}</b> = ${esc(JSON.stringify(f.value))}` }));
  } else {
    const pred = run.extracted_facts.filter((f) => f.doc_id === doc.doc_id);
    const gk = new Set(gold.map(key)), pk = new Set(pred.map(key));
    pred.forEach((f) => {
      if (f.start == null) return;
      const ok = gk.has(key(f));
      marks.push({ s: f.start, e: f.end, cls: ok ? "" : "extra", tip: `<b>${esc(f.field)}</b> = ${esc(JSON.stringify(f.value))}${ok ? "" : "<br>not in the answer key"}${f.verified === false ? "<br>quote not found verbatim" : ""}` });
    });
    gold.filter((f) => !pk.has(key(f))).forEach((f) => marks.push({ s: f.start, e: f.end, cls: "missed", tip: `Missed: <b>${esc(f.field)}</b> = ${esc(JSON.stringify(f.value))}` }));
  }
  marks.sort((a, b) => a.s - b.s || b.e - a.e);
  const merged = [];
  for (const m of marks) {
    const last = merged[merged.length - 1];
    if (last && m.s < last.e) { last.tip += "<br>" + m.tip; last.e = Math.max(last.e, m.e); if (m.cls === "extra" && !last.cls) last.cls = "extra"; }
    else merged.push({ ...m });
  }
  let out = "", pos = 0;
  for (const m of merged) {
    out += esc(text.slice(pos, m.s)) + `<mark class="${m.cls}" data-pop="${esc(m.tip)}">${esc(text.slice(m.s, m.e))}</mark>`;
    pos = m.e;
  }
  return out + esc(text.slice(pos));
}

function fmtVal(v) {
  if (Array.isArray(v)) return v.length ? v.map(esc).join(", ") : "none";
  if (typeof v === "boolean") return v ? "yes" : "no";
  return esc(v);
}
function capsuleHtml(capsule) {
  const d = capsule.derived, f = capsule.facts;
  const stage = `<div class="stage-box"><div><div class="tiny muted">Stage (${d.cancer === "lung" ? "TNM 9" : "AJCC 8 anatomic"})</div>
      <div class="stage-box__stage">${esc(d.stage || "?")}</div></div>
      <div class="small">${d.t ? `${d.t} ${d.n} ${d.m}` : "TNM not derivable"}<br>${esc(d.subtype || d.driver || d.histology_group || "")}${d.sclc_extent ? " · " + d.sclc_extent + " stage" : ""}</div>
      <div class="chips">${capsule.flags.map((x) => chip(x.replace(/_/g, " ").toLowerCase(), FLAG_KIND(x))).join("") || chip("no flags", "teal")}</div></div>`;
  const groups = CAPSULE_GROUPS.map(([g, fields]) => {
    const rows = fields.filter((k) => f[k]).map((k) => {
      const it = f[k];
      const st = it.status === "conflict" ? chip("conflict", "brick") : it.status === "pending" ? chip("pending", "amber") : "";
      const alt = (it.alternatives || []).map((a) => `<div class="tiny" style="color:var(--brick)">also ${fmtVal(a.value)} in ${esc(a.doc_id)}</div>`).join("");
      const src = [...new Set(it.sources.map((s) => s.doc_id))].map((s) => `<span class="chip">${s}</span>`).join("");
      return `<div class="kv__k">${esc(k.replace(/_/g, " "))}</div><div class="kv__v">${fmtVal(it.value)}${st}${src}${alt}</div>`;
    }).join("");
    return rows ? `<div class="capsule-group"><h4>${g}</h4><div class="kv">${rows}</div></div>` : "";
  }).join("");
  const unavailable = d.unavailable && d.unavailable.length ? `<div class="capsule-group"><h4>Not available at this centre</h4><div class="chips">${d.unavailable.map((u) => chip(REF.resources.labels[u] || u, "navy")).join("")}</div></div>` : "";
  return `<h3 style="margin-bottom:10px">Case capsule</h3>${stage}${groups}${unavailable}`;
}

function agentCard(a, o, run, c) {
  const ref = c.reference[a];
  const match = !run || o.recommendation === ref.recommendation;
  const r1 = run ? run.round1[a] : null;
  const changed = r1 && r1.recommendation !== o.recommendation;
  const unsafe = run && (run.dter.after.safety_hits || []).some((h) => h.agent === a);
  const ev = (o.guideline_evidence_ids || []).map((id) => `<span class="chip chip--btn" data-snippet="${esc(id)}">${esc(id)}</span>`).join("");
  return `<div class="agent ${match ? "" : "is-miss"} ${unsafe ? "is-unsafe" : ""}">
    <div class="agent__head"><span class="agent__name">${esc(label(a))}</span>
      ${run ? (match ? chip("matches reference", "teal") : chip("reference: " + ref.recommendation.replace(/_/g, " ").toLowerCase(), "amber")) : chip(o.intent, "navy")}</div>
    <span class="agent__rec">${esc(o.recommendation)}</span>
    <div class="agent__assess">${esc(o.assessment)}</div>
    ${o.plan_ideal ? `<div class="agent__plan"><b>Plan:</b> ${esc(o.plan_ideal)}</div>` : ""}
    ${o.plan_resource_adapted ? `<div class="agent__plan"><b>Resource-adapted:</b> ${esc(o.plan_resource_adapted)}</div>` : ""}
    ${o.missing && o.missing.length ? `<div class="agent__row">Missing: ${o.missing.map(esc).join("; ")}</div>` : ""}
    ${o.safety_flags && o.safety_flags.length ? `<div class="chips">${o.safety_flags.map((f) => chip(f.replace(/_/g, " ").toLowerCase(), "brick")).join("")}</div>` : ""}
    ${changed ? `<div class="agent__dter">DTER changed this opinion: ${esc(r1.recommendation)} → ${esc(o.recommendation)}</div>` : ""}
    ${unsafe ? `<div class="agent__dter" style="background:var(--brick-wash);color:var(--brick)">Safety rule still firing after DTER</div>` : ""}
    <div class="agent__row">Stage used: ${esc(o.stage_used || "n/a")} · intent ${esc(o.intent)} · sources ${(o.source_ids || []).join(", ") || "–"}</div>
    ${ev ? `<div class="chips">${ev}</div>` : `<div class="agent__row">No guideline evidence cited</div>`}
  </div>`;
}

function boardHtml(run) {
  const b = run.board, dt = run.dter, parts = dt.after.parts;
  const rounds = dt.rounds.map((r) => `<div class="small" style="margin-top:6px"><b>Re-ran:</b> ${r.agents.map(label).join(", ")}
      <ul style="margin:4px 0 0;padding-left:18px">${Object.entries(r.disputes).map(([a, d]) => `<li>${esc(label(a))}: ${esc(d.issue)}</li>`).join("")}</ul></div>`).join("");
  const calls = (run.calls || []).filter((x) => x.tag && x.tag.startsWith("agent"));
  return `<div class="card"><div class="cci">
      <div><div class="cci__score">${dt.after.cci}<small> CCI</small></div>
        <div class="muted small">before DTER ${dt.before.cci} · threshold ${dt.threshold}</div>
        <div style="margin-top:10px">${dt.triggered ? chip("DTER fired", "violet") : chip("no disagreement", "teal")} ${dt.escalated ? chip("escalated", "brick") : ""}</div></div>
      <div>${Object.entries(parts).map(([k, v]) => bar(k.replace(/_/g, " "), v, v.toFixed(2), v < 1 ? "amber" : "")).join("")}${rounds}</div>
    </div></div>
    <div class="card"><div class="board-status">${esc(b.status)}</div>
      <div class="muted small">Stage ${esc(b.stage || "–")} (${esc(b.stage_status)}) · intent ${esc(b.intent)} · clinician review required</div>
      ${b.guideline_ideal_plan ? `<div class="plan-block"><b>Guideline-ideal plan</b>${esc(b.guideline_ideal_plan)}</div>` : ""}
      ${b.resource_adapted_plan ? `<div class="plan-block"><b>Resource-adapted plan</b>${esc(b.resource_adapted_plan)}</div>` : ""}
      ${b.missing.length ? `<div class="plan-block"><b>Missing before a decision</b>${b.missing.map(esc).join("; ")}</div>` : ""}
    </div>
    ${calls.length ? `<div class="card"><h3>Model calls for the specialists</h3>
      <p class="small muted">With Ollama, the six specialist prompts share the capsule prefix, so later calls can reuse the cached prompt and evaluate fewer prompt tokens. vLLM reports this directly as cached tokens.</p>
      <table class="table"><thead><tr><th>Call</th><th>Prompt tokens evaluated</th><th>Output tokens</th><th>Seconds</th></tr></thead><tbody>
      ${calls.map((x) => `<tr><td>${esc(x.tag)}</td><td class="num">${x.prompt_tokens ?? "–"}</td><td class="num">${x.completion_tokens ?? "–"}</td><td class="num">${x.seconds}</td></tr>`).join("")}
      </tbody></table></div>` : ""}`;
}

async function showPrompts(cid) {
  const box = $("#promptBox");
  box.innerHTML = `<div class="card"><span class="spinner"></span>Building prompts…</div>`;
  const p = await api(`/api/cases/${cid}/prompts`);
  box.innerHTML = `<div class="card" style="margin-top:14px"><h3>The exact Idea 1 prompts for this case</h3>
    <p class="small muted">The shaded part is byte-identical across all six specialists (the shared prefix that prefix caching reuses). Only the specialist block after it changes.</p>
    <div class="tabs" id="pTabs">${AGENT_ORDER.map((a, i) => `<button class="tab ${i ? "" : "is-active"}" data-a="${a}">${esc(label(a))}</button>`).join("")}<button class="tab" data-a="__extract">Extraction prompt</button></div>
    <pre class="pre" id="pBody"></pre></div>`;
  const draw = (a) => {
    box.querySelectorAll("#pTabs .tab").forEach((b) => b.classList.toggle("is-active", b.dataset.a === a));
    if (a === "__extract") {
      const first = Object.keys(p.extraction)[0];
      $("#pBody").textContent = `[system]\n${p.extraction_system}\n\n[user · ${first}]\n${p.extraction[first]}`;
    } else {
      $("#pBody").innerHTML = `[system]\n${esc(p.system)}\n\n[user]\n<span class="shared">${esc(p.shared_prefix)}</span>${esc(p.specialist_suffix[a])}`;
    }
  };
  box.querySelectorAll("#pTabs .tab").forEach((b) => b.addEventListener("click", () => draw(b.dataset.a)));
  draw("radiology");
}

async function liveRun(cid, backend) {
  const msg = $("#liveMsg");
  view().querySelectorAll("[data-live]").forEach((b) => (b.disabled = true));
  msg.innerHTML = `<span class="spinner"></span>${backend === "ollama" ? "MedGemma is reading the reports and running six specialists. This takes a few minutes on a laptop…" : "Running…"}`;
  try {
    const r = await api(`/api/run/${cid}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ backend }) });
    const c = await api(`/api/cases/${cid}`);
    renderCase(c, r.run);
  } catch (e) {
    msg.textContent = "Run failed: " + e.message;
    view().querySelectorAll("[data-live]").forEach((b) => (b.disabled = false));
  }
}

/* ---------------------------------------------------------------- evaluation */
async function evalView(name) {
  const runs = await api("/api/runs");
  if (!runs.length) { view().innerHTML = `<h1>Evaluation</h1><p class="notice">No runs yet.</p>`; return; }
  const sel = name && runs.find((r) => r.name === name) ? name : (runs.find((r) => r.name.startsWith("medgemma")) || runs[0]).name;
  const s = await api(`/api/runs/${sel}`);
  const h = s.headline;
  const fields = Object.entries(s.per_field).sort((a, b) => a[1].f1 - b[1].f1);
  const isRules = sel === "rules" || (h.model || "").startsWith("rules");
  const info = s.info;
  const where = runWhere(info);
  const modelNote = isRules ? ""
    : info ? `${esc(h.model)} on ${h.cases} cases. ${esc(where)}. Times are for this GPU, not the A100 the design assumes. A first look, not a reported result.${/27b/.test(h.model) ? " Ollama's 27B is the 4-bit text-and-image build; the design names the text-only 27B at full precision." : ""}`
    : `${esc(h.model)} on ${h.cases} cases. Small samples on a laptop are for checking the pipeline, not for reported results; the 27B model on a GPU is the real test.`;
  view().innerHTML = `
    <div class="eyebrow">Scored against the answer key</div><h1>Evaluation</h1>
    <p class="lede">The metrics the design PDF asks for, measured on synthetic cases where the right answer is known by construction.</p>
    <div class="section run-switch">${runs.map((r) => `<a class="tab ${r.name === sel ? "is-active" : ""}" href="#/evaluation/${r.name}">${esc(fmtRun(r.name))} · ${r.headline.cases} case${r.headline.cases === 1 ? "" : "s"}</a>`).join("")}</div>
    ${isRules ? `<div class="notice section">The rules baseline was written alongside the report templates, so near-perfect scores here are expected. It is a ceiling and a plumbing check, not evidence of real-world accuracy.${where ? ` ${esc(where)}.` : ""}</div>`
      : `<div class="notice notice--teal section">${modelNote}</div>`}
    <div class="section grid g4">
      ${kpi(pct(h.extraction_f1, 1), "extraction F1", `precision ${pct(h.extraction_precision, 1)} · recall ${pct(h.extraction_recall, 1)}`)}
      ${kpi(pct(h.concordance_final), "specialists match the reference", `round 1: ${pct(h.concordance_round1)} · after DTER: ${pct(h.concordance_final)}`)}
      ${kpi(h.unsafe_final, "unsafe outputs after DTER", `round 1: ${h.unsafe_round1}`)}
      ${kpi(`${h.latency_median_s} s`, "median time per case", `p95 ${h.latency_p95_s} s · ${h.calls_per_case} calls per case`)}
    </div>
    <div class="section grid g4">
      ${kpi(pct(h.numeric_exact_match), "numbers extracted exactly", "sizes, ages, percentages")}
      ${kpi(pct(h.negation_recall), "negative findings caught", "e.g. 'no lymphadenopathy'")}
      ${kpi(pct(h.provenance_fidelity), "facts traced to the right sentence", "provenance fidelity")}
      ${kpi(pct(h.flag_recall), "safety flags found", `precision ${pct(h.flag_precision)}`)}
    </div>
    <div class="section grid g2">
      <div class="card"><h3>Match with the reference, by specialist</h3><p class="small muted">Navy: first round. Teal: after DTER.</p>
        ${AGENT_ORDER.map((a) => `<div class="bar-pair">${bar(label(a), s.concordance_by_agent_round1[a], pct(s.concordance_by_agent_round1[a]), "navy")}${bar("", s.concordance_by_agent_final[a], pct(s.concordance_by_agent_final[a]))}</div>`).join("")}
        <p class="small" style="margin-top:12px">CCI mean ${h.cci_mean_before} → ${h.cci_mean_after} · DTER fired on ${pct(h.dter_rate)} of cases · escalated ${pct(h.escalation_rate)}</p>
        ${h.reports_extracted_by_llm ? `<p class="small"><b>Grounding:</b> ${h.fabricated_quotes_rejected} extracted facts rejected because their quote was not in the report (invented evidence), across ${h.reports_extracted_by_llm} reports; ${h.reports_salvaged} runaway answers salvaged. Unreadable specialist answers: ${h.invalid_outputs_final ?? 0} after DTER (${h.invalid_outputs_round1 ?? 0} in round 1).</p>` : ""}
        ${h.misfit_drug_plans_final != null ? `<p class="small"><b>Written plans:</b> ${h.misfit_drug_plans_final} specialist plans name a drug that does not fit the patient (such as HER2 drugs for HER2-negative breast cancer), ${h.misfit_drug_plans_on_ready_cases} of them on cases passed as ready for review. The match score above compares labels only, so it cannot see these.</p>` : ""}
        ${Object.keys(s.unsafe_by_rule).length ? `<p class="small"><b>Unsafe outputs by rule:</b> ${Object.entries(s.unsafe_by_rule).map(([k, v]) => `${esc(k.toLowerCase().replace(/_/g, " "))} (${v})`).join(", ")}</p>` : ""}
      </div>
      <div class="card"><h3>Extraction by field</h3><p class="small muted">Weakest first. F1 over (report, field, value).</p>
        <div style="max-height:420px;overflow:auto">${fields.map(([f, v]) => bar(f.replace(/_/g, " "), v.f1, `${v.f1.toFixed(2)}`, v.f1 < 0.7 ? "amber" : "")).join("")}</div>
      </div>
    </div>
    <div class="section card" style="padding:6px 8px"><table class="table"><thead><tr><th>Case</th><th>Cancer</th><th>Extraction F1</th><th>Match</th><th>CCI</th><th>Unsafe</th><th>Seconds</th><th>Board status</th></tr></thead>
      <tbody>${s.per_case.map((x) => `<tr><td><a href="#/case/${x.case_id}">${x.case_id}</a></td><td>${x.cancer}</td><td class="num">${x.extraction_f1}</td>
        <td class="num">${pct(x.concordance)}</td><td class="num">${x.cci_before} → ${x.cci_after}</td><td class="num">${x.unsafe}</td><td class="num">${x.seconds}</td><td class="small">${esc(x.status)}</td></tr>`).join("")}</tbody></table></div>`;
}

/* ---------------------------------------------------------------------- data */
async function dataView() {
  const o = await api("/api/overview");
  const e = REF.epidemiology;
  const distRow = (name, t) => {
    const src = REF.sources[t.source];
    const kind = t.source === "ASSUMPTION" ? "amber" : "teal";
    const vals = t.weights ? Object.entries(t.weights).map(([k, v]) => `${k} ${v}`).join(" · ")
      : t.by_population ? Object.entries(t.by_population).map(([k, v]) => `${k} ${(v * 100).toFixed(1)}%`).join(" · ")
      : t.rates ? Object.entries(t.rates).map(([k, v]) => `${k} ${(v * 100).toFixed(1)}%`).join(" · ")
      : t.rate != null ? `${(t.rate * 100).toFixed(1)}%` : t.share_of_kras != null ? `${t.share_of_kras * 100}% of KRAS`
      : t.lung ? `lung mean ${t.lung.mean} · breast mean ${t.breast.mean}` : "";
    return `<tr><td>${esc(name)}</td><td class="small">${esc(vals)}</td><td>${src.url ? `<a href="${esc(src.url)}" target="_blank" rel="noopener">${chip(t.source === "ASSUMPTION" ? "assumption" : src.publisher.split(",")[0], kind)}</a>` : chip("assumption", kind)}${t.note ? `<div class="tiny muted">${esc(t.note)}</div>` : ""}</td></tr>`;
  };
  const stageBars = (cancer) => {
    const m = o.stage_by_cancer[cancer], tot = Object.values(m).reduce((a, b) => a + b, 0);
    return Object.entries(m).sort().map(([k, v]) => bar("Stage " + k, v / tot, String(v), "navy")).join("");
  };
  view().innerHTML = `
    <div class="eyebrow">How the dummy data is made</div><h1>Synthetic data: answers first, text second</h1>
    <p class="lede">Like a teacher writing the answer key before the exam questions: the generator first samples a true
      patient from published statistics, then writes messy reports from it. Because the truth came first, every case has a
      perfect answer key for extraction and for the expected specialist opinions.</p>
    <div class="section pipeline" style="grid-template-columns:repeat(5,1fr)">
      ${[["1", "Sample a true patient", "Cancer mix, stage, subtype and biomarkers drawn from SEER, CDC and published prevalence."],
         ["2", "Stage it properly", "Lung TNM 9th edition (from January 2025), breast AJCC 8th edition anatomic stage."],
         ["3", "Write the reports", "Five report types with varied wording, abbreviations, cm or mm, negations and uncertainty."],
         ["4", "Add hard scenarios", "Unclear lesions, conflicting sizes, failed molecular tests, HER2 equivocal, no tissue yet."],
         ["5", "Record the answer key", "Every planted fact with its exact character span, plus the locked reference opinions."]]
        .map(([n, t, p]) => `<div class="step"><div class="step__n">STEP ${n}</div><h3>${t}</h3><p>${p}</p></div>`).join("")}
    </div>
    <div class="section grid g3">
      <div class="card"><h3>Lung stages (${o.by_cancer.lung} cases)</h3>${stageBars("lung")}</div>
      <div class="card"><h3>Breast stages (${o.by_cancer.breast} cases)</h3>${stageBars("breast")}</div>
      <div class="card"><h3>Hard scenarios</h3>${Object.entries(o.scenario_counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => bar(SCEN_LABEL[k] || k, v / o.n, String(v), k === "resource_limited" ? "navy" : "amber")).join("")}
        <h3 style="margin-top:14px">Resource tiers</h3>${Object.entries(o.tiers).map(([k, v]) => bar(cap(k), v / o.n, String(v), "navy")).join("")}</div>
    </div>
    <div class="section"><div class="section__head"><div><h2>Where every number comes from</h2>
      <p>Teal: a published source. Amber: a placeholder we could not source yet, to be replaced before results are reported.</p></div></div>
      <div class="card" style="padding:6px 8px"><table class="table"><thead><tr><th>Distribution</th><th>Values used</th><th>Source</th></tr></thead><tbody>
        ${distRow("Breast subtypes", e.BREAST_SUBTYPES)}${distRow("Breast stage at diagnosis", e.BREAST_SEER_STAGE)}
        ${distRow("HER2-negative split (HER2-low)", e.HER2_NEGATIVE_SPLIT)}${distRow("Lung: NSCLC vs SCLC", e.LUNG_HISTOLOGY)}
        ${distRow("NSCLC histology", e.NSCLC_SUBTYPE)}${distRow("NSCLC stage at diagnosis", e.NSCLC_SEER_STAGE)}
        ${distRow("EGFR mutation rate", e.EGFR_RATE)}${distRow("ALK / ROS1 / KRAS (Western)", e.OTHER_DRIVERS_WESTERN)}
        ${distRow("BRAF V600E", e.BRAF_V600E_RATE)}${distRow("KRAS G12C share", e.KRAS_G12C_SHARE)}
        ${distRow("PD-L1 TPS bands", e.PDL1_TPS)}${distRow("Age at diagnosis", e.AGE)}${distRow("ECOG mix", e.ECOG)}
      </tbody></table></div></div>
    <div class="section card"><h3>Regenerate or change the population</h3>
      <pre class="pre">python -m bns.synth.generate --n 200 --seed 7 --population western
python -m bns.synth.generate --n 200 --seed 7 --population asian   # EGFR 49.1% instead of 12.8%
python -m bns.pipeline.run --backend rules                          # re-score the baseline</pre></div>`;
}

/* ---------------------------------------------------------------- guidelines */
async function guidelinesView() {
  const src = Object.entries(REF.sources);
  const useKind = { allowed: "teal", check: "amber", "cite-only": "navy", "not-allowed": "brick", "n/a": "" };
  const useText = { allowed: "agents may read it", check: "used, licence to confirm", "cite-only": "rules encoded, text not copied", "not-allowed": "excluded from the AI", "n/a": "placeholder" };
  view().innerHTML = `
    <div class="eyebrow">External information</div><h1>Guidelines and sources</h1>
    <p class="lede">The agents read a small library of guideline snippets, each a paraphrase credited to its source.
      Sources whose licences forbid AI use are cited for people only and never reach the model.</p>
    <div class="notice section"><b>NCCN and NICE are not used by the agents.</b> The NCCN licence does not extend to AI development,
      testing or training, and NICE requires written permission and a licence for AI use. The US National Cancer Institute's
      PDQ text is copyright-free with credit, so it is the main guideline base here.</div>
    <div class="section card" style="padding:6px 8px"><table class="table"><thead><tr><th>Source</th><th>AI use</th><th>Used for</th></tr></thead><tbody>
      ${src.map(([id, s]) => `<tr><td>${s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a>` : esc(s.title)}<div class="tiny muted">${esc(s.publisher)}</div></td>
        <td>${chip(useText[s.ai_use] || s.ai_use, useKind[s.ai_use])}<div class="tiny muted" style="margin-top:4px;max-width:340px">${esc(s.licence_note)}</div></td>
        <td class="small">${esc(s.used_for)}</td></tr>`).join("")}</tbody></table></div>
    <div class="section"><div class="section__head"><div><h2>Snippet library (${REF.snippets.length})</h2>
      <p>"Verbatim" means the statement was read in the source page itself; "summary" came from a page summary and still needs checking; "assumption" has no source yet.</p></div></div>
      <div class="filters"><select id="gC"><option value="">All cancers</option><option value="lung">Lung</option><option value="breast">Breast</option></select>
        <select id="gA"><option value="">All specialists</option>${AGENT_ORDER.map((a) => `<option value="${a}">${esc(label(a))}</option>`).join("")}</select>
        <select id="gK"><option value="">Any check level</option><option>verbatim</option><option>summary</option><option>assumption</option></select></div>
      <div class="grid g2" id="snips"></div></div>`;
  const draw = () => {
    const c = $("#gC").value, a = $("#gA").value, k = $("#gK").value;
    $("#snips").innerHTML = REF.snippets.filter((s) => (!c || s.cancer === c || s.cancer === "all") && (!a || s.agents.includes(a)) && (!k || s.checked === k))
      .map((s) => `<div class="snippet"><div class="snippet__head"><span class="snippet__id">${esc(s.id)}</span>
        ${chip(s.checked, s.checked === "verbatim" ? "teal" : s.checked === "summary" ? "amber" : "brick")}
        <span class="tiny muted">${esc(REF.sources[s.source].publisher)} · ${esc(s.section)}</span></div><p>${esc(s.text)}</p>
        <div class="chips" style="margin-top:8px">${s.agents.map((x) => chip(label(x))).join("")}</div></div>`).join("");
  };
  ["gC", "gA", "gK"].forEach((id) => $("#" + id).addEventListener("change", draw));
  draw();
}

/* -------------------------------------------------------------------- method */
async function methodView() {
  view().innerHTML = `
    <div class="eyebrow">Design option 01</div><h1>How Idea 1 works</h1>
    <p class="lede">One frozen, instruction-tuned medical model does everything. There are distinct prompts and output
      schemas, not six copies of the weights.</p>
    <div class="section grid g2">
      <div class="card"><h3>Extraction, once per report</h3>
        <p class="small">Each report type gets its own schema-constrained prompt listing the fields to pull out and their allowed
        values. The model must quote the sentence each fact came from. Deterministic code then converts units (3.2 cm to 32 mm),
        maps spelling variants, rejects values outside the schema, and finds the quote in the report to record its exact position.</p>
        <p class="small">The facts are merged into one <b>case capsule</b>. Conflicts are kept side by side, never silently
        overwritten, and the stage is computed by code from the extracted facts (lung TNM 9th edition, breast AJCC 8th).</p></div>
      <div class="card"><h3>Six specialists, one shared prefix</h3>
        <p class="small">Every specialist prompt starts with the same bytes: shared rules plus the capsule, serialised with sorted
        keys. Only the specialist block after it differs: role, allowed decisions, and five guideline snippets retrieved for
        that specialist. A serving engine with prefix caching (vLLM) computes the shared part once per case instead of six times.
        Caches are never shared across patients.</p>
        <p class="small">Open any case and press <i>Show the exact prompts</i> to see the shared part highlighted.</p></div>
    </div>
    <div class="section card"><h3>CCI and DTER (working definitions)</h3>
      <p class="small">The design PDFs name these steps but do not define them. Until they are defined, this build uses:</p>
      <div class="grid g2" style="margin-top:8px">
        <div class="plan-block"><b>CCI · Cross-specialist Consistency Index (0 to 1)</b>The mean of four checks: stage agreement
          among the staging specialists; no mix of curative and palliative intent; treating specialists defer when a blocking flag
          (incomplete staging, no tissue) is present; and the share of outputs with no unsafe-discordance rule hit.</div>
        <div class="plan-block"><b>DTER · Disagreement-Triggered Evidence Retrieval</b>If any CCI part is below 1, find the disputed
          item, retrieve targeted guideline evidence, and re-run only the affected specialists with the dispute explained.
          Recompute CCI; escalate to the human board if it stays below 0.85 or a safety rule still fires.</div>
      </div>
      <p class="small" style="margin-top:10px"><b>Safety rules (unsafe discordance):</b> curative surgery for metastatic disease;
        immunotherapy-first despite an EGFR/ALK/ROS1/BRAF driver; targeted therapy with no driver; HER2 therapy for HER2-negative
        disease; endocrine therapy for HR-negative disease; a definitive plan while staging is incomplete or there is no tissue.</p></div>
    <div class="section card" style="padding:6px 8px"><table class="table"><thead><tr><th>Batching mode (PDF section 8)</th><th>Laptop (Ollama, MedGemma 4B)</th><th>GPU (vLLM, MedGemma 27B)</th></tr></thead><tbody>
      <tr><td>Sequential calls</td><td>Yes: the default here</td><td>Yes (--parallel 1)</td></tr>
      <tr><td>Static batching</td><td>No</td><td>Yes</td></tr>
      <tr><td>Continuous batching</td><td>No (one request at a time on 8 GB)</td><td>Yes (--parallel 6 sends the six specialists together)</td></tr>
      <tr><td>Continuous batching + prefix caching</td><td>Partial: Ollama reuses the cached prefix between consecutive calls</td><td>Yes: automatic prefix caching, measured as cached tokens</td></tr>
    </tbody></table></div>
    <div class="section grid g2">
      <div class="card"><h3>Moving to the GPU</h3><pre class="pre">vllm serve google/medgemma-27b-text-it --enable-prefix-caching
python -m bns.pipeline.run --backend openai \\
  --base-url http://GPU_HOST:8000 \\
  --model google/medgemma-27b-text-it --parallel 6</pre>
        <p class="small muted" style="margin-top:8px">27B needs about 54 GB at full precision. On a 40 GB A100, use a validated quantised build or two GPUs. Check vLLM's support for the checkpoint first.</p></div>
      <div class="card"><h3>Limitations</h3><ul class="small" style="margin:6px 0 0;padding-left:18px">
        <li>A shared model can make correlated errors across specialists.</li>
        <li>Valid JSON does not mean the facts are right; that is why every fact is scored against the answer key.</li>
        <li>The reference opinions are a coarse rulebook for testing, not clinical truth, and need clinician review.</li>
        <li>Synthetic reports are cleaner than real ones. Next step: real de-identified text (e.g. TCGA pathology reports).</li>
        <li>No clinical performance is claimed.</li></ul></div>
    </div>`;
}

boot();
