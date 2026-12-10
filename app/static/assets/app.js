"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = { analysis: null, lastForecast: null, status: null, palette: ["#5846C6", "#20221B", "#94B52D", "#9A8EE0", "#73756A", "#C9EF55"] };

function el(tag, className = "", text = null) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text !== null && text !== undefined) item.textContent = String(text);
  return item;
}

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { Accept: "application/json", ...(options.headers || {}) }, ...options });
  const type = response.headers.get("content-type") || "";
  const body = type.includes("json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = typeof body === "object" && body ? body.detail : body;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status}).`);
  }
  return body;
}

function toast(message, kind = "info") {
  const item = el("div", "toast", message);
  item.dataset.kind = kind;
  $("#toast-region").append(item);
  window.setTimeout(() => item.remove(), 5200);
}

function setFeedback(target, message, kind = "info") {
  target.textContent = message;
  target.dataset.kind = kind;
}

function setBusy(button, busy, busyText = "Working…") {
  if (!button.dataset.idleLabel) button.dataset.idleLabel = button.textContent.trim();
  button.disabled = busy;
  button.setAttribute("aria-busy", String(busy));
  button.textContent = busy ? busyText : button.dataset.idleLabel;
}

function normalizedTicker(value) {
  const ticker = String(value || "").trim().toUpperCase();
  if (!/^[A-Z0-9&._-]{1,32}$/.test(ticker)) throw new Error("Enter a valid company ticker.");
  return ticker;
}

function percent(value, digits = 1) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(digits)}%` : "Unavailable";
}

function money(value, currency = "INR") {
  const number = Number(value);
  if (!Number.isFinite(number)) return "Unavailable";
  return new Intl.NumberFormat("en-IN", { style: "currency", currency, maximumFractionDigits: 0 }).format(number);
}

function dateLabel(value) {
  if (!value) return "Not supplied";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString();
}

function setStatusTag(target, text, mode = "neutral") {
  target.textContent = text;
  target.className = `status-tag status-${mode}`;
}

async function refreshStatus() {
  const label = $("#global-status-label");
  try {
    const [health, llm, data, providers] = await Promise.all([
      api("/healthz"), api("/api/v1/research/provider"), api("/api/v1/data/status"), api("/api/v1/market-data/providers"),
    ]);
    state.status = { health, llm, data, providers };
    const dataAvailable = Boolean(data.provider && data.provider.available);
    let mode = "unavailable";
    if (health.status === "ok" && llm.available === true && dataAvailable) mode = "live";
    else if (health.status === "ok" && (llm.configured || data.provider.configured)) mode = "degraded";
    const limitedData = health.status === "ok" && llm.available === true && !dataAvailable;
    const modeLabel = mode === "live" ? "Live systems" : limitedData ? "Limited Data" : mode === "degraded" ? "Degraded" : "Unavailable";
    const pill = $("#global-status");
    pill.dataset.state = mode;
    label.textContent = modeLabel;
    $("#system-state-mark").dataset.state = mode;
    $("#system-state-mark").textContent = mode === "live" ? "✓" : mode === "degraded" ? "!" : "×";
    $("#system-state-title").textContent = modeLabel;
    $("#system-state-copy").textContent = limitedData
      ? "Gemini research is available. No eligible historical market series is loaded, so price forecasts, evaluation and market-data portfolio analysis are unavailable. Use the licensed CSV import or Simulation Lab."
      : mode === "live"
      ? "The research provider and selected market data source report available."
      : mode === "degraded"
        ? "The service is running, but one or more providers or eligible datasets are unavailable."
        : "The API is responding, but research or market data is not currently available.";
    $("#hero-dataset-state").textContent = dataAvailable ? "MARKET DATA AVAILABLE" : "DATASET NOT CONNECTED";
    renderSystemDetails(state.status);
  } catch (error) {
    label.textContent = "Service offline";
    $("#global-status").dataset.state = "unavailable";
    $("#system-state-mark").dataset.state = "unavailable";
    $("#system-state-mark").textContent = "×";
    $("#system-state-title").textContent = "API unavailable";
    $("#system-state-copy").textContent = error.message;
    $("#system-details").replaceChildren(el("p", "empty-inline", "Start the FastAPI server and refresh this status panel."));
  }
}

function renderSystemDetails(result) {
  const root = $("#system-details");
  root.replaceChildren();
  const entries = [
    ["Application", `${result.health.app_name} · ${result.health.version}`],
    ["Environment", result.health.environment],
    ["Gemini configuration", result.llm.configured ? `Configured · ${result.llm.model}` : "Not configured"],
    ["Gemini reachability", result.llm.connection_checked ? (result.llm.available ? "Available" : "Unavailable") : "Not checked"],
    ["Market data", result.data.provider.detail || result.data.provider.provider_id],
    ["Provider modes", result.providers.providers.map(item => `${item.provider_id}: ${item.available ? "available" : "unavailable"}`).join(" · ")],
  ];
  for (const [label, value] of entries) {
    const item = el("div", "system-item");
    item.append(el("p", "eyebrow", label), el("strong", "", value));
    root.append(item);
  }
}

function citationDetails(reference, source = null) {
  const details = el("details");
  details.className = "citation-details";
  const summary = el("summary", "", "Inspect cited passage");
  const quote = el("blockquote", "citation-quote", reference.exact_quote || "No exact quote returned.");
  details.append(summary, quote);
  const meta = el("p", "claim-meta", `SOURCE ${reference.source_id} · PASSAGE ${reference.passage_id}`);
  details.append(meta);
  if (source && source.source_url) {
    const link = el("a", "", "Open provenance URL");
    link.href = source.source_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    details.append(link);
  }
  const load = el("button", "button button-outline", "Load catalog passage");
  load.type = "button";
  load.addEventListener("click", async () => {
    load.disabled = true;
    try {
      const record = await api(`/api/v1/sources/${encodeURIComponent(reference.source_id)}`);
      const passage = record.passages.find(item => item.passage_id === reference.passage_id);
      if (!passage) throw new Error("The cited passage is no longer in the in-memory catalog.");
      const full = el("blockquote", "citation-quote", passage.text);
      full.dataset.fullPassage = "true";
      details.append(full);
      load.remove();
    } catch (error) {
      toast(error.message, "error");
      load.disabled = false;
    }
  });
  details.append(load);
  return details;
}

function renderResearch(result, { preserveBaseline = false } = {}) {
  state.analysis = result;
  if (!preserveBaseline) state.baselineAnalysis = result;
  $("#shock-baseline-id").textContent = result.analysis_id;
  $("#shock-ticker").value = result.ticker;
  const mode = result.status === "complete" ? "positive" : result.status === "failed" ? "error" : "warning";
  setStatusTag($("#judge-support"), result.thesis_support_status || result.status.toUpperCase(), mode);
  $("#judge-thesis").textContent = result.thesis || "No evidence-supported thesis is available.";
  $("#judge-beginner").textContent = result.beginner_explanation || result.evidence_quality_notes.join(" ") || "No beginner explanation was returned.";
  const disagreements = $("#judge-disagreements");
  disagreements.replaceChildren();
  for (const item of [...(result.resolved_disagreements || []), ...(result.unresolved_disagreements || [])]) {
    const tag = el("span", "disagreement-item", item.resolution);
    disagreements.append(tag);
  }
  const validated = new Map((result.claims || []).map(claim => [claim.claim_id, claim]));
  for (const role of ["bull", "bear", "risk"]) {
    const agent = (result.agents || []).find(entry => entry.role === role);
    const target = $(`#agent-${role}`);
    const status = $(`#agent-status-${role}`);
    target.replaceChildren();
    if (!agent || !agent.analysis) {
      status.textContent = agent?.error_code ? `ERROR · ${agent.error_code}` : "UNAVAILABLE";
      target.append(el("p", "empty-inline", agent?.error_code ? `Agent failed: ${agent.error_code}` : "No agent response was returned."));
      continue;
    }
    status.textContent = result.status === "complete" ? "REVIEWED" : "PARTIAL";
    const thesis = el("div", "agent-thesis", agent.analysis.thesis);
    const thesisCheck = el("span", `claim-meta support-${agent.thesis_support_status || "uncertain"}`, `THESIS · ${agent.thesis_support_status || "uncertain"}${agent.thesis_presented ? " · PRESENTED" : " · NOT PRESENTED"}`);
    target.append(thesisCheck, thesis);
    for (const claim of agent.analysis.claims || []) {
      const checked = validated.get(claim.claim_id);
      const row = el("div", "agent-claim");
      row.append(el("span", `claim-meta support-${checked?.support_status || "uncertain"}`, `${claim.claim_type} · ${checked?.support_status || "not reviewed"}${checked?.presented ? "" : " · NOT PRESENTED"}`));
      row.append(el("p", "", claim.statement));
      for (const reference of claim.evidence || []) row.append(citationDetails(reference));
      target.append(row);
    }
  }
  const rebuttals = $("#rebuttal-timeline");
  rebuttals.replaceChildren();
  if (!(result.rebuttals || []).length) rebuttals.append(el("p", "empty-inline", "No rebuttal round was returned."));
  for (const item of result.rebuttals || []) {
    const rebuttal = item.rebuttal;
    const row = el("div", "rebuttal-item");
    row.append(el("strong", "", `${rebuttal.agent} ${rebuttal.stance} ${rebuttal.target_agent} · ${item.support_status}`));
    row.append(el("p", "", rebuttal.reasoning));
    for (const reference of rebuttal.evidence || []) row.append(citationDetails(reference));
    rebuttals.append(row);
  }
  $("#research-disclosures").dataset.analysisStatus = result.status;
    toast(`${result.telemetry.reused_cached_result ? "Reused cached" : "Fresh Gemini"} research: ${result.status}; ${result.telemetry.request_count} provider request attempts.`, result.status === "complete" ? "info" : "error");
}

function setProbability(value, forecast) {
  const root = $("#forecast-probability");
  root.replaceChildren();
  if (value === null || value === undefined) {
    root.textContent = "Unavailable";
    $("#forecast-probability-visual").replaceChildren();
    return;
  }
  root.append(document.createTextNode((Number(value) * 100).toFixed(1)));
  root.append(el("span", "", "%"));
  const visual = $("#forecast-probability-visual");
  visual.replaceChildren();
  const ring = el("div", "probability-ring");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 100"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", `Forecast probability ${(Number(value) * 100).toFixed(1)} percent`);
  const base = document.createElementNS(svg.namespaceURI, "circle");
  base.setAttribute("cx", "50"); base.setAttribute("cy", "50"); base.setAttribute("r", "43"); base.setAttribute("fill", "none"); base.setAttribute("stroke", "rgba(243,242,233,.25)"); base.setAttribute("stroke-width", "4");
  const arc = document.createElementNS(svg.namespaceURI, "circle");
  arc.setAttribute("cx", "50"); arc.setAttribute("cy", "50"); arc.setAttribute("r", "43"); arc.setAttribute("fill", "none"); arc.setAttribute("stroke", "#C9EF55"); arc.setAttribute("stroke-width", "4"); arc.setAttribute("stroke-dasharray", `${270 * Number(value)} 270`); arc.setAttribute("transform", "rotate(-90 50 50)");
  svg.append(base, arc); ring.replaceChildren(svg); visual.append(ring, el("span", "probability-axis", "QUANTITATIVE MODEL"));
}

function renderForecast(forecast) {
  state.lastForecast = forecast;
  const available = forecast.status === "available" && forecast.probability !== null;
  setStatusTag($("#forecast-status"), available ? "SUPPORTED FORECAST" : "FORECAST UNAVAILABLE", available ? "positive" : "warning");
  setProbability(available ? forecast.probability : null, forecast);
  $("#forecast-timestamp").textContent = available ? dateLabel(forecast.as_of) : "NO ELIGIBLE DATA";
  $("#forecast-event").textContent = `${forecast.event} ${forecast.uncertainty || ""} ${forecast.limitations?.join(" ") || ""}`.trim();
  const features = $("#feature-contributions");
  features.replaceChildren();
  if (!forecast.important_features?.length) features.append(el("p", "empty-inline", "No model contributions available."));
  for (const item of forecast.important_features || []) {
    const row = el("div", "feature-row");
    row.append(el("span", "", item.feature.replaceAll("_", " ")), el("strong", "", Number(item.contribution_to_logit).toFixed(3)), el("small", "", `${Number(item.value).toFixed(4)} · ${item.interpretation}`));
    features.append(row);
  }
  const provenance = $("#forecast-provenance"); provenance.replaceChildren();
  if (!forecast.source_provenance?.length) provenance.append(el("p", "empty-inline", "No eligible historical source provenance."));
  for (const source of forecast.source_provenance || []) {
    const row = el("div", "provenance-row");
    row.append(el("span", "", source.source_id), el("span", "", source.provider_id), el("span", "", `Training ${source.training_permitted ? "permitted" : "not permitted"}`));
    if (source.source_url) { const link = el("a", "", "Source provenance"); link.href = source.source_url; link.target = "_blank"; link.rel = "noopener noreferrer"; row.append(link); }
    provenance.append(row);
  }
}

function renderEvaluation(evaluation) {
  const root = $("#evaluation-results"); root.replaceChildren();
  for (const result of evaluation.results || []) {
    const title = el("div", "metric-row");
    title.append(el("strong", "", result.model_id), el("span", "", result.status)); root.append(title);
    if (result.metrics) {
      for (const [label, value] of [["Brier", result.metrics.brier_score], ["Log loss", result.metrics.log_loss], ["Directional accuracy", percent(result.metrics.directional_accuracy)], ["Calibration error", result.metrics.calibration_error === null ? "Insufficient samples" : Number(result.metrics.calibration_error).toFixed(3)]]) {
        const row = el("div", "metric-row"); row.append(el("span", "", label), el("strong", "", typeof value === "number" ? value.toFixed(3) : value)); root.append(row);
      }
      root.append(el("p", "microcopy", `${result.metrics.sample_count} out-of-sample samples · ${result.metrics.fold_count} folds`));
    } else root.append(el("p", "empty-inline", result.detail));
  }
  if (!evaluation.results?.length) root.append(el("p", "empty-inline", "No evaluation results available."));
}

function renderMethodology(method) {
  const root = $("#methodology-detail"); root.replaceChildren();
  const intro = el("p", "", `${method.event} Validation: ${method.validation}`); root.append(intro);
  const dl = el("dl", "methodology-copy");
  for (const [name, description] of Object.entries(method.feature_definitions || {})) { dl.append(el("dt", "", name.replaceAll("_", " ")), el("dd", "", description)); }
  dl.append(el("dt", "", "Data rights"), el("dd", "", method.data_rights_policy));
  for (const limitation of method.limitations || []) dl.append(el("dt", "", "Limitation"), el("dd", "", limitation));
  root.append(dl);
}

function marketDate(date) {
  const parts = new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Kolkata", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(date);
  return `${parts.find(p => p.type === "year").value}-${parts.find(p => p.type === "month").value}-${parts.find(p => p.type === "day").value}`;
}

function closeDate(timestamp) {
  const parts = new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Kolkata", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(new Date(timestamp));
  return `${parts.find(p => p.type === "year").value}-${parts.find(p => p.type === "month").value}-${parts.find(p => p.type === "day").value}`;
}

async function loadComparison(ticker) {
  const target = $("#comparison-chart");
  target.replaceChildren(el("p", "empty-inline", "Checking eligible in-memory history…"));
  const end = new Date(); const start = new Date(); start.setDate(start.getDate() - 420);
  const stockQuery = new URLSearchParams({ provider: "csv", ticker, start_date: marketDate(start), end_date: marketDate(end) });
  const benchQuery = new URLSearchParams({ provider: "csv", ticker: "NIFTY50", instrument_type: "index", index_name: "NIFTY 50", start_date: marketDate(start), end_date: marketDate(end) });
  try {
    const [stock, benchmark] = await Promise.all([api(`/api/v1/market-data/history?${stockQuery}`), api(`/api/v1/market-data/history?${benchQuery}`)]);
    const adjusted = stock.bars.every(bar => bar.adjusted_close !== null) && benchmark.bars.every(bar => bar.adjusted_close !== null);
    const field = adjusted ? "adjusted_close" : "close";
    const byDate = history => new Map(history.bars.map(bar => [closeDate(bar.timestamp), Number(bar[field])]));
    const a = byDate(stock), b = byDate(benchmark), dates = [...a.keys()].filter(key => b.has(key)).sort();
    if (dates.length < 2) throw new Error("Fewer than two common stock/benchmark observations are available.");
    const seriesA = dates.map(date => a.get(date) / a.get(dates[0]) * 100);
    const seriesB = dates.map(date => b.get(date) / b.get(dates[0]) * 100);
    renderComparisonChart(dates, seriesA, seriesB, adjusted ? "Adjusted close" : "Close");
  } catch (error) {
    target.replaceChildren(el("p", "empty-inline", `Price comparison unavailable: ${error.message} Load permitted stock and NIFTY 50 CSV history first.`));
  }
}

function renderComparisonChart(dates, first, second, basis) {
  const root = $("#comparison-chart"); root.replaceChildren();
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 560 180"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", `Normalized stock versus NIFTY 50, ${basis}, ${dates.length} common sessions`);
  const line = (y, dash = "") => { const elLine = document.createElementNS(svg.namespaceURI, "line"); elLine.setAttribute("x1", "34"); elLine.setAttribute("x2", "550"); elLine.setAttribute("y1", y); elLine.setAttribute("y2", y); elLine.setAttribute("stroke", "#C5C5B9"); elLine.setAttribute("stroke-width", "1"); if (dash) elLine.setAttribute("stroke-dasharray", dash); return elLine; };
  [32, 70, 108, 146].forEach(y => svg.append(line(y, y === 108 ? "3 4" : "")));
  const values = [...first, ...second], min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const pathFor = valuesIn => valuesIn.map((value, idx) => `${idx ? "L" : "M"}${34 + idx * 516 / Math.max(valuesIn.length - 1, 1)},${146 - (value - min) / span * 114}`).join(" ");
  for (const [valuesIn, color, dash] of [[first, "#5846C6", ""], [second, "#20221B", "4 3"]]) {
    const path = document.createElementNS(svg.namespaceURI, "path"); path.setAttribute("d", pathFor(valuesIn)); path.setAttribute("fill", "none"); path.setAttribute("stroke", color); path.setAttribute("stroke-width", "2.2"); if (dash) path.setAttribute("stroke-dasharray", dash); svg.append(path);
  }
  const label = document.createElementNS(svg.namespaceURI, "text"); label.setAttribute("x", "34"); label.setAttribute("y", "171"); label.setAttribute("fill", "#68695F"); label.setAttribute("font-size", "9"); label.setAttribute("font-family", "Space Mono, monospace"); label.textContent = `${dates[0]} — ${dates.at(-1)} · INDEX 100`; svg.append(label);
  root.append(svg); $("#chart-stock-label").textContent = normalizedTicker($("#ticker-input").value); $("#history-source").textContent = basis.toUpperCase();
}

async function loadForecast(ticker = normalizedTicker($("#ticker-input").value)) {
  const query = new URLSearchParams({ ticker, model_id: "logistic_regression" });
  const request = async (path) => api(path);
  try {
    const [forecast, evaluation, method, models] = await Promise.all([
      request(`/api/v1/forecasts/forecast?${query}`),
      request(`/api/v1/forecasts/evaluation?ticker=${encodeURIComponent(ticker)}`),
      request("/api/v1/forecasts/methodology"),
      request(`/api/v1/forecasts/models?ticker=${encodeURIComponent(ticker)}`),
    ]);
    renderForecast(forecast); renderEvaluation(evaluation); renderMethodology(method);
    const model = models.models.find(item => item.model_id === "logistic_regression");
    if (!model?.available && forecast.status !== "available") $("#forecast-event").textContent = `${forecast.uncertainty} ${model?.detail || "No eligible training data is loaded."}`;
  } catch (error) {
    setStatusTag($("#forecast-status"), "SERVICE ERROR", "error");
    $("#forecast-event").textContent = error.message;
    $("#feature-contributions").replaceChildren(el("p", "empty-inline", "Forecast feature contributions are unavailable."));
  }
  await loadComparison(ticker);
}

async function handleResearch(event) {
  event.preventDefault();
  const ticker = normalizedTicker($("#ticker-input").value);
  const button = $("#research-form button[type=submit]");
  document.body.classList.add("is-running");
  setBusy(button, true, "Waiting for research desk…");
  $("#research-progress").textContent = "Gemini research requested. Committee results will appear when processing finishes.";
  try {
    const result = await api("/api/v1/research/analyses", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticker }) });
    $("#research-progress").textContent = "Research " + result.status;
    renderResearch(result);
    await loadForecast(ticker);
    await refreshStatus();
    location.hash = "committee";
  } catch (error) {
    toast(error.message, "error");
    $("#research-progress").textContent = "Request failed.";

  } finally {
    document.body.classList.remove("is-running"); setBusy(button, false);
  }
}

function rightsFromForm(form) {
  const data = new FormData(form);
  return {
    license_reference: String(data.get("license_reference") || "").trim(),
    display_permitted: data.has("display_permitted"), retention_permitted: data.has("retention_permitted"),
    training_permitted: data.has("training_permitted"), third_party_processing_permitted: data.has("third_party_processing_permitted"),
    operator_attested: data.has("operator_attested"),
  };
}

async function importHistory(event) {
  event.preventDefault();
  const form = event.currentTarget, data = new FormData(form);
  const button = form.querySelector("button"), feedback = $("#history-feedback");
  setBusy(button, true, "Importing...");
  try {
    const file = data.get("prices"), ticker = data.get("ticker");
    if (file.size > 1800000) throw new Error("Choose a CSV smaller than 1.8 MB.");
    const attested = data.has("attested");
    const payload = {
      ticker, instrument_type: ticker === "NIFTY50" ? "index" : "equity",
      csv_text: await file.text(), provider_name: data.get("provider_name"), source_url: data.get("source_url"),
      rights: {license_reference: data.get("license_reference"), display_permitted: attested, retention_permitted: attested,
              operator_attested: attested, training_permitted: data.has("training"), third_party_processing_permitted: data.has("processing")}
    };
    const result = await api("/api/v1/market-data/csv", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
    form.reset();
    setFeedback(feedback, `Imported ${result.row_count} ${ticker} sessions, ${result.first_session} to ${result.last_session}. Source ${result.source_id}. Load the matching series, then refresh the forecast.`);
  } catch (error) {
    setFeedback(feedback, error.message, "error");
  } finally {
    setBusy(button, false);
  }
}

async function fetchHistoricalData() {
  const button = $("#fetch-history"), output = $("#fetch-history-result");
  const ticker = $("#history-company").value, provider = $("#history-provider").value;
  const end = new Date(), start = new Date(); start.setFullYear(start.getFullYear() - 5);
  setBusy(button, true, "Fetching provider history…");
  const query = (symbol, isIndex = false) => new URLSearchParams({ provider, ticker: symbol,
    instrument_type: isIndex ? "index" : "equity", ...(isIndex ? { index_name: "NIFTY 50" } : {}),
    start_date: marketDate(start), end_date: marketDate(end) });
  try {
    const responses = await Promise.allSettled([
      api(`/api/v1/market-data/history?${query(ticker)}`),
      api(`/api/v1/market-data/history?${query("NIFTY50", true)}`),
    ]);
    const names = [ticker, "NIFTY 50"];
    if (responses.every(item => item.status === "fulfilled")) {
      const [stock, benchmark] = responses.map(item => item.value);
      const adjusted = stock.bars.every(bar => bar.adjusted_close !== null) && benchmark.bars.every(bar => bar.adjusted_close !== null);
      const field = adjusted ? "adjusted_close" : "close";
      const byDate = history => new Map(history.bars.map(bar => [closeDate(bar.timestamp), Number(bar[field])]));
      const a = byDate(stock), b = byDate(benchmark), dates = [...a.keys()].filter(day => b.has(day)).sort();
      if (dates.length > 1) {
        renderComparisonChart(dates, dates.map(day => a.get(day) / a.get(dates[0]) * 100), dates.map(day => b.get(day) / b.get(dates[0]) * 100), adjusted ? "Adjusted close" : "Close");
        $("#chart-stock-label").textContent = ticker; $("#history-source").textContent = provider.toUpperCase();
      }
    }
    const results = responses.map((item, index) => item.status === "fulfilled"
      ? `${names[index]}: ${item.value.bars.length} rows, ${closeDate(item.value.bars[0].timestamp)} to ${closeDate(item.value.bars.at(-1).timestamp)} (${item.value.provider_id}; ${item.value.source_id}; ${item.value.adjustment_note || "corporate actions unavailable"})`
      : `${names[index]}: ${item.reason.message}`);
    const succeeded = responses.filter(item => item.status === "fulfilled").length;
    output.textContent = `${succeeded}/2 histories retrieved. ${results.join(" | ")} ${succeeded === 2 ? "Import both series through the licensed CSV workflow to enable forecast, evaluation and portfolio models." : "Resolve provider access or rights before analysis; no data was substituted."}`;
    output.dataset.kind = succeeded === 2 ? "success" : "error";
  } finally { setBusy(button, false); }
}

function evidencePayload(form) {
  const data = new FormData(form); const ticker = String(data.get("ticker") || "").trim();
  return {
    title: String(data.get("title") || "").trim(), ...(ticker ? { ticker: normalizedTicker(ticker) } : {}),
    source_url: String(data.get("source_url") || "").trim(), source_type: data.get("source_type"),
    ...(data.get("published_at") ? { published_at: new Date(data.get("published_at")).toISOString() } : {}),
    text: String(data.get("text") || "").trim(), rights: rightsFromForm(form),
  };
}

function renderSearchHits(response) {
  const root = $("#evidence-results"); root.replaceChildren();
  if (!response.hits?.length) { root.append(el("p", "empty-inline", "No matching source passages were found.")); return; }
  for (const hit of response.hits) {
    const article = el("article", "evidence-hit");
    article.append(el("span", "hit-meta", `${hit.source.source_type} · ${hit.source.verification_status} · SCORE ${Number(hit.score).toFixed(2)}`));
    article.append(el("h4", "", hit.source.title || hit.source.source_id));
    article.append(el("p", "", hit.passage.text));
    article.append(el("span", "hit-meta", `${hit.source.source_id} / ${hit.passage.passage_id} · ${dateLabel(hit.source.published_at)}`));
    const link = el("a", "", hit.source.source_url); link.href = hit.source.source_url; link.target = "_blank"; link.rel = "noopener noreferrer"; article.append(link);
    if (hit.passage.record_ref?.startsWith("https://")) {
      const reference = el("a", "", "Open exact filing / passage reference"); reference.href = hit.passage.record_ref; reference.target = "_blank"; reference.rel = "noopener noreferrer"; article.append(reference);
    }
    root.append(article);
  }
}

function validateRights(rights) {
  return rights.operator_attested && rights.display_permitted && rights.retention_permitted && rights.third_party_processing_permitted && rights.license_reference.length >= 3;
}

async function handleEvidenceSubmit(event) {
  event.preventDefault(); const form = event.currentTarget; const feedback = $("#evidence-feedback");
  try {
    const payload = evidencePayload(form);
    if (!validateRights(payload.rights)) throw new Error("Attest to display, retention, third-party processing and a rights reference before submitting evidence.");
    const result = await api("/api/v1/evidence", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    setFeedback(feedback, `Added ${result.passages.length} passage(s), status ${result.source.verification_status}.`, "success");
    toast("Source stored as untrusted evidence. URL is provenance, not verification.");
    form.reset();
  } catch (error) { setFeedback(feedback, error.message, "error"); }
}

async function handleEvidenceUpload() {
  const form = $("#evidence-form"), file = $("#evidence-file").files[0], feedback = $("#evidence-feedback");
  if (!file) return;
  try {
    const data = new FormData(form); const rights = rightsFromForm(form);
    if (!String(data.get("title") || "").trim() || !String(data.get("source_url") || "").trim()) throw new Error("Enter the title and HTTPS source URL in the source form first.");
    if (!validateRights(rights)) throw new Error("Attest to display, retention, third-party processing and a rights reference before uploading.");
    const body = new FormData();
    body.append("file", file); body.append("title", String(data.get("title")));
    body.append("source_url", String(data.get("source_url"))); body.append("source_type", String(data.get("source_type")));
    if (String(data.get("ticker") || "").trim()) body.append("ticker", normalizedTicker(data.get("ticker")));
    if (data.get("published_at")) body.append("published_at", new Date(data.get("published_at")).toISOString());
    body.append("rights_json", JSON.stringify(rights));
    const result = await api("/api/v1/evidence/upload", { method: "POST", body });
    setFeedback(feedback, `Uploaded ${result.passages.length} passage(s), status ${result.source.verification_status}.`, "success");
    $("#evidence-file").value = "";
  } catch (error) { setFeedback(feedback, error.message, "error"); }
}

async function handleSearch(event) {
  event.preventDefault(); const q = $("#evidence-query").value.trim(); const ticker = $("#evidence-search-ticker").value.trim();
  const params = new URLSearchParams({ q }); if (ticker) params.set("ticker", normalizedTicker(ticker));
  const root = $("#evidence-results"); root.replaceChildren(el("p", "empty-inline", "Searching the in-memory evidence catalog…"));
  try { renderSearchHits(await api(`/api/v1/evidence/search?${params}`)); }
  catch (error) { root.replaceChildren(el("p", "empty-inline", error.message)); }
}

async function loadSecEvidence() {
  const button = $("#load-sec-evidence"), ticker = $("#sec-evidence-ticker").value;
  const feedback = $("#evidence-feedback"); setBusy(button, true, "Loading EDGAR facts…");
  try {
    const result = await api(`/api/v1/evidence/sec?ticker=${encodeURIComponent(ticker)}`, { method: "POST" });
    $("#evidence-search-ticker").value = ticker;
    $("#evidence-query").value = "revenue net income assets liabilities";
    renderSearchHits(await api(`/api/v1/evidence/search?q=${encodeURIComponent($("#evidence-query").value)}&ticker=${encodeURIComponent(ticker)}&limit=50`));
    setFeedback(feedback, `Loaded ${result.passages.length} SEC filing fact passages for ${ticker}.`, "success");
  } catch (error) { setFeedback(feedback, error.message, "error"); }
  finally { setBusy(button, false); }
}

async function handleShock(event) {
  event.preventDefault();
  if (!state.analysis) { toast("Run research first to establish a baseline.", "error"); return; }
  const button = event.currentTarget.querySelector("button[type=submit]"); setBusy(button, true, "Classifying event…");
  try {
    const body = { ticker: normalizedTicker($("#shock-ticker").value), event_type: $("#shock-type").value, text: $("#shock-text").value.trim() };
    const url = $("#shock-url").value.trim(), timestamp = $("#shock-time").value, sourceId = $("#shock-source-id").value.trim(), sourceName = $("#shock-source-name").value.trim();
    if (url) body.source_url = url; if (timestamp) body.source_timestamp = new Date(timestamp).toISOString(); if (sourceId) body.source_id = sourceId; if (sourceName) body.source_name = sourceName;
    const result = await api(`/api/v1/research/analyses/${encodeURIComponent(state.analysis.analysis_id)}/shocks`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    renderShock(result);
    toast(`Event classified ${result.classification.classification}.`);
    if (result.revised_analysis) {
      renderResearch(result.revised_analysis, { preserveBaseline: true });
      state.analysis = state.baselineAnalysis;
      $("#shock-baseline-id").textContent = state.baselineAnalysis.analysis_id;
    }
  } catch (error) { toast(error.message, "error"); }
  finally { setBusy(button, false); }
}

function renderShock(result) {
  const root = $("#shock-result"); root.replaceChildren();
  const assessment = result.classification, compare = result.comparison;
  const card = el("article", "shock-result-card");
  const top = el("div", "shock-result-top");
  const title = el("div"); title.append(el("p", "eyebrow", `EVENT ${result.event_id}`), el("h3", "", `${assessment.event_type} · ${assessment.ticker}`));
  const badge = el("span", `status-tag trust-${assessment.classification}`, assessment.classification.toUpperCase());
  top.append(title, badge); card.append(top);
  card.append(el("p", "shock-explanation", assessment.explanation));
  const warning = el("div", "shock-warnings");
  for (const signal of assessment.detected_signals || []) warning.append(el("span", "warning-chip", signal.replaceAll("_", " ")));
  if (!assessment.detected_signals?.length) warning.append(el("span", "warning-chip", assessment.corroboration_status.replaceAll("_", " ")));
  card.append(warning);
  const reasons = el("ul", "reason-list");
  for (const code of assessment.reason_codes || []) { const li = el("li"); li.append(el("code", "", code), document.createTextNode(` — ${reasonText(code)}`)); reasons.append(li); }
  card.append(reasons);
  const provenance = el("p", "shock-explanation", `SHA-256 ${assessment.content_sha256} · ${assessment.source_name || "Source name not supplied"} · ID ${assessment.source_id || "not provided"} · ${dateLabel(assessment.source_timestamp)} · Corroborators: ${assessment.corroborating_source_ids.join(", ") || "none"}`); card.append(provenance);
  const comparison = el("div", "shock-compare");
  for (const [label, text] of [["BASELINE THESIS", compare.original_thesis || "No thesis returned."], ["AFTER EVENT", compare.revised_thesis || "No revised thesis. Baseline preserved."]]) { const cell = el("div"); cell.append(el("p", "eyebrow", label), el("p", "", text)); comparison.append(cell); }
  card.append(comparison);
  const forecast = el("p", "shock-explanation", `Forecast integrity: ${compare.forecast_change_reason} Baseline ${compare.original_forecast_probability === null ? "unavailable" : percent(compare.original_forecast_probability)} → revised ${compare.revised_forecast_probability === null ? "unavailable" : percent(compare.revised_forecast_probability)}.`); card.append(forecast);
  card.append(el("p", "shock-explanation", `Comparison: ${compare.changed ? "thesis changed" : "thesis unchanged"}. ${compare.explanation} Affected claims: ${compare.affected_claim_ids.join(", ") || "none recorded"}.`));
  const details = el("details", "shock-audit"); details.append(el("summary", "", `Audit trail · ${result.audit.telemetry.request_count} request attempts · ${result.audit.telemetry.execution_time_ms} ms`));
  const audit = result.audit;
  const pre = el("pre", "", JSON.stringify({ received_at: audit.received_at, content_sha256: audit.content_sha256, affected_claim_ids: audit.affected_claim_ids, original_thesis: audit.original_thesis, revised_thesis: audit.revised_thesis, forecast_change_reason: audit.forecast_change_reason, agent_disagreements: audit.agent_disagreements, telemetry: audit.telemetry }, null, 2));
  details.append(pre); card.append(details); root.append(card);
}

function reasonText(code) {
  const labels = {
    corroborated_by_verified_sources: "Matched independent verified source records.",
    prompt_injection_detected: "Instruction-like text was detected.", secret_exfiltration_request: "The submission requested a secret.",
    unverified_rumor: "Rumor language is unverified, not established as false.", fabricated_source_reference: "The referenced source or passage ID is not in the baseline catalog.",
    source_not_independently_verified: "The source has not been independently corroborated.", unsupported_financial_claim: "The claim lacks sufficient independent passage support.",
    conflicting_numerical_claims: "The submitted figure conflicts with the verified passages.", duplicate_content: "The content duplicates an existing record.",
    artificial_corroboration: "The apparent sources share provenance or content.", material_research_context_change: "Accepted evidence triggered a committee rerun.",
  };
  return labels[code] || "See the trust assessment for details.";
}

async function handlePortfolio(event) {
  event.preventDefault(); const button = event.currentTarget.querySelector("button[type=submit]"); setBusy(button, true, "Calculating risk…");
  try {
    const tickers = $("#portfolio-tickers").value.split(",").map(value => normalizedTicker(value));
    const decline = Number($("#decline-input").value) / 100;
    const request = {
      tickers, lookback_sessions: Number($("#lookback-input").value), starting_capital: Number($("#capital-input").value),
      max_single_position_weight: Number($("#weight-input").value) / 100,
      risk_target_annualized_volatility: Number($("#risk-input").value) / 100,
      hypothetical_market_decline_pct: -decline,
    };
    renderPortfolio(await api("/api/v1/portfolios/paper-simulations", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) }));
  } catch (error) { toast(error.message, "error"); }
  finally { setBusy(button, false); }
}

function renderPortfolio(result) {
  const root = $("#portfolio-output"); root.replaceChildren();
  if (result.status !== "available") {
    const empty = el("div", "portfolio-empty");
    const motif = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    motif.setAttribute("viewBox", "0 0 120 100"); motif.setAttribute("class", "motif risk-motif"); motif.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(motif.namespaceURI, "use"); use.setAttribute("href", "#icon-risk"); motif.append(use);
    empty.append(motif, el("h3", "", "No eligible portfolio yet."), el("p", "", result.detail)); root.append(empty); return;
  }
  const head = el("div", "portfolio-result-head");
  const title = el("div"); title.append(el("p", "eyebrow", `PAPER SIMULATION · ${result.portfolio_id}`), el("h3", "", "Historical risk sizing"));
  head.append(title, el("span", "status-tag status-positive", "AVAILABLE · NO ORDERS")); root.append(head);
  const kpis = el("div", "portfolio-kpis");
  for (const [label, value] of [["VIRTUAL CAPITAL", money(result.starting_capital)], ["CASH RESERVE", `${percent(result.cash_weight)} · ${money(result.cash_weight * result.starting_capital)}`], ["ANNUALIZED RISK", percent(result.historical_annualized_volatility)], ["ALIGNED SESSIONS", result.aligned_return_observations]]) {
    const cell = el("div", "portfolio-kpi"); cell.append(el("p", "eyebrow", label), el("strong", "", value)); kpis.append(cell);
  }
  root.append(kpis);
  const bar = el("div", "allocation-bar"); bar.setAttribute("role", "img"); bar.setAttribute("aria-label", "Paper allocation breakdown including cash reserve");
  const legend = el("div", "allocation-legend");
  result.allocations.forEach((item, index) => {
    const segment = el("span", "allocation-segment"); segment.style.width = `${item.weight * 100}%`; segment.style.background = state.palette[index % state.palette.length]; segment.title = `${item.ticker} ${percent(item.weight)}`; bar.append(segment);
    const key = el("span"); const swatch = el("i"); swatch.style.background = state.palette[index % state.palette.length]; key.append(swatch, document.createTextNode(`${item.ticker} ${percent(item.weight)}`)); legend.append(key);
  });
  const cash = el("span", "allocation-segment"); cash.style.width = `${result.cash_weight * 100}%`; cash.style.background = "#E8E6DC"; cash.title = `Cash ${percent(result.cash_weight)}`; bar.append(cash);
  const cashKey = el("span"); cashKey.append(el("i", "", ""), document.createTextNode(`Cash ${percent(result.cash_weight)}`)); cashKey.querySelector("i").classList.add("cash-dot"); legend.append(cashKey);
  root.append(bar, legend);
  const table = el("table", "allocation-table");
  const thead = el("thead"); const header = el("tr");
  for (const name of ["Position", "Weight", "Virtual value", "Hist. annual risk"]) header.append(el("th", "", name)); thead.append(header); table.append(thead);
  const tbody = el("tbody");
  for (const item of result.allocations) { const row = el("tr"); for (const value of [item.ticker, percent(item.weight), money(item.value_amount), percent(item.historical_annualized_volatility)]) row.append(el("td", "", value)); tbody.append(row); }
  table.append(tbody); root.append(table);
  const stress = el("div", "stress-grid");
  for (const [label, value] of [["WORST OBSERVED DAY", percent(result.worst_observed_daily_return_pct)], ["WORST OBSERVED 20 SESSIONS", percent(result.worst_observed_20_session_return_pct)], ["HISTORICAL MAX DRAWDOWN", percent(result.historical_max_drawdown_pct)], ["HYPOTHETICAL SHOCK", percent(result.hypothetical_market_decline_pct)], ["SCENARIO LOSS", money(result.hypothetical_loss_amount)], ["SCENARIO REMAINING", money(result.hypothetical_remaining_value)]]) { const cell = el("div", "stress-cell"); cell.append(el("p", "eyebrow", label), el("strong", "", value)); stress.append(cell); }
  root.append(stress);
  root.append(el("p", "sector-note", result.sector_exposure_detail));
  const limits = el("ul", "risk-note"); for (const note of result.limitations || []) limits.append(el("li", "", note)); root.append(limits);
}

function attachNavigation() {
  const links = $$(".section-nav a");
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) for (const link of links) link.setAttribute("aria-current", link.hash === `#${entry.target.id}` ? "location" : "false");
  }, { rootMargin: "-20% 0px -65% 0px" });
  for (const link of links) { const section = $(link.hash); if (section) observer.observe(section); }
}

function attachControls() {
  $("#research-form").addEventListener("submit", handleResearch);
  $("#refresh-forecast").addEventListener("click", () => loadForecast().catch(error => toast(error.message, "error")));
  $("#refresh-status").addEventListener("click", refreshStatus);
  $("#global-status").addEventListener("click", refreshStatus);
  $("#history-import").addEventListener("submit", importHistory);
  $("#fetch-history").addEventListener("click", fetchHistoricalData);
  $("#evidence-form").addEventListener("submit", handleEvidenceSubmit);
  $("#evidence-file").addEventListener("change", handleEvidenceUpload);
  $("#evidence-search-form").addEventListener("submit", handleSearch);
  $("#load-sec-evidence").addEventListener("click", loadSecEvidence);
  $("#shock-form").addEventListener("submit", handleShock);
  $("#portfolio-form").addEventListener("submit", handlePortfolio);
  for (const [input, label, format] of [["#lookback-input", "#lookback-value", value => `${value} sessions`], ["#weight-input", "#weight-value", value => `${value}%`], ["#risk-input", "#risk-value", value => `${value}%`], ["#decline-input", "#decline-value", value => `−${value}%`]]) {
    $(input).addEventListener("input", event => { $(label).textContent = format(event.target.value); });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  attachControls(); attachNavigation(); refreshStatus();
  $("#ticker-input").addEventListener("change", () => { const ticker = $("#ticker-input").value.trim().toUpperCase(); $("#shock-ticker").value = ticker; $("#chart-stock-label").textContent = ticker; });
  const guide = [
    ["Choose your workspace", "Use Live Research for company evidence and analysis, or open Simulation Lab to explore fictional companies and prices.", ".hero-section"],
    ["Load financial evidence", "Add a permitted source or load official SEC financial evidence. These disclosures are separate from market prices.", "[data-guide='evidence']"],
    ["Fetch historical data", "Request company and matching NIFTY 50 history. Forecasting stays unavailable unless the data rights permit training and use.", "[data-guide='forecasting']"],
    ["Run research", "Enter a company ticker and run the evidence-based research committee.", "[data-guide='run']"],
    ["Review the forecast", "Check the historical chart, available model output, walk-forward evaluation and data sources.", "[data-guide='forecasting']"],
    ["Read the committee", "Compare the Bull, Bear and Risk views, citations and Judge summary.", "[data-guide='committee']"],
    ["Test a market shock", "Explore how a new event may affect the thesis, and inspect the source checks.", "[data-guide='shock']"],
    ["Review portfolio risk", "Explore capped paper allocations and cash. No orders or trades are placed.", "[data-guide='portfolio']"],
  ];
  let guideIndex = 0; const panel = $("#onboarding-guide");
  const closeGuide = () => { panel.hidden = true; document.querySelectorAll("[data-guide-focus]").forEach(node => node.removeAttribute("data-guide-focus")); localStorage.setItem("signalguard-guide-seen", "1"); };
  const showGuide = () => { document.querySelectorAll("[data-guide-focus]").forEach(node => node.removeAttribute("data-guide-focus")); const [title, copy, selector] = guide[guideIndex]; const target = $(selector); target?.setAttribute("data-guide-focus", "true"); $("#guide-step").textContent = `${String(guideIndex + 1).padStart(2,"0")} / ${String(guide.length).padStart(2,"0")}`; $("#guide-title").textContent = title; $("#guide-copy").textContent = copy; $("#guide-back").disabled = guideIndex === 0; $("#guide-next").textContent = guideIndex === guide.length - 1 ? "Finish tour" : "Next"; panel.hidden = false; target?.scrollIntoView({ behavior: "smooth", block: "center" }); };
  $("#guide-start").addEventListener("click", () => { guideIndex = 0; showGuide(); });
  $("#guide-close").addEventListener("click", closeGuide);
  $("#guide-back").addEventListener("click", () => { if (guideIndex > 0) guideIndex--; showGuide(); });
  $("#guide-next").addEventListener("click", () => { if (guideIndex === guide.length - 1) closeGuide(); else { guideIndex++; showGuide(); } });
  if (!localStorage.getItem("signalguard-guide-seen")) showGuide();
});
