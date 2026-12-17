"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  documents: [],
  evaluation: [],
  activePage: "chat",
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function percent(value) {
  return value === null || value === undefined
    ? "—"
    : `${(value * 100).toFixed(1)}%`;
}

async function request(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error("The server returned an invalid response.");
    }
  }
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status}).`);
  }
  return data;
}

function showPage(page) {
  state.activePage = page;
  document.querySelectorAll(".page").forEach((node) => {
    node.classList.toggle("active", node.id === `page-${page}`);
  });
  document.querySelectorAll("[data-page]").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === page);
  });
  if (page === "documents") loadDocuments();
  if (page === "evaluation") loadEvaluation();
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("campusgpt-theme", theme);
  $("theme-toggle").textContent = theme === "dark" ? "☀" : "◐";
  $("theme-toggle").setAttribute(
    "aria-label",
    theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
  );
}

function updateConfigSummary() {
  const method = $("method").selectedOptions[0].textContent.split(" · ")[0];
  const chunk = $("chunk-size").value;
  const overlap = $("chunk-overlap").value;
  const topK = $("top-k").value;
  $("top-k-value").textContent = topK;
  $("threshold-value").textContent = Number($("threshold").value).toFixed(2);
  $("config-summary").textContent =
    `${method} · ${chunk} sentence chunks · overlap ${overlap} · K=${topK}`;
}

function showToast(message) {
  $("toast").textContent = message;
  $("toast").classList.remove("hidden");
  window.setTimeout(() => $("toast").classList.add("hidden"), 3200);
}

function addUserMessage(question) {
  const message = element("article", undefined, "chat-message user");
  message.append(element("div", "You", "message-role"), element("p", question));
  $("conversation").append(message);
}

function addAssistantMessage(data) {
  const message = element("article", undefined, "chat-message assistant");
  message.append(element("div", "CampusGPT", "message-role"));
  const statePill = element(
    "span",
    data.abstained ? "Abstained" : "Evidence supported",
    data.abstained ? "answer-pill warn" : "answer-pill",
  );
  message.append(statePill);
  message.append(element("p", data.answer, "answer-copy"));

  if (data.claims.length) {
    const sourceHeading = element("h3", "Expandable citations");
    message.append(sourceHeading);
    data.claims.forEach((claim, index) => {
      const details = element("details", undefined, "source-details");
      const summary = element(
        "summary",
        `[${index + 1}] ${claim.title} · ${claim.source_id}`,
      );
      const body = element("div", undefined, "source-body");
      body.append(element("p", claim.quote));
      const view = element("button", "Open source passage", "text-button");
      view.type = "button";
      view.dataset.docId = claim.doc_id;
      view.dataset.sourceId = claim.source_id;
      view.addEventListener("click", () => openSourceDialog(claim.doc_id, claim.source_id));
      body.append(view);
      details.append(summary, body);
      message.append(details);
    });
  }

  const retrieved = element("details", undefined, "trace-details");
  retrieved.append(
    element("summary", `Retrieved passages (${data.retrieved.length})`),
  );
  const retrievedBody = element("div", undefined, "trace-body");
  data.retrieved.forEach((passage, index) => {
    const card = element("div", undefined, "passage-card");
    card.append(
      element("strong", `${index + 1}. ${passage.title}`),
      element("p", passage.text),
      element("small", `${passage.id} · relevance ${passage.score}`),
    );
    retrievedBody.append(card);
  });
  if (!data.retrieved.length) {
    retrievedBody.append(element("p", "No passages matched.", "micro"));
  }
  retrieved.append(retrievedBody);
  message.append(retrieved);

  const trace = element("details", undefined, "trace-details");
  trace.append(element("summary", "Answer decision trace"));
  const traceBody = element("div", undefined, "trace-body");
  const traceData = data.trace || {};
  const traceRows = [
    ["Decision", traceData.decision || (data.abstained ? "abstained" : "answered")],
    ["Retrieval", traceData.retrieval_method || data.config.method],
    ["Chunks", `${traceData.chunk_size || data.config.chunk_size} / overlap ${traceData.chunk_overlap ?? data.config.chunk_overlap}`],
    ["Top K", traceData.top_k || data.config.top_k],
    ["Rerank", traceData.rerank ?? data.config.rerank ? "enabled" : "disabled"],
    ["Coverage", data.coverage],
    ["Mode", data.mode],
  ];
  traceRows.forEach(([label, value]) => {
    const row = element("div", undefined, "trace-row");
    row.append(element("span", label), element("strong", String(value)));
    traceBody.append(row);
  });
  trace.append(traceBody);
  message.append(trace);

  $("conversation").append(message);
  $("conversation").scrollTop = $("conversation").scrollHeight;
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  $("chat-error").classList.add("hidden");
  $("chat-loading").classList.remove("hidden");
  $("ask").disabled = true;
  $("chat-empty").classList.add("hidden");
  addUserMessage(question);
  try {
    const data = await request("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        method: $("method").value,
        chunk_size: Number($("chunk-size").value),
        chunk_overlap: Number($("chunk-overlap").value),
        top_k: Number($("top-k").value),
        min_coverage: Number($("threshold").value),
        rerank: $("rerank").checked,
        mode: $("mode").value,
      }),
    });
    addAssistantMessage(data);
  } catch (error) {
    $("chat-error").textContent = error.message;
    $("chat-error").classList.remove("hidden");
  } finally {
    $("chat-loading").classList.add("hidden");
    $("ask").disabled = false;
    $("question").value = "";
    $("char-count").textContent = "0 / 500";
  }
}

async function openSourceDialog(docId, sourceId) {
  try {
    const passages = await request(`/api/documents/${encodeURIComponent(docId)}/passages`);
    const passage = passages.find((item) => item.id === sourceId);
    if (!passage) throw new Error("The cited passage is no longer available.");
    $("source-dialog-title").textContent = passage.id;
    $("source-dialog-meta").textContent =
      `${passage.format.toUpperCase()} · page ${passage.page}`;
    $("source-dialog-text").textContent = passage.text;
    $("source-dialog").showModal();
  } catch (error) {
    showToast(error.message);
  }
}

function renderDocuments(documents) {
  $("document-list").replaceChildren();
  const query = $("document-search").value.trim().toLowerCase();
  const visible = documents.filter((doc) =>
    `${doc.title} ${doc.id}`.toLowerCase().includes(query),
  );
  $("document-empty").classList.toggle("hidden", visible.length !== 0);
  visible.forEach((doc) => {
    const card = element("article", undefined, "document-card");
    card.append(
      element("span", doc.format.toUpperCase(), "format-pill"),
      element("h2", doc.title),
      element("p", `${doc.page_count} page${doc.page_count === 1 ? "" : "s"} · ${doc.source}`, "micro"),
    );
    const actions = element("div", undefined, "card-actions");
    const inspect = element("button", "Inspect passages", "secondary-button");
    inspect.type = "button";
    inspect.addEventListener("click", () => inspectDocument(doc.id, doc.title));
    const remove = element("button", "Remove", "danger-button");
    remove.type = "button";
    remove.addEventListener("click", () => removeDocument(doc.id, doc.title));
    actions.append(inspect, remove);
    card.append(actions);
    $("document-list").append(card);
  });
}

async function loadDocuments() {
  try {
    state.documents = await request("/api/documents");
    renderDocuments(state.documents);
  } catch (error) {
    $("document-error").textContent = error.message;
    $("document-error").classList.remove("hidden");
  }
}

async function uploadDocument(event) {
  event.preventDefault();
  const file = $("document-file").files[0];
  if (!file) return;
  $("document-loading").classList.remove("hidden");
  $("document-error").classList.add("hidden");
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await request("/api/documents", { method: "POST", body: form });
    showToast(`Indexed ${result.title} (${result.pages} pages).`);
    $("upload-form").reset();
    await loadDocuments();
  } catch (error) {
    $("document-error").textContent = error.message;
    $("document-error").classList.remove("hidden");
  } finally {
    $("document-loading").classList.add("hidden");
  }
}

async function removeDocument(documentId, title) {
  if (!window.confirm(`Remove ${title} from this workspace?`)) return;
  try {
    await request(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    });
    showToast(`Removed ${title}.`);
    await loadDocuments();
  } catch (error) {
    $("document-error").textContent = error.message;
    $("document-error").classList.remove("hidden");
  }
}

async function inspectDocument(documentId, title) {
  try {
    const passages = await request(
      `/api/documents/${encodeURIComponent(documentId)}/passages`,
    );
    $("passage-title").textContent = title;
    $("passage-list").replaceChildren();
    passages.forEach((passage) => {
      const card = element("article", undefined, "passage-card");
      card.append(
        element("strong", `${passage.id} · page ${passage.page}`),
        element("p", passage.text),
      );
      $("passage-list").append(card);
    });
    $("passage-inspector").classList.remove("hidden");
    $("passage-inspector").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    $("document-error").textContent = error.message;
    $("document-error").classList.remove("hidden");
  }
}

function renderBarChart(targetId, rows, key, label) {
  const target = $(targetId);
  target.replaceChildren();
  rows.forEach((row) => {
    const value = row[key];
    const chartRow = element("div", undefined, "bar-row");
    chartRow.append(
      element("span", `${row.method.toUpperCase()} · c${row.chunk_size}/k${row.top_k}`),
      element("strong", percent(value)),
    );
    const track = element("div", undefined, "bar-track");
    const fill = element("i");
    fill.style.width = percent(value);
    track.append(fill);
    chartRow.append(track);
    target.append(chartRow);
  });
  if (!rows.length) target.append(element("p", `No ${label} data.`, "micro"));
}

function renderEvaluation(rows) {
  state.evaluation = rows;
  const primary = rows.find(
    (row) => row.method === "bm25" && row.chunk_size === 2 && row.top_k === 2,
  ) || rows[0];
  $("evaluation-empty").classList.toggle("hidden", rows.length !== 0);
  $("evaluation-content").classList.toggle("hidden", rows.length === 0);
  if (!primary) return;
  const metrics = [
    ["Retrieval hit@K", primary.retrieval_hit_rate_at_k],
    ["Answer relevance", primary.answer_relevance],
    ["Correct abstention", primary.correct_abstention_rate],
    ["Overall pass", primary.overall_pass_rate],
  ];
  $("evaluation-metrics").replaceChildren();
  metrics.forEach(([label, value]) => {
    const card = element("article", undefined, "metric-card");
    card.append(element("span", label), element("strong", percent(value)));
    $("evaluation-metrics").append(card);
  });
  renderBarChart("quality-chart", rows, "retrieval_hit_rate_at_k", "retrieval");
  renderBarChart("tradeoff-chart", rows, "overall_pass_rate", "pass");
  $("evaluation-table").replaceChildren();
  rows.forEach((row) => {
    const tableRow = element("tr");
    [
      row.method.toUpperCase(),
      `${row.chunk_size} / ${row.top_k}`,
      percent(row.retrieval_hit_rate_at_k),
      percent(row.precision_at_k),
      percent(row.answer_relevance),
      percent(row.correct_abstention_rate),
      percent(row.overall_pass_rate),
    ].forEach((value) => tableRow.append(element("td", value)));
    $("evaluation-table").append(tableRow);
  });
}

async function loadEvaluation() {
  try {
    const rows = await request("/api/benchmark");
    renderEvaluation(rows);
  } catch (error) {
    $("evaluation-error").textContent = error.message;
    $("evaluation-error").classList.remove("hidden");
  }
}

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = element("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

function csvEscape(value) {
  const text = value === null || value === undefined ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

function exportEvaluation(format) {
  if (!state.evaluation.length) {
    showToast("No evaluation results to export.");
    return;
  }
  if (format === "json") {
    download(
      "campusgpt-evaluation.json",
      JSON.stringify(state.evaluation, null, 2),
      "application/json",
    );
    return;
  }
  const fields = Object.keys(state.evaluation[0]);
  const rows = [
    fields.map(csvEscape).join(","),
    ...state.evaluation.map((row) =>
      fields.map((field) => csvEscape(row[field])).join(","),
    ),
  ];
  download("campusgpt-evaluation.csv", rows.join("\n"), "text/csv");
}

async function init() {
  const savedTheme = localStorage.getItem("campusgpt-theme");
  const theme = savedTheme || (
    window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"
  );
  setTheme(theme);
  document.querySelectorAll("[data-page]").forEach((button) =>
    button.addEventListener("click", () => showPage(button.dataset.page)),
  );
  $("brand-home").addEventListener("click", () => showPage("chat"));
  $("theme-toggle").addEventListener("click", () =>
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"),
  );
  $("question-form").addEventListener("submit", ask);
  $("question").addEventListener("input", () =>
    $("char-count").textContent = `${$("question").value.length} / 500`,
  );
  $("clear-chat").addEventListener("click", () => {
    $("conversation").replaceChildren();
    $("conversation").append($("chat-empty"));
    $("chat-empty").classList.remove("hidden");
  });
  document.querySelectorAll("[data-example]").forEach((button) =>
    button.addEventListener("click", () => {
      $("question").value = button.dataset.example;
      $("question").dispatchEvent(new Event("input"));
      $("question").focus();
    }),
  );
  ["method", "chunk-size", "chunk-overlap", "top-k", "threshold"].forEach(
    (id) => $(id).addEventListener("input", updateConfigSummary),
  );
  $("upload-form").addEventListener("submit", uploadDocument);
  $("document-search").addEventListener("input", () =>
    renderDocuments(state.documents),
  );
  $("close-passages").addEventListener("click", () =>
    $("passage-inspector").classList.add("hidden"),
  );
  $("close-source-dialog").addEventListener("click", () =>
    $("source-dialog").close(),
  );
  $("export-json").addEventListener("click", () => exportEvaluation("json"));
  $("export-csv").addEventListener("click", () => exportEvaluation("csv"));

  try {
    const info = await request("/api/info");
    $("server-status").textContent = "Local workspace";
    if (info.llm_enabled) {
      $("llm-option").disabled = false;
      $("llm-option").textContent = "LLM · configured";
    }
    state.documents = info.document_list || [];
    renderDocuments(state.documents);
  } catch (error) {
    $("server-status").textContent = "Unavailable";
    $("chat-error").textContent = error.message;
    $("chat-error").classList.remove("hidden");
  }
  updateConfigSummary();
}

init();
