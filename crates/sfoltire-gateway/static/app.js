"use strict";

// Everything the server returns is untrusted text. This file builds DOM nodes
// and assigns `textContent`; it never injects markup through an HTML string
// sink.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const nf = new Intl.NumberFormat();

const state = {
  project: localStorage.getItem("sfoltire.project") || "",
  token: localStorage.getItem("sfoltire.token") || "",
  theme: localStorage.getItem("sfoltire.theme") || "dark",
  auto: localStorage.getItem("sfoltire.auto") !== "0",
  health: null,
  projects: [],
  sessions: [],
  messages: [],
  blocks: [],
  facts: [],
  selectedSession: "",
  msgRoleFilter: "",
  msgOnlyPruned: false,
  msgQuery: "",
  lastSearch: null,
  lastSearchAt: 0,
  searchActive: false,
  lastUpdate: 0,
  background: false,
  sigs: {},
  projectsAt: 0,
  projectSig: "",
  failures: 0,
};

// Polling is self-scheduled: the next tick starts only after the previous one
// finishes, and the delay backs off while the gateway is unreachable. Nothing
// runs while the tab is hidden.
const REFRESH_MS = {
  base: 15000,
  max: 120000,
  searchStale: 90000,
  projects: 60000,
};

let refreshTimer = null;
let refreshing = false;

function unchanged(key, data) {
  let signature;
  try {
    signature = JSON.stringify(data);
  } catch {
    return false;
  }
  if (state.sigs[key] === signature) return true;
  state.sigs[key] = signature;
  return false;
}

// ── progress + live indicator ──────────────────────────────────────────────

let inflight = 0;

function progressStart() {
  inflight += 1;
  if (!state.background) $("#progress").classList.add("active");
}

function progressEnd() {
  inflight = Math.max(0, inflight - 1);
  if (inflight === 0) $("#progress").classList.remove("active");
}

function touchLive() {
  state.lastUpdate = Date.now();
  const node = $("#live-status");
  node.classList.remove("updating");
  node.lastChild.textContent = "updated " + new Date(state.lastUpdate).toLocaleTimeString();
  node.title = "Last successful refresh: " + new Date(state.lastUpdate).toLocaleString();
}

function markUpdating() {
  const node = $("#live-status");
  if (!state.background) node.classList.add("updating");
}

async function background(fn) {
  const previous = state.background;
  state.background = true;
  try {
    return await fn();
  } finally {
    state.background = previous;
  }
}

// ── DOM helpers ────────────────────────────────────────────────────────────

function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = String(value);
    else if (key === "value") el.value = value;
    else if (key === "checked") el.checked = Boolean(value);
    else if (key.startsWith("on") && typeof value === "function") {
      el.addEventListener(key.slice(2), value);
    } else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

function cell(text, cls) {
  return h("td", { class: cls || "" }, text === null || text === undefined ? "—" : String(text));
}

function table(headers, rows, emptyText) {
  const thead = h("thead", {}, h("tr", {}, ...headers.map((label) => h("th", {}, label))));
  const tbody = h("tbody");
  if (!rows.length) {
    tbody.append(h("tr", {}, h("td", { class: "empty", colspan: String(headers.length) }, emptyText || "No rows.")));
  } else {
    for (const row of rows) tbody.append(row);
  }
  return h("table", {}, thead, tbody);
}

function badge(text, cls, title) {
  return h("span", { class: "badge " + (cls || ""), title: title || `Status: ${text}` }, text);
}

function toast(message, isError) {
  const previous = $(".toast");
  if (previous) previous.remove();
  const node = h("div", { class: "toast" + (isError ? " error" : "") }, message);
  document.body.append(node);
  window.setTimeout(() => node.remove(), 5000);
}

function report(error) {
  toast(error && error.message ? error.message : String(error), true);
}

// ── formatting ─────────────────────────────────────────────────────────────

function num(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return nf.format(Number(value));
}

function mb(bytes) {
  if (bytes === null || bytes === undefined || Number(bytes) < 0) return "—";
  return (Number(bytes) / 1048576).toFixed(1) + " MB";
}

function ms(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(2) + " ms";
}

function pct(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(1) + "%";
}

function fmtTime(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? String(iso) : date.toLocaleString();
}

function short(text, limit) {
  const value = text === null || text === undefined ? "" : String(text);
  return value.length > limit ? value.slice(0, limit) + "…" : value;
}

// ── HTTP ───────────────────────────────────────────────────────────────────

async function rawRequest(path, opts) {
  const options = Object.assign({}, opts || {});
  const headers = Object.assign({}, options.headers || {});
  if (options.body && !headers["content-type"]) headers["content-type"] = "application/json";
  if (state.token) headers.authorization = "Bearer " + state.token;
  options.headers = headers;
  return fetch(path, options);
}

async function parseResponse(response) {
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }
  if (!response.ok) {
    let message = response.statusText;
    if (data && data.error) message = data.error.message || JSON.stringify(data.error);
    else if (typeof data === "string" && data) message = data;
    const error = new Error(message || "request failed");
    error.status = response.status;
    throw error;
  }
  return data;
}

async function api(path, opts) {
  progressStart();
  markUpdating();
  try {
    let response = await rawRequest(path, opts);
    if (response.status === 401) {
      const token = window.prompt("API token (SFOLTIRE_API_TOKEN):");
      if (!token) throw new Error("unauthorized: missing token");
      state.token = token.trim();
      localStorage.setItem("sfoltire.token", state.token);
      response = await rawRequest(path, opts);
    }
    const data = await parseResponse(response);
    touchLive();
    return data;
  } finally {
    progressEnd();
  }
}

// ── status bar ─────────────────────────────────────────────────────────────

function pill(label, detail, ok, title) {
  return h(
    "span",
    { class: "pill " + (ok ? "ok" : "bad"), title: title || "" },
    h("span", { class: "dot" }),
    h("b", {}, label),
    h("span", { class: "detail" }, detail)
  );
}

function renderPills() {
  const health = state.health;
  const host = $("#status-pills");
  if (!health || unchanged("pills", health)) return;
  host.replaceChildren();

  const model = health.upstream_model || health.upstream?.model || "";
  host.append(
    pill(
      "TabbyAPI :8080",
      model || "unreachable",
      Boolean(model),
      model
        ? `Upstream model "${model}" at ${health.upstream?.url || ":8080"}; completions are proxied through it`
        : "Upstream model is unreachable; the gateway cannot forward completions"
    )
  );
  host.append(
    pill(
      "Harrier :8082",
      `${health.embedding?.dim || "?"}d · ${num(health.embedding_pending_blocks)} pending`,
      Boolean(health.embedding?.ok),
      `CPU embedding service at ${health.embedding?.url || ":8082"} (${health.embedding?.dim || "?"} dims); ${num(health.embedding_pending_blocks)} blocks pending embedding`
    )
  );
  host.append(
    pill(
      "PostgreSQL",
      `:5433 · ${mb(health.db_size_bytes)}`,
      Boolean(health.db?.ok),
      `PostgreSQL + pgvector: memory blocks, messages, code edges and the truth ledger (${mb(health.db_size_bytes)})`
    )
  );
  const roots = health.active_flags?.watch_roots || [];
  host.append(
    pill(
      "Watcher",
      `${roots.length} root${roots.length === 1 ? "" : "s"}`,
      roots.length > 0,
      roots.length
        ? `Watching ${roots.length} project root(s) and incrementally re-indexing changed files, code_edges and embeddings:\n${roots
            .map((r) => `${r.project} → ${r.root}`)
            .join("\n")}`
        : "No watch roots registered: incremental file watching is off (start with --watch DIR)"
    )
  );
}

function flag(label, on, detail) {
  return h("span", { class: "flag " + (on ? "on" : "off"), title: detail || "" }, label);
}

function renderFlags() {
  const health = state.health;
  const host = $("#flag-badges");
  if (!health) return;
  const flags = health.active_flags || {};
  if (unchanged("flags", flags)) return;
  host.replaceChildren(
    flag(
      "Loop Break",
      Boolean(flags.loop_break),
      "Detect semantic reasoning loops via cosine similarity, distill progress and re-prefill with thinking off (SFOLTIRE_LOOP_BREAK)"
    ),
    flag(
      `ReFold stride=${flags.refold_stride ?? "?"}`,
      Number(flags.refold_stride) > 1,
      "Batch foldable blocks into stride-sized milestones while keeping the newest 3 blocks per kind verbatim inline (SFOLTIRE_REFOLD_STRIDE)"
    ),
    flag(
      `Pending cap ${num(flags.pending_max_chars)}`,
      Number(flags.pending_max_chars) > 0,
      "Adaptive pressure valve: fold pending blocks immediately when waiting blocks exceed this character cap (SFOLTIRE_REFOLD_PENDING_MAX_CHARS)"
    ),
    flag(
      "Coordinated epoch",
      Boolean(flags.coordinated_epoch),
      "Whenever any kind triggers a fold, flush PendingMilestone blocks across other kinds in the same turn to consolidate KV-cache re-prefills (SFOLTIRE_REFOLD_COORDINATED_EPOCH)"
    ),
    flag(
      "Query guard",
      Boolean(flags.query_guard),
      "Keep old blocks inline when they lexically overlap the latest user query so active context is not folded (SFOLTIRE_REFOLD_QUERY_GUARD)"
    ),
    flag(
      "Query graph",
      Boolean(flags.query_guard_graph),
      "Extend the query guard one hop across code_edges so imported/called files stay inline too (SFOLTIRE_REFOLD_QUERY_GUARD_GRAPH)"
    ),
    flag(
      "Length rescue",
      Boolean(flags.length_rescue),
      "Recover blank finish_reason=length replies by distilling partial reasoning and re-prefilling a concise final answer (SFOLTIRE_LENGTH_RESCUE)"
    ),
    flag(
      "Clean alias",
      Boolean(flags.clean_alias),
      "Strip Hanzi leakage and hide reasoning when requests target a -clean model alias (SFOLTIRE_CLEAN_ALIAS)"
    )
  );
}

function projectNames() {
  return state.projects.map((p) => p.project);
}

function currentProject() {
  if (state.project) return state.project;
  const configured = state.health?.project || "";
  if (configured && (!state.projects.length || projectNames().includes(configured))) {
    return configured;
  }
  return projectNames()[0] || configured;
}

function renderProjectSelect() {
  const select = $("#project-select");
  const names = projectNames();
  if (!names.length && currentProject()) names.push(currentProject());
  const signature = names.join("\u0000");
  if (state.projectSig !== signature) {
    select.replaceChildren(
      ...names.map((name) => h("option", { value: name }, name || "(default)"))
    );
    state.projectSig = signature;
  }
  select.value = currentProject();
}

async function loadProjects() {
  const data = await api("/v1/projects");
  state.projects = data.projects || [];
}

async function refreshStatus() {
  state.health = await api("/health");
  // Project discovery is a heavier aggregate than health; refresh it at most
  // once a minute (or immediately while the list is still empty).
  if (
    !state.projects.length ||
    Date.now() - state.projectsAt > REFRESH_MS.projects
  ) {
    await loadProjects();
    state.projectsAt = Date.now();
  }
  if (!state.project) state.project = currentProject();
  renderProjectSelect();
  renderPills();
  renderFlags();
}

// ── sessions + blocks ─────────────────────────────────────────────────────

function renderSessions() {
  const host = $("#sessions-table");
  if (!state.sessions.length) {
    if (unchanged("sessions", state.sessions)) return;
    host.replaceChildren(h("div", { class: "empty" }, "No sessions for this project."));
    return;
  }
  if (unchanged("sessions", state.sessions)) return;
  const rows = state.sessions.map((session) => {
    const row = h(
      "tr",
      {
        class:
          "clickable" + (state.selectedSession === session.id ? " selected" : ""),
      },
      cell(fmtTime(session.last_activity)),
      cell(session.model, "mono"),
      cell(num(session.message_count), "num"),
      cell(pct(session.cache_hit_pct), "num"),
      cell(num(session.folded_count), "num"),
      cell(num(session.saved_chars), "num"),
      cell(session.avg_tok_s == null ? "—" : Number(session.avg_tok_s).toFixed(1), "num"),
      cell(session.avg_ttft_ms == null ? "—" : Number(session.avg_ttft_ms).toFixed(0) + " ms", "num"),
      h(
        "td",
        { class: "num" },
        h(
          "button",
          {
            class: "icon danger",
            title: "Delete this session",
            "aria-label": "Delete session",
            onclick: (event) => {
              event.stopPropagation();
              deleteSession(session.id).catch(report);
            },
          },
          "×"
        )
      )
    );
    row.addEventListener("click", () => {
      state.selectedSession = session.id;
      $$("#sessions-table tbody tr").forEach((tr) => tr.classList.remove("selected"));
      row.classList.add("selected");
      loadMessages(session.id).catch(report);
    });
    return row;
  });
  host.replaceChildren(
    table(
      ["updated", "model", "msgs", "cache", "folded", "saved", "tok/s", "ttft", ""],
      rows,
      "No sessions."
    )
  );
}

async function deleteSession(sessionId) {
  await api(`/v1/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  if (state.selectedSession === sessionId) {
    state.selectedSession = "";
    state.messages = [];
    renderMessages();
  }
  toast("Session deleted.");
  await refreshSessions();
}

async function clearSessions() {
  const days = Number($("#clear-days").value);
  const project = currentProject();
  if (days === 0) {
    const ok = window.confirm(
      `Delete every session in project "${project}"? Messages are removed with them.`
    );
    if (!ok) return;
  }
  const button = $("#clear-sessions");
  button.disabled = true;
  try {
    const data = await api("/v1/sessions/clear", {
      method: "POST",
      body: JSON.stringify({ project, older_than_days: days, all: days === 0 }),
    });
    toast(`Deleted ${num(data.deleted)} session(s).`);
    if (state.selectedSession) {
      state.selectedSession = "";
      state.messages = [];
      renderMessages();
    }
    await refreshSessions();
  } finally {
    button.disabled = false;
  }
}

async function refreshSessions() {
  const params = new URLSearchParams({ limit: "30" });
  if (currentProject()) params.set("project", currentProject());
  const data = await api("/v1/sessions?" + params.toString());
  state.sessions = data.sessions || [];
  renderSessions();
}

function messageCard(message) {
  const head = h(
    "div",
    { class: "msg-head" },
    badge(message.role, message.role, `Message role: ${message.role}`),
    message.pruned
      ? badge("pruned", "pruned", "Content was folded out of the live request; the full text stays in memory")
      : null,
    h("span", { class: "muted" }, fmtTime(message.created_at)),
    message.prompt_tokens == null ? null : h("span", { class: "muted" }, `${num(message.prompt_tokens)} prompt`),
    message.cached_tokens == null ? null : h("span", { class: "muted" }, `${num(message.cached_tokens)} cached`),
    message.ttft_ms == null ? null : h("span", { class: "muted" }, `ttft ${num(message.ttft_ms)} ms`),
    message.tok_s == null ? null : h("span", { class: "muted" }, `${Number(message.tok_s).toFixed(1)} tok/s`)
  );

  const card = h("div", { class: "msg" }, head, h("pre", { class: "content" }, message.raw_content || ""));

  if (message.reasoning) {
    card.append(
      h("details", {}, h("summary", {}, "reasoning"), h("pre", { class: "content" }, message.reasoning))
    );
  }

  const folded = Array.isArray(message.folded_blocks) ? message.folded_blocks : [];
  if (folded.length) {
    const stubs = h("div", { class: "stub" }, h("span", {}, "folded:"));
    for (const entry of folded) {
      if (!entry || !entry.mem_id) continue;
      stubs.append(
        h(
          "button",
          {
            title: `Open ${entry.mem_id} (${entry.kind || "block"} ${entry.path || ""}) in the memory inspector`.trim(),
            onclick: () => openMemory(entry.mem_id).catch(report),
          },
          entry.mem_id
        )
      );
      stubs.append(h("span", {}, `${entry.kind || ""} ${entry.path || ""}`.trim()));
    }
    card.append(stubs);
  }
  return card;
}

function dedupMessages(messages) {
  const out = [];
  for (const message of messages) {
    const previous = out[out.length - 1];
    if (
      message.role === "user" &&
      previous &&
      previous.role === "user" &&
      (previous.raw_content || "") === (message.raw_content || "")
    ) {
      continue;
    }
    out.push(message);
  }
  return out;
}

function messageMatchesFilter(message) {
  if (state.msgRoleFilter && message.role !== state.msgRoleFilter) return false;
  if (state.msgOnlyPruned && !message.pruned) return false;
  const query = state.msgQuery.trim().toLowerCase();
  if (!query) return true;
  const foldedText = Array.isArray(message.folded_blocks)
    ? message.folded_blocks
        .map((entry) => `${entry?.mem_id || ""} ${entry?.kind || ""} ${entry?.path || ""}`)
        .join(" ")
    : "";
  const haystack = `${message.role || ""}\n${message.raw_content || ""}\n${message.reasoning || ""}\n${foldedText}`.toLowerCase();
  return haystack.includes(query);
}

function renderMessages(preserveScroll) {
  const host = $("#messages");
  const countNode = $("#msg-count");
  const scroll = preserveScroll ? host.scrollTop : 0;
  if (!state.selectedSession) {
    if (countNode) countNode.textContent = "";
    host.replaceChildren(h("div", { class: "muted" }, "Select a session."));
    return;
  }
  const deduped = dedupMessages(state.messages || []);
  const filtered = deduped.filter(messageMatchesFilter);
  if (countNode) {
    countNode.textContent =
      filtered.length === deduped.length
        ? `(${deduped.length})`
        : `(${filtered.length} / ${deduped.length})`;
  }
  host.replaceChildren();
  if (!deduped.length) {
    host.append(h("div", { class: "empty" }, "No messages in this session."));
    return;
  }
  if (!filtered.length) {
    host.append(h("div", { class: "empty" }, "No messages match the current filter."));
    return;
  }
  for (const message of filtered) {
    host.append(messageCard(message));
  }
  if (preserveScroll) host.scrollTop = scroll;
}

async function loadMessages(sessionId, quiet) {
  const host = $("#messages");
  if (!quiet) host.replaceChildren(h("div", { class: "muted" }, "Loading…"));
  const data = await api(
    `/v1/sessions/${encodeURIComponent(sessionId)}/messages?limit=500`
  );
  const messages = data.messages || [];
  if (quiet && unchanged("messages:" + sessionId, messages)) return;
  state.messages = messages;
  renderMessages(Boolean(quiet));
}

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = h("a", { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function safeSlug(text) {
  return String(text || "default")
    .replace(/[^a-zA-Z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "") || "default";
}

function sessionToMarkdown(session, messages) {
  const ordered = messages.slice().reverse();
  const lines = [
    `# sfoltire Session Export`,
    "",
    `- **Session ID**: \`${session?.id || state.selectedSession}\``,
    `- **Project**: \`${session?.project || currentProject()}\``,
    `- **Model**: \`${session?.model || "unknown"}\``,
    `- **Exported**: ${new Date().toISOString()}`,
  ];
  if (session) {
    lines.push(
      `- **Messages**: ${num(session.message_count)}`,
      `- **Prompt tokens**: ${num(session.total_prompt_tokens)}`,
      `- **Cached tokens**: ${num(session.total_cached_tokens)} (${pct(session.cache_hit_pct)})`,
      `- **Folded blocks**: ${num(session.folded_count)}`,
      `- **Saved chars**: ${num(session.saved_chars)}`,
      `- **Avg tok/s**: ${session.avg_tok_s == null ? "—" : Number(session.avg_tok_s).toFixed(1)}`,
      `- **Avg TTFT**: ${session.avg_ttft_ms == null ? "—" : Number(session.avg_ttft_ms).toFixed(0) + " ms"}`
    );
  }
  lines.push("", "---", "");
  ordered.forEach((msg, index) => {
    const meta = [fmtTime(msg.created_at)];
    if (msg.pruned) meta.push("pruned");
    if (msg.prompt_tokens != null) meta.push(`prompt=${msg.prompt_tokens}`);
    if (msg.cached_tokens != null) meta.push(`cached=${msg.cached_tokens}`);
    if (msg.ttft_ms != null) meta.push(`ttft=${msg.ttft_ms}ms`);
    if (msg.tok_s != null) meta.push(`tok_s=${Number(msg.tok_s).toFixed(1)}`);
    lines.push(`## ${index + 1}. ${msg.role} (${meta.join(" · ")})`, "");
    lines.push("```text", msg.raw_content || "", "```", "");
    if (msg.reasoning) {
      lines.push("<details><summary>Reasoning</summary>", "", "```text", msg.reasoning, "```", "", "</details>", "");
    }
    if (Array.isArray(msg.folded_blocks) && msg.folded_blocks.length) {
      lines.push("**Folded blocks:**", "");
      for (const entry of msg.folded_blocks) {
        if (!entry || !entry.mem_id) continue;
        lines.push(
          `- \`${entry.mem_id}\` (${entry.kind || "block"}${entry.path ? ` \`${entry.path}\`` : ""}` +
            `${entry.reason ? `, reason=${entry.reason}` : ""}` +
            `${entry.saved_chars != null ? `, saved_chars=${entry.saved_chars}` : ""})`
        );
      }
      lines.push("");
    }
  });
  return lines.join("\n");
}

async function exportSession(format) {
  if (!state.selectedSession) {
    toast("Select a session first.", true);
    return;
  }
  const sessionId = state.selectedSession;
  const data = await api(`/v1/sessions/${encodeURIComponent(sessionId)}/messages?limit=1000`);
  const messages = data.messages || [];
  const session = state.sessions.find((item) => item.id === sessionId) || {
    id: sessionId,
    project: currentProject(),
  };
  const projectSlug = safeSlug(session.project || currentProject());
  const shortId = String(sessionId).slice(0, 8);
  if (format === "json") {
    const payload = {
      exported_at: new Date().toISOString(),
      project: session.project || currentProject(),
      session,
      messages,
    };
    downloadFile(
      `sfoltire-session-${projectSlug}-${shortId}.json`,
      JSON.stringify(payload, null, 2),
      "application/json;charset=utf-8"
    );
    toast("Exported session JSON.");
  } else {
    downloadFile(
      `sfoltire-session-${projectSlug}-${shortId}.md`,
      sessionToMarkdown(session, messages),
      "text/markdown;charset=utf-8"
    );
    toast("Exported session Markdown.");
  }
}

async function generateReport() {
  const button = $("#generate-report");
  button.disabled = true;
  button.textContent = "Generating…";
  try {
    const project = currentProject();
    const sessionParams = new URLSearchParams({ limit: "50" });
    if (project) sessionParams.set("project", project);
    const truthParams = new URLSearchParams({ limit: "200" });
    if (project) truthParams.set("project", project);

    const [health, projectsData, sessionsData, truthData] = await Promise.all([
      api("/health"),
      api("/v1/projects"),
      api("/v1/sessions?" + sessionParams.toString()),
      api("/v1/truth?" + truthParams.toString()),
    ]);

    const projects = projectsData.projects || [];
    const sessions = sessionsData.sessions || [];
    const facts = truthData.facts || [];
    const flags = health.active_flags || {};
    const totalPrompt = sessions.reduce((acc, s) => acc + Number(s.total_prompt_tokens || 0), 0);
    const totalCached = sessions.reduce((acc, s) => acc + Number(s.total_cached_tokens || 0), 0);
    const totalFolded = sessions.reduce((acc, s) => acc + Number(s.folded_count || 0), 0);
    const totalSavedChars = sessions.reduce((acc, s) => acc + Number(s.saved_chars || 0), 0);
    const overallKv = totalPrompt > 0 ? (100 * totalCached) / totalPrompt : 0;

    const lines = [
      `# sfoltire Gateway Report`,
      "",
      `- **Generated**: ${new Date().toISOString()}`,
      `- **Selected project**: \`${project || "(default)"}\``,
      `- **Gateway version**: ${health.version || "unknown"}`,
      `- **Upstream model**: \`${health.upstream_model || health.upstream?.model || "unreachable"}\``,
      `- **Embedder**: ${health.embedding?.ok ? "ok" : "unavailable"} (${health.embedding?.dim || "?"}d)`,
      "",
      "## Live DB & Memory Stats",
      "",
      `- **PostgreSQL**: ${health.db?.ok ? "ok" : "down"} (size: ${mb(health.db_size_bytes)})`,
      `- **Active project blocks**: ${num(health.memory?.blocks)}`,
      `- **Active project embeddings**: ${num(health.memory?.embeddings)} (${num(health.embedding_pending_blocks)} pending)`,
      `- **Active project code edges**: ${num(health.memory?.edges)}`,
      "",
      "| Project | Blocks | Embeddings | Code Edges | Truth Facts |",
      "| --- | ---: | ---: | ---: | ---: |",
      ...projects.map(
        (p) =>
          `| \`${p.project}\` | ${num(p.blocks)} | ${num(p.embeddings)} | ${num(p.edges)} | ${num(p.truth_facts)} |`
      ),
      "",
      "## Active Flags",
      "",
      `- **Loop Break**: ${Boolean(flags.loop_break)}`,
      `- **ReFold stride**: ${flags.refold_stride ?? "?"}`,
      `- **Pending max chars**: ${num(flags.pending_max_chars)}`,
      `- **Coordinated epoch**: ${Boolean(flags.coordinated_epoch)}`,
      `- **Query guard**: ${Boolean(flags.query_guard)} (graph: ${Boolean(flags.query_guard_graph)})`,
      `- **Length rescue**: ${Boolean(flags.length_rescue)}`,
      `- **Clean alias**: ${Boolean(flags.clean_alias)}`,
      `- **Watch roots**: ${(flags.watch_roots || []).map((r) => `${r.project} -> ${r.root}`).join(", ") || "none"}`,
      "",
      "## Recent Sessions & Token/Cache Savings",
      "",
      `- **Sessions counted**: ${sessions.length}`,
      `- **Total prompt tokens**: ${num(totalPrompt)}`,
      `- **Total cached tokens**: ${num(totalCached)} (${overallKv.toFixed(1)}%)`,
      `- **Total folded blocks**: ${num(totalFolded)}`,
      `- **Total saved chars**: ${num(totalSavedChars)}`,
      "",
    ];

    if (sessions.length) {
      lines.push(
        "| Updated | Model | Msgs | Prompt Tok | Cached Tok | KV % | Folded | Saved Chars | Avg tok/s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
      );
      for (const s of sessions) {
        lines.push(
          `| ${fmtTime(s.last_activity)} | \`${s.model}\` | ${num(s.message_count)} | ` +
            `${num(s.total_prompt_tokens)} | ${num(s.total_cached_tokens)} | ${pct(s.cache_hit_pct)} | ` +
            `${num(s.folded_count)} | ${num(s.saved_chars)} | ` +
            `${s.avg_tok_s == null ? "—" : Number(s.avg_tok_s).toFixed(1)} |`
        );
      }
      lines.push("");
    }

    lines.push("## Truth Ledger Entries", "");
    if (!facts.length) {
      lines.push("_No truth facts recorded for this project._", "");
    } else {
      const byStatus = {};
      for (const f of facts) {
        byStatus[f.truth_status] = (byStatus[f.truth_status] || 0) + 1;
      }
      lines.push(
        "Status counts: " +
          Object.entries(byStatus)
            .map(([k, v]) => `${k}=${v}`)
            .join(", "),
        "",
        "| ID | Status | Subject | Predicate | Value | Evidence | Created |",
        "| ---: | --- | --- | --- | --- | --- | --- |"
      );
      for (const f of facts) {
        const val = short(valueText(f.value_json).replace(/\|/g, "\\|").replace(/\n/g, " "), 90);
        const ev = short((f.evidence_ref || f.evidence_type || "—").replace(/\|/g, "\\|"), 50);
        lines.push(
          `| ${f.id} | ${f.truth_status} | \`${f.subject}\` | \`${f.predicate}\` | ${val} | ${ev} | ${fmtTime(f.created_at)} |`
        );
      }
      lines.push("");
    }

    const stamp = new Date().toISOString().slice(0, 10);
    downloadFile(
      `sfoltire-report-${safeSlug(project)}-${stamp}.md`,
      lines.join("\n"),
      "text/markdown;charset=utf-8"
    );
    toast("Generated Markdown report.");
  } catch (error) {
    report(error);
  } finally {
    button.disabled = false;
    button.textContent = "Generate Report";
  }
}

async function copyText(text, okMessage) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const area = h("textarea", { value: text });
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.append(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    toast(okMessage || "Copied to clipboard.");
  } catch (error) {
    report(error);
  }
}

async function deleteBlock(memId, closeModalAfter) {
  const ok = window.confirm(
    `Delete memory block ${memId}?\n\n` +
      "Watched 'read' file blocks will re-index on the next file edit or Re-index Project; folded chat blocks are permanently deleted."
  );
  if (!ok) return;
  await api(`/v1/blocks/${encodeURIComponent(memId)}`, { method: "DELETE" });
  if (closeModalAfter) $("#modal-root").replaceChildren();
  toast(`Deleted ${memId}.`);
  await Promise.all([refreshBlocks(), refreshStatus()]);
}

function renderBlocks() {
  const host = $("#blocks-table");
  if (unchanged("blocks", state.blocks)) return;
  if (!state.blocks.length) {
    host.replaceChildren(h("div", { class: "empty" }, "No blocks for this project."));
    return;
  }
  const rows = state.blocks.map((block) => {
    const where = block.symbol ? `${block.path} :: ${block.symbol}` : block.path;
    const summaryPreview = short((block.folded_summary || "").replace(/\s+/g, " ").trim(), 280);
    const tip = [
      `${block.mem_id} (${block.source_kind})`,
      `lines ${block.line_start}-${block.line_end} · ${num(block.char_len)} chars`,
      summaryPreview || "(no summary)",
    ].join("\n");
    const row = h(
      "tr",
      { class: "clickable", title: tip },
      cell(block.source_kind, "mono"),
      cell(short(where, 80), "mono"),
      cell(`${block.line_start}-${block.line_end}`, "num"),
      cell(num(block.char_len), "num"),
      cell(block.has_embedding ? "yes" : "no", "num"),
      cell(Number(block.priority).toFixed(2), "num"),
      cell(fmtTime(block.created_at)),
      h(
        "td",
        { class: "num" },
        h(
          "button",
          {
            class: "icon danger",
            title: "Delete block (watched 'read' file blocks re-index on next edit/re-index; folded chat blocks are permanently deleted)",
            "aria-label": "Delete block",
            onclick: (event) => {
              event.stopPropagation();
              deleteBlock(block.mem_id, false).catch(report);
            },
          },
          "×"
        )
      )
    );
    row.addEventListener("click", () => {
      openMemory(block.mem_id).catch(report);
    });
    return row;
  });
  host.replaceChildren(
    table(["kind", "path / symbol", "lines", "chars", "emb", "prio", "created", ""], rows, "No blocks.")
  );
}

async function refreshBlocks() {
  const params = new URLSearchParams({ project: currentProject(), limit: "50" });
  const kind = $("#block-kind").value;
  if (kind) params.set("kind", kind);
  const data = await api("/v1/blocks?" + params.toString());
  state.blocks = data.blocks || [];
  renderBlocks();
}

function metaList(entries) {
  return h(
    "div",
    { class: "meta" },
    ...entries
      .filter(([, value]) => value !== null && value !== undefined)
      .map(([label, value]) => h("div", {}, h("b", {}, label + ": "), String(value)))
  );
}

async function openMemory(memId) {
  const block = await api("/v1/memory/" + encodeURIComponent(memId));
  const raw = block.raw_content || "";
  const actions = h(
    "div",
    { class: "modal-actions" },
    h(
      "button",
      {
        type: "button",
        title: "Copy the full stored raw_content of this block to the clipboard",
        onclick: () => copyText(raw, "Copied raw_content to clipboard."),
      },
      "Copy raw_content"
    ),
    h(
      "button",
      {
        type: "button",
        title: "Copy the content-addressed mem_id to the clipboard",
        onclick: () => copyText(memId, "Copied mem_id to clipboard."),
      },
      "Copy mem_id"
    ),
    h(
      "button",
      {
        type: "button",
        class: "danger",
        title: "Delete this block via DELETE /v1/blocks/{mem_id}. Note: watched 'read' file blocks re-index on next edit/re-index, while folded chat blocks are permanently deleted.",
        onclick: () => deleteBlock(memId, true).catch(report),
      },
      "Delete block"
    )
  );
  const body = h(
    "div",
    {},
    metaList([
      ["project", block.project],
      ["kind", block.source_kind],
      ["path", block.path],
      ["symbol", block.symbol],
      ["lines", `${block.line_start}-${block.line_end}`],
      ["chars", num(raw.length)],
      ["priority", Number(block.priority).toFixed(3)],
      ["created", fmtTime(block.created_at)],
      ["sha256", Array.isArray(block.content_sha256) ? "(binary)" : block.content_sha256],
    ]),
    actions,
    h("h3", {}, "folded_summary"),
    h("pre", { class: "content" }, block.folded_summary || ""),
    h("h3", {}, "raw_content"),
    h("pre", { class: "content" }, raw)
  );
  openModal(memId, body);
}

function watchRootFor(project) {
  const roots = state.health?.active_flags?.watch_roots || [];
  const match = roots.find((root) => root.project === project) || roots[0];
  return match ? match.root : null;
}

async function reindexProject() {
  const project = currentProject();
  const root = watchRootFor(project);
  if (!root) {
    toast(`No watch root registered for project ${project}. Start the gateway with --watch DIR:${project}.`, true);
    return;
  }
  const button = $("#reindex-project");
  button.disabled = true;
  button.textContent = "Indexing…";
  try {
    const reportData = await api("/v1/index", {
      method: "POST",
      body: JSON.stringify({ root, project, embed: true, prune: false }),
    });
    openModal(
      `Re-index ${project}`,
      h(
        "div",
        {},
        metaList([
          ["root", root],
          ["files", num(reportData.files)],
          ["symbols", num(reportData.symbols)],
          ["blocks", num(reportData.blocks)],
          ["edges", num(reportData.edges)],
          ["embedded", num(reportData.embedded)],
          ["skipped", num(reportData.skipped)],
          ["bytes", num(reportData.bytes)],
          ["elapsed", ms(reportData.elapsed_ms)],
        ])
      )
    );
    await refreshBlocks();
    await refreshStatus();
  } catch (error) {
    report(error);
  } finally {
    button.disabled = false;
    button.textContent = "Re-index Project";
  }
}

// ── search ─────────────────────────────────────────────────────────────────

function signalRows(hit, maxima) {
  const host = h("div", { class: "signals" });
  for (const key of ["fts", "trgm", "vector", "ppr"]) {
    const value = hit.signals ? hit.signals[key] : null;
    const max = maxima[key] || 0;
    const ratio = value !== null && value !== undefined && max > 0 ? Math.min(1, value / max) : 0;
    host.append(
      h(
        "div",
        { class: "signal" },
        h("span", {}, key),
        h("div", { class: "bar" }, h("i", { style: `width:${(ratio * 100).toFixed(1)}%` })),
        h(
          "span",
          { class: "val" },
          value === null || value === undefined ? "—" : Number(value).toFixed(4)
        )
      )
    );
  }
  return host;
}

function renderHits(hits, quiet) {
  const host = $("#search-results");
  if (quiet && unchanged("hits", hits)) return;
  host.replaceChildren();
  if (!hits.length) {
    host.append(h("div", { class: "panel empty" }, "No hits."));
    return;
  }

  const maxima = { fts: 0, trgm: 0, vector: 0, ppr: 0 };
  for (const hit of hits) {
    for (const key of Object.keys(maxima)) {
      const value = hit.signals ? hit.signals[key] : 0;
      if (typeof value === "number" && value > maxima[key]) maxima[key] = value;
    }
  }

  for (const hit of hits) {
    const where = hit.symbol ? `${hit.path} :: ${hit.symbol}` : hit.path;
    const card = h(
      "article",
      { class: "hit" },
      h(
        "div",
        { class: "hit-head" },
        h("span", { class: "score" }, `RRF ${Number(hit.score).toFixed(4)}`),
        badge(hit.source_kind, hit.source_kind, `Memory source kind: ${hit.source_kind}`),
        h("span", { class: "where" }, where),
        h("span", { class: "muted" }, `lines ${hit.line_start}-${hit.line_end}`)
      ),
      h("pre", { class: "content excerpt" }, hit.excerpt || ""),
      signalRows(hit, maxima),
      h(
        "div",
        { class: "row" },
        h(
          "button",
          {
            title: `Open the full stored block ${hit.mem_id}`,
            onclick: () => openMemory(hit.mem_id).catch(report),
          },
          "Show full block"
        ),
        h("span", { class: "mono muted" }, hit.mem_id)
      )
    );
    host.append(card);
  }
}

async function executeSearch(payload, quiet) {
  const host = $("#search-results");
  if (!quiet) host.replaceChildren(h("div", { class: "panel muted" }, "Searching…"));
  const data = await api("/v1/search", { method: "POST", body: JSON.stringify(payload) });
  state.lastSearch = payload;
  state.lastSearchAt = Date.now();
  state.searchActive = true;
  renderHits(data.hits || [], quiet);
  return data;
}

async function runSearch(event) {
  event.preventDefault();
  const query = $("#search-query").value.trim();
  if (!query) return;
  const kinds = $("#search-kinds")
    .value.split(",")
    .map((value) => value.trim())
    .filter(Boolean);
  const payload = {
    query,
    project: $("#search-project").value.trim() || currentProject(),
    top_k: Number($("#search-top-k").value) || 10,
    include_ppr: $("#search-ppr").checked,
  };
  if (kinds.length) payload.source_kinds = kinds;
  const prefix = $("#search-prefix").value.trim();
  if (prefix) payload.path_prefix = prefix;

  const host = $("#search-results");
  try {
    await executeSearch(payload, false);
  } catch (error) {
    host.replaceChildren(h("div", { class: "panel empty" }, error.message));
  }
}

// ── truth ledger ───────────────────────────────────────────────────────────

function valueText(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function renderTruth() {
  const host = $("#truth-table");
  if (unchanged("truth", state.facts)) return;
  if (!state.facts.length) {
    host.replaceChildren(h("div", { class: "empty" }, "No facts for this filter."));
    return;
  }
  const rows = state.facts.map((fact) => {
    const paths = Array.isArray(fact.depends_on_paths) ? fact.depends_on_paths.join(", ") : "—";
    return h(
      "tr",
      {},
      h("td", {}, h("span", { class: "status-chip " + fact.truth_status }, fact.truth_status)),
      cell(short(fact.subject, 70), "mono"),
      cell(fact.predicate, "mono"),
      cell(short(valueText(fact.value_json), 120), "mono"),
      cell(short(paths, 90), "mono"),
      cell(short(fact.evidence_ref || fact.evidence_type || "—", 80), "mono"),
      cell(fmtTime(fact.created_at))
    );
  });
  host.replaceChildren(
    table(["status", "subject", "predicate", "value", "depends_on_paths", "evidence", "created"], rows, "No facts.")
  );
}

async function refreshTruth() {
  const params = new URLSearchParams({ limit: $("#truth-limit").value || "100" });
  if (currentProject()) params.set("project", currentProject());
  const subject = $("#truth-subject").value.trim();
  if (subject) params.set("subject", subject);
  const status = $("#truth-status").value;
  if (status) params.set("status", status);
  const data = await api("/v1/truth?" + params.toString());
  state.facts = data.facts || [];
  renderTruth();
}

async function submitFact(event) {
  event.preventDefault();
  let value;
  try {
    value = JSON.parse($("#report-value").value);
  } catch {
    toast("value must be valid JSON", true);
    return;
  }
  const paths = $("#report-paths")
    .value.split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
  const payload = {
    project: currentProject(),
    subject: $("#report-subject").value.trim(),
    predicate: $("#report-predicate").value.trim(),
    value,
    truth_status: $("#report-status").value,
    depends_on_paths: paths,
    evidence_type: $("#report-evidence-type").value.trim() || "manual",
    evidence_ref: $("#report-evidence-ref").value.trim(),
  };
  try {
    const fact = await api("/v1/truth", { method: "POST", body: JSON.stringify(payload) });
    toast(`Fact #${fact.id} stored as ${fact.truth_status}`);
    await refreshTruth();
  } catch (error) {
    report(error);
  }
}

// ── live diagnostics ───────────────────────────────────────────────────────

function diagnosticsView(data) {
  const postgres = data.postgres || {};
  const harrier = data.harrier || {};
  const tabby = data.tabby || {};
  const search = data.search || {};

  const rows = [
    h(
      "tr",
      {},
      h("td", {}, "PostgreSQL 17"),
      h("td", { class: postgres.ok ? "ok-text" : "bad-text" }, postgres.ok ? "ok" : "fail"),
      cell(
        postgres.ok
          ? `v${postgres.version} · pgvector ${postgres.pgvector || "?"} · HNSW ${ms(postgres.hnsw_ms)} (${num(postgres.hnsw_rows)} rows)`
          : postgres.error || "unreachable"
      )
    ),
    h(
      "tr",
      {},
      h("td", {}, "Harrier :8082"),
      h("td", { class: harrier.ok ? "ok-text" : "bad-text" }, harrier.ok ? "ok" : "fail"),
      cell(
        harrier.ok
          ? `${ms(harrier.latency_ms)} · ${num(harrier.dim)} dims · L2 ${Number(harrier.l2_norm).toFixed(4)}`
          : harrier.error || "disabled"
      )
    ),
    h(
      "tr",
      {},
      h("td", {}, "TabbyAPI :8080"),
      h("td", { class: tabby.ok ? "ok-text" : "bad-text" }, tabby.ok ? "ok" : "fail"),
      cell(tabby.ok ? `${ms(tabby.latency_ms)} · ${tabby.model}` : tabby.error || "unreachable")
    ),
    h(
      "tr",
      {},
      h("td", {}, "Hybrid search"),
      h("td", { class: search.ok ? "ok-text" : "bad-text" }, search.ok ? "ok" : "fail"),
      cell(
        search.ok
          ? `${ms(search.total_ms)} total · query ${ms(search.query_embed_ms)} · fts ${ms(search.fts_ms)} · trgm ${ms(search.trgm_ms)} · vector ${ms(search.vector_ms)} · ppr ${ms(search.ppr_ms)} · ${num(search.hits)} hits`
          : search.error || "failed"
      )
    ),
  ];

  return h(
    "div",
    {},
    h("p", { class: data.ok ? "ok-text" : "bad-text" }, `status: ${data.status}`),
    h("div", { class: "table-wrap" }, h("table", { class: "diag-table" }, h("tbody", {}, ...rows)))
  );
}

async function runDiagnostics() {
  const button = $("#run-diagnostics");
  button.disabled = true;
  button.textContent = "Checking…";
  try {
    const data = await api("/v1/diagnostics", { method: "POST" });
    openModal("Live self-check", diagnosticsView(data));
  } catch (error) {
    report(error);
  } finally {
    button.disabled = false;
    button.textContent = "Run Live Self-Check";
  }
}

// ── modal + theme + tabs ───────────────────────────────────────────────────

function openModal(title, body) {
  const root = $("#modal-root");
  const close = () => {
    root.replaceChildren();
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (event) => {
    if (event.key === "Escape") close();
  };
  const overlay = h(
    "div",
    { class: "overlay" },
    h(
      "div",
      { class: "modal", role: "dialog", "aria-modal": "true" },
      h(
        "div",
        { class: "modal-head" },
        h("h2", { text: title }),
        h("button", { onclick: close, "aria-label": "Close", title: "Close this dialog (Esc)" }, "×")
      ),
      h("div", { class: "modal-body" }, body)
    )
  );
  overlay.addEventListener("click", (event) => {
    if (event.target === overlay) close();
  });
  root.replaceChildren(overlay);
  document.addEventListener("keydown", onKey);
}

function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("sfoltire.theme", theme);
}

async function refreshVisible() {
  if (document.hidden) return;
  await background(async () => {
    // Health failure is the backoff signal, so it is awaited; the panel
    // refreshes are independent and may fail without stopping the loop.
    await refreshStatus();
    const active = document.querySelector(".tab.active");
    const id = active ? active.id : "";
    const jobs = [];
    if (id === "tab-sessions") {
      jobs.push(refreshSessions(), refreshBlocks());
      if (state.selectedSession) jobs.push(loadMessages(state.selectedSession, true));
    } else if (id === "tab-truth") {
      jobs.push(refreshTruth());
    } else if (
      id === "tab-search" &&
      state.searchActive &&
      state.lastSearch &&
      Date.now() - state.lastSearchAt >= REFRESH_MS.searchStale
    ) {
      // Embedding + four DB legs are not free: don't re-run a search that is
      // still fresh, and never re-run it from a hidden tab.
      jobs.push(executeSearch(state.lastSearch, true));
    }
    await Promise.allSettled(jobs);
  });
}

function scheduleRefresh(delay) {
  if (refreshTimer !== null) window.clearTimeout(refreshTimer);
  refreshTimer = null;
  if (!state.auto) return;
  refreshTimer = window.setTimeout(() => {
    tick().catch(() => {});
  }, Math.max(0, delay));
}

async function tick() {
  if (!state.auto) return;
  if (document.hidden) {
    scheduleRefresh(REFRESH_MS.base);
    return;
  }
  if (refreshing) {
    scheduleRefresh(2000);
    return;
  }
  refreshing = true;
  try {
    await refreshVisible();
    state.failures = 0;
    scheduleRefresh(REFRESH_MS.base);
  } catch {
    state.failures = Math.min(state.failures + 1, 4);
    scheduleRefresh(
      Math.min(REFRESH_MS.max, REFRESH_MS.base * 2 ** state.failures)
    );
  } finally {
    refreshing = false;
  }
}

function startAutoRefresh() {
  scheduleRefresh(500);
}

function stopAutoRefresh() {
  if (refreshTimer !== null) window.clearTimeout(refreshTimer);
  refreshTimer = null;
}

function wire() {
  applyTheme(state.theme);
  $("#auto-refresh").checked = state.auto;

  $("#toggle-theme").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && state.auto) scheduleRefresh(0);
  });

  $("#auto-refresh").addEventListener("change", (event) => {
    state.auto = event.target.checked;
    localStorage.setItem("sfoltire.auto", state.auto ? "1" : "0");
    if (state.auto) startAutoRefresh();
    else stopAutoRefresh();
  });

  $("#project-select").addEventListener("change", (event) => {
    state.project = event.target.value;
    state.selectedSession = "";
    state.messages = [];
    state.sigs = {};
    localStorage.setItem("sfoltire.project", state.project);
    $("#search-project").value = state.project;
    renderMessages();
    refreshSessions().catch(report);
    refreshBlocks().catch(report);
    refreshTruth().catch(report);
  });

  $$("#tabs button").forEach((button) => {
    button.addEventListener("click", () => {
      $$("#tabs button").forEach((other) => other.classList.toggle("active", other === button));
      $$(".tab").forEach((tab) =>
        tab.classList.toggle("active", tab.id === "tab-" + button.dataset.tab)
      );
      if (button.dataset.tab === "sessions") {
        refreshSessions().catch(report);
        refreshBlocks().catch(report);
      } else if (button.dataset.tab === "truth") {
        refreshTruth().catch(report);
      } else if (
        button.dataset.tab === "search" &&
        state.searchActive &&
        state.lastSearch &&
        Date.now() - state.lastSearchAt >= REFRESH_MS.searchStale
      ) {
        executeSearch(state.lastSearch, true).catch(report);
      }
    });
  });

  $("#refresh-sessions").addEventListener("click", () => refreshSessions().catch(report));
  $("#clear-sessions").addEventListener("click", () => clearSessions().catch(report));
  $("#export-session-json").addEventListener("click", () => exportSession("json").catch(report));
  $("#export-session-md").addEventListener("click", () => exportSession("md").catch(report));
  $$("#msg-role-chips button").forEach((button) => {
    button.addEventListener("click", () => {
      state.msgRoleFilter = button.dataset.role || "";
      $$("#msg-role-chips button").forEach((other) =>
        other.classList.toggle("active", other === button)
      );
      renderMessages();
    });
  });
  $("#msg-only-pruned").addEventListener("change", (event) => {
    state.msgOnlyPruned = event.target.checked;
    renderMessages();
  });
  $("#msg-search").addEventListener("input", (event) => {
    state.msgQuery = event.target.value;
    renderMessages();
  });
  $("#refresh-blocks").addEventListener("click", () => refreshBlocks().catch(report));
  $("#block-kind").addEventListener("change", () => refreshBlocks().catch(report));
  $("#reindex-project").addEventListener("click", () => reindexProject());
  $("#run-diagnostics").addEventListener("click", () => runDiagnostics());
  $("#generate-report").addEventListener("click", () => generateReport());

  $("#search-form").addEventListener("submit", runSearch);
  $("#truth-filter").addEventListener("submit", (event) => {
    event.preventDefault();
    refreshTruth().catch(report);
  });
  $("#refresh-truth").addEventListener("click", () => refreshTruth().catch(report));
  $("#report-form").addEventListener("submit", submitFact);
}

function boot() {
  wire();
  refreshStatus()
    .then(() => {
      $("#search-project").value = currentProject();
      return Promise.all([refreshSessions(), refreshBlocks()]);
    })
    .catch(report)
    .finally(() => {
      if (state.auto) startAutoRefresh();
    });
}

boot();
