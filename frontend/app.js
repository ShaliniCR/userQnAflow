/* ResearchOS chat UI: plain JavaScript, no build step. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const state = { conversationId: null, reasons: [], busy: false };

  const els = {
    messages: $("#messages"), empty: $("#emptyState"), form: $("#askForm"), input: $("#question"),
    send: $("#sendBtn"), count: $("#charCount"), list: $("#convList"), title: $("#chatTitle"),
    subtitle: $("#chatSubtitle"), health: $("#health"), chatView: $("#chatView"), dashView: $("#dashboardView"),
    dashBody: $("#dashBody"), memToggle: $("#toggleMemory"), tooltip: $("#tooltip"),
  };

  // ---------- helpers ----------
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n) => (n >= 10000 ? (n / 1000).toFixed(1).replace(/\.0$/, "") + "K" : Number(n || 0).toLocaleString());
  const pct = (x) => (x == null ? "—" : Math.round(x * 100) + "%");
  const when = (iso) => { if (!iso) return ""; const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleString(); };
  const plain = (md) => String(md ?? "").replace(/\*\*|__|`/g, "").replace(/^\s*[-*•]\s+/gm, "").replace(/\s+/g, " ").trim();

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const detail = data && data.detail;
      const msg = typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : `Request failed (${res.status})`;
      throw Object.assign(new Error(msg), { status: res.status });
    }
    return data;
  }

  // Minimal, safe Markdown: escape first, then bold/italic, lists, paragraphs, citation chips.
  function renderMarkdown(text, nSources) {
    const lines = esc(text).split(/\r?\n/);
    let html = "", list = null, para = [];
    const inline = (s) => s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])_(.+?)_(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
      .replace(/(^|[\s(])\*(?!\s)(.+?)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[(\d+(?:\s*[,–-]\s*\d+)*)\]/g, (m, g) => g.split(/\s*,\s*/).map((part) => {
        const [a, b] = part.split(/\s*[–-]\s*/).map(Number);
        const nums = b ? Array.from({ length: Math.max(0, b - a + 1) }, (_, i) => a + i) : [a];
        return nums.filter((n) => n >= 1 && n <= nSources).map((n) => `<button type="button" class="cite" data-n="${n}" aria-label="Source ${n}">${n}</button>`).join("");
      }).join(""));
    const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
    const flushList = () => { if (list) { html += `<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`; list = null; } };
    for (const raw of lines) {
      const line = raw.trim();
      const ul = line.match(/^[-*•]\s+(.*)$/), ol = line.match(/^\d+[.)]\s+(.*)$/);
      if (ul || ol) {
        flushPara();
        const tag = ul ? "ul" : "ol";
        if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
        list.items.push((ul || ol)[1]);
      } else if (!line) { flushPara(); flushList(); }
      else if (/^#{1,6}\s+/.test(line)) { flushPara(); flushList(); html += `<p><strong>${inline(line.replace(/^#{1,6}\s+/, ""))}</strong></p>`; }
      else { flushList(); para.push(line); }
    }
    flushPara(); flushList();
    return html;
  }

  // ---------- health & conversation list ----------
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      const vs = h.vector_search === "atlas" ? "Atlas Vector Search" : "in-app cosine search";
      els.health.innerHTML = `<div><span class="dot ${h.mongo ? "" : "bad"}"></span>${h.mongo ? "MongoDB connected" : "MongoDB unavailable"}</div>` +
        (h.mongo ? `<div>${fmt(h.publications)} publication chunks · ${esc(vs)}</div>` : "") +
        `<div>${esc(h.embedding_model)}</div>`;
    } catch { els.health.innerHTML = `<span class="dot bad"></span>API unavailable`; }
  }

  async function loadConversations() {
    let items = [];
    try { items = await api("/api/conversations"); } catch { /* keep empty */ }
    els.list.innerHTML = items.length ? "" : `<li class="muted small" style="padding:6px 4px">No conversations yet.</li>`;
    for (const c of items) {
      const li = document.createElement("li");
      li.className = "conv-item" + (c.id === state.conversationId ? " active" : "");
      li.innerHTML = `<button type="button" class="open" title="${esc(c.title)}">${esc(c.title || "Untitled")}</button>` +
        `<button type="button" class="del" aria-label="Delete conversation" title="Delete">✕</button>`;
      $(".open", li).addEventListener("click", () => openConversation(c.id));
      const del = $(".del", li);
      del.addEventListener("click", async () => {
        if (del.dataset.armed !== "1") { del.dataset.armed = "1"; del.textContent = "Delete?"; setTimeout(() => { del.dataset.armed = ""; del.textContent = "✕"; }, 3000); return; }
        await api(`/api/conversations/${c.id}`, { method: "DELETE" }).catch(() => {});
        if (state.conversationId === c.id) newConversation();
        loadConversations();
      });
      els.list.appendChild(li);
    }
  }

  // ---------- chat ----------
  function newConversation() {
    state.conversationId = null;
    els.messages.innerHTML = "";
    els.messages.appendChild(els.empty);
    els.empty.hidden = false;
    els.title.textContent = "New conversation";
    els.subtitle.textContent = "Ask a research question. Answers come from the publication library, with citations.";
    renderMemory(null);
    loadConversations();
    showView("chat");
    els.input.focus();
  }

  async function openConversation(id) {
    showView("chat");
    try {
      const conv = await api(`/api/conversations/${id}`);
      state.conversationId = id;
      els.messages.innerHTML = "";
      els.empty.hidden = true;
      els.title.textContent = conv.title || "Conversation";
      els.subtitle.textContent = `Started ${when(conv.created_at)}`;
      for (const m of conv.messages) {
        if (m.role === "user") addUser(m.content);
        else addAssistant(m);
      }
      renderMemory(conv);
      loadConversations();
      scrollDown();
    } catch (e) {
      newConversation();
    }
  }

  function scrollDown() { els.messages.scrollTop = els.messages.scrollHeight; }

  function addUser(text) {
    els.empty.hidden = true;
    const div = document.createElement("div");
    div.className = "msg user";
    div.innerHTML = `<div class="bubble">${esc(text)}</div>`;
    els.messages.appendChild(div);
    return div;
  }

  function addTyping() {
    const div = document.createElement("div");
    div.className = "msg assistant pending";
    div.innerHTML = `<div class="card"><span class="typing" id="typingText"><span class="dotty"></span><span class="dotty"></span><span class="dotty"></span>&nbsp;Planning the search…</span></div>`;
    els.messages.appendChild(div);
    const labels = ["Planning the search…", "Embedding the question…", "Searching publications…", "Reranking the top chunks…", "Writing the answer…"];
    let i = 0;
    const timer = setInterval(() => { i = Math.min(i + 1, labels.length - 1); const t = $("#typingText", div); if (t) t.lastChild.textContent = " " + labels[i]; }, 1600);
    div._stop = () => clearInterval(timer);
    return div;
  }

  const STEP_DETAIL = {
    conversation: (d) => `Conversation ID <code>${esc(d.conversation_id)}</code>`,
    memory: (d) => `${d.recent_turns} recent turn(s)${d.has_summary ? " + summary snapshot" : ""}${d.active_topic ? ` · topic: ${esc(d.active_topic)}` : ""}`,
    planner: (d) => [
      `Intent <code>${esc(d.intent)}</code> (${d.source === "rule" ? "rule, no model call" : esc(d.model || "")})`,
      d.intent === "research" ? `Complexity <code>${esc(d.complexity)}</code>${d.is_follow_up ? " · follow-up" : ""}${d.topic_shift ? " · <strong>topic shift</strong>" : ""}` : "",
      d.standalone_question ? `Standalone question: “${esc(d.standalone_question)}”` : "",
      d.hyde_passage ? `HyDE passage: “${esc(d.hyde_passage)}”` : "",
    ].filter(Boolean).join("<br>"),
    context: (d) => `${d.tokens} of ${d.budget} memory tokens · ${d.turns_included}/${d.turns_available} recent turns${d.summary_used ? " + summary" : ""}`,
    embedding: (d) => `${d.dimensions}-dimensional vector${d.hyde_used ? " (question + HyDE passage)" : ""}`,
    vector_search: (d) => `${d.method === "atlas_vector_search" ? "Atlas $vectorSearch" : "In-app cosine"} · ` + (d.results || []).map((r) => `${esc(r.title.split(":")[0])} p.${r.page} (${r.score.toFixed(2)})`).slice(0, 10).join(", "),
    rerank: (d) => `${d.method === "voyage" ? `Voyage ${esc(d.model)}${d.tokens ? ` (${fmt(d.tokens)} tokens)` : ""} · relevance scores` : d.fallback_reason ? `Heuristic (Voyage unavailable: ${esc(d.fallback_reason)})` : "Heuristic: similarity + keywords + MMR"} · gate: similarity ≥ ${d.min_similarity} · ` + ((d.results || []).map((r) => `${esc(r.title.split(":")[0])} p.${r.page} (${r.score.toFixed(2)})`).join(", ") || "none passed"),
    answer: (d) => `${esc(d.model)}${d.routed_for ? ` (routed: ${esc(d.routed_for)})` : ""} · ${fmt(d.usage?.input_tokens)} in / ${fmt(d.usage?.output_tokens)} out tokens${d.cited ? ` · cited [${d.cited.join(", ")}]` : ""}`,
    skip: (d) => (d.intent ? `Intent <code>${esc(d.intent)}</code>` : ""),
    error: (d) => esc(d.message || ""),
  };

  function traceHtml(steps) {
    if (!steps || !steps.length) return "";
    const total = steps[steps.length - 1].ms;
    return `<details class="trace"><summary>How this answer was built · ${steps.length} steps · ${(total / 1000).toFixed(1)} s</summary><ol class="steps">` +
      steps.map((s) => {
        const d = STEP_DETAIL[s.step] ? STEP_DETAIL[s.step](s.detail || {}) : "";
        return `<li><span class="${s.status === "error" ? "err" : "ok"}">${s.status === "error" ? "!" : "✓"}</span><div>${esc(s.label)}${d ? `<div class="d">${d}</div>` : ""}</div><span class="ms">${s.ms} ms</span></li>`;
      }).join("") + "</ol></details>";
  }

  function sourcesHtml(sources) {
    if (!sources || !sources.length) return "";
    const cited = sources.filter((s) => s.cited), rest = sources.filter((s) => !s.cited);
    const shown = cited.length ? cited : sources;
    const hidden = cited.length ? rest : [];
    return `<div class="sources"><h4>Sources (${cited.length} cited of top ${sources.length})</h4>` +
      shown.map(sourceHtml).join("") +
      (hidden.length ? `<details class="more-sources"><summary>${hidden.length} more retrieved source${hidden.length > 1 ? "s" : ""} (not cited)</summary>${hidden.map(sourceHtml).join("")}</details>` : "") +
      "</div>";
  }

  function sourceHtml(s) {
    const meta = [
      s.journal ? esc(s.journal) : "", s.year ? esc(s.year) : "",
      s.doi ? `DOI <a href="https://doi.org/${encodeURI(s.doi)}" target="_blank" rel="noopener">${esc(s.doi)}</a>` : "",
      s.pmid ? `PMID <a href="https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(s.pmid)}/" target="_blank" rel="noopener">${esc(s.pmid)}</a>` : "",
      s.page != null ? `page ${esc(s.page)}` : "", `similarity ${Number(s.similarity).toFixed(2)}`,
      s.rerank_score != null ? `rerank ${Number(s.rerank_score).toFixed(2)}` : "",
    ].filter(Boolean).join(" · ");
    return `<div class="source ${s.cited ? "" : "uncited"}" data-source="${s.n}"><span class="n">${s.n}</span><div><div class="t">${esc(s.title)}</div><div class="m">${meta}</div><div class="s">${esc(s.snippet)}</div></div></div>`;
  }

  function badgesHtml(meta) {
    if (!meta) return "";
    const b = [];
    if (meta.intent && meta.intent !== "research") b.push(`<span class="badge">${esc(meta.intent.replace("_", " "))}</span>`);
    if (meta.is_follow_up) b.push(`<span class="badge accent">follow-up</span>`);
    if (meta.topic_shift) b.push(`<span class="badge accent">new topic</span>`);
    if (meta.hyde_used) b.push(`<span class="badge">HyDE</span>`);
    if (meta.reranker === "voyage") b.push(`<span class="badge">Voyage rerank</span>`);
    if (meta.models?.answer) b.push(`<span class="badge">${esc(meta.models.answer)}</span>`);
    const u = meta.usage || {};
    if (u.input_tokens || u.output_tokens) b.push(`<span class="badge">${fmt(u.input_tokens)} in · ${fmt(u.output_tokens)} out tokens</span>`);
    if (meta.latency_ms != null) b.push(`<span class="badge">${(meta.latency_ms / 1000).toFixed(1)} s</span>`);
    return b.length ? `<div class="badges">${b.join("")}</div>` : "";
  }

  function addAssistant(msg, trace) {
    const meta = msg.meta || {};
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.dataset.messageId = msg.id;
    const n = (msg.sources || []).length;
    const body = meta.error ? `<div class="notice">${esc(msg.content)}</div>` : `<div class="answer">${renderMarkdown(msg.content, n)}</div>`;
    div.innerHTML = `<div class="card">${body}${sourcesHtml(msg.sources)}${badgesHtml(meta)}${traceHtml(trace || meta.trace)}` +
      (meta.error ? "" : `<div class="actions"><button type="button" class="icon-btn" data-rate="up" aria-label="Helpful">👍 Helpful</button><button type="button" class="icon-btn" data-rate="down" aria-label="Not helpful">👎 Not helpful</button><span class="fb-thanks"></span></div><div class="fb-slot"></div>`) + `</div>`;
    div.addEventListener("click", (e) => {
      const cite = e.target.closest(".cite");
      if (cite) { const src = div.querySelector(`[data-source="${cite.dataset.n}"]`); if (src) { src.scrollIntoView({ behavior: "smooth", block: "nearest" }); src.classList.add("flash"); setTimeout(() => src.classList.remove("flash"), 1400); } }
      const rate = e.target.closest("[data-rate]");
      if (rate) onRate(div, msg, rate.dataset.rate);
    });
    els.messages.appendChild(div);
    if (msg.feedback) markRated(div, msg.feedback.rating, msg.feedback.rating === "down" ? "Feedback recorded. Thank you." : "Thanks for the feedback.");
    return div;
  }

  function markRated(div, rating, text) {
    div.querySelectorAll("[data-rate]").forEach((b) => b.classList.remove("on-up", "on-down"));
    const b = div.querySelector(`[data-rate="${rating}"]`);
    if (b) b.classList.add(rating === "up" ? "on-up" : "on-down");
    const t = div.querySelector(".fb-thanks");
    if (t) t.textContent = text || "";
  }

  async function sendFeedback(div, msg, rating, reasons = [], comment = "") {
    await api("/api/feedback", { method: "POST", body: JSON.stringify({ conversation_id: state.conversationId, message_id: msg.id, rating, reasons, comment }) });
  }

  async function onRate(div, msg, rating) {
    const slot = div.querySelector(".fb-slot");
    if (rating === "up") {
      slot.innerHTML = "";
      try { await sendFeedback(div, msg, "up"); markRated(div, "up", "Thanks for the feedback."); }
      catch (e) { markRated(div, "", e.message); }
      return;
    }
    // Thumbs down: collect what went wrong before saving.
    markRated(div, "down", "");
    const reasons = state.reasons.length ? state.reasons : [{ key: "other", label: "Other" }];
    slot.innerHTML = `<form class="fb-form"><div class="q">What went wrong? Pick all that apply.</div><div class="reasons">` +
      reasons.map((r) => `<button type="button" class="reason" data-key="${esc(r.key)}" aria-pressed="false">${esc(r.label)}</button>`).join("") +
      `</div><textarea maxlength="2000" placeholder="Optional: tell us more (what was wrong or missing?)" aria-label="Feedback comment"></textarea>` +
      `<div class="row"><button type="button" class="btn ghost" data-cancel>Cancel</button><button type="submit" class="btn primary">Submit feedback</button></div></form>`;
    const form = $("form", slot);
    form.addEventListener("click", (e) => { const r = e.target.closest(".reason"); if (r) r.setAttribute("aria-pressed", r.getAttribute("aria-pressed") === "true" ? "false" : "true"); if (e.target.closest("[data-cancel]")) { slot.innerHTML = ""; markRated(div, "", ""); } });
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const chosen = [...form.querySelectorAll('.reason[aria-pressed="true"]')].map((b) => b.dataset.key);
      const comment = $("textarea", form).value.trim();
      if (!chosen.length && !comment) { $(".q", form).textContent = "Please pick a reason or add a comment."; return; }
      try { await sendFeedback(div, msg, "down", chosen, comment); slot.innerHTML = ""; markRated(div, "down", "Feedback recorded. Thank you."); }
      catch (err) { $(".q", form).textContent = err.message; }
    });
    form.querySelector(".reason")?.focus();
  }

  async function ask(question) {
    if (state.busy) return;
    question = question.trim();
    if (!question) return;
    state.busy = true;
    els.send.disabled = true;
    els.input.value = "";
    autosize();
    addUser(question);
    const typing = addTyping();
    scrollDown();
    try {
      const res = await api("/api/chat", { method: "POST", body: JSON.stringify({ question, conversation_id: state.conversationId }) });
      typing._stop(); typing.remove();
      const wasNew = !state.conversationId;
      state.conversationId = res.conversation_id;
      addAssistant(res.message, res.trace);
      if (wasNew) { els.title.textContent = question.length > 70 ? question.slice(0, 67) + "…" : question; els.subtitle.textContent = "Ask a follow-up question, or start a new conversation."; }
      refreshMemory();
      setTimeout(refreshMemory, 4000); // the summary snapshot updates in the background
      loadConversations();
    } catch (e) {
      typing._stop(); typing.remove();
      if (e.status === 404) { state.conversationId = null; }
      const div = document.createElement("div");
      div.className = "msg assistant";
      div.innerHTML = `<div class="card"><div class="notice">${esc(e.message || "Something went wrong.")}</div></div>`;
      els.messages.appendChild(div);
    } finally {
      state.busy = false;
      els.send.disabled = false;
      scrollDown();
      els.input.focus();
    }
  }

  // ---------- memory panel ----------
  async function refreshMemory() {
    if (!state.conversationId) return;
    try { renderMemory(await api(`/api/conversations/${state.conversationId}`)); } catch { /* ignore */ }
  }

  function renderMemory(conv) {
    const m = conv?.memory;
    $("#memTopic").textContent = m?.active_context?.topic || "—";
    $("#memSummary").textContent = m?.summary || "No summary yet. Older turns are summarized once they leave the short-term window.";
    const pubs = m?.active_context?.publications || [];
    $("#memPubs").innerHTML = pubs.length ? pubs.map((p) => `<li>${esc(p.title)}</li>`).join("") : `<li class="muted">—</li>`;
    if (conv) {
      const turns = Math.floor((conv.messages || []).length / 2);
      $("#memWindow").textContent = `${Math.min(turns, m.window_turns)} of last ${m.window_turns} turns kept word for word; ` +
        `${Math.floor((m.summarized_upto || 0) / 2)} older turn(s) in the summary. Memory budget: ${m.token_budget} tokens per question.`;
      const s = conv.stats || {};
      $("#memTokens").textContent = `${fmt(s.input_tokens)} input · ${fmt(s.output_tokens)} output · ${fmt(s.cache_read_tokens)} cached`;
    } else {
      $("#memWindow").textContent = "—";
      $("#memTokens").textContent = "—";
    }
  }

  // ---------- dashboard ----------
  function barsHtml(rows, id) {
    const max = Math.max(1, ...rows.map((r) => r.value));
    const chart = `<div class="bars" id="${id}-chart" role="img" aria-label="${esc(rows.map((r) => `${r.label}: ${r.value}`).join(", "))}">` + rows.map((r) =>
      `<div class="bar-row"><span class="name" title="${esc(r.label)}">${esc(r.label)}</span><div class="bar-track" data-tip="${esc(r.label)}: ${r.value}${r.share != null ? ` (${pct(r.share)})` : ""}"><div class="bar ${r.value ? "" : "zero"}" style="width:${(r.value / max) * 82}%"></div><span class="bar-val">${fmt(r.value)}</span></div></div>`).join("") + `</div>`;
    const table = `<table class="data-table" id="${id}-table" hidden><thead><tr><th>Item</th><th class="num">Count</th></tr></thead><tbody>` +
      rows.map((r) => `<tr><td>${esc(r.label)}</td><td class="num">${r.value}</td></tr>`).join("") + `</tbody></table>`;
    return chart + table;
  }

  function panel(title, id, rows, emptyText) {
    const has = rows.some((r) => r.value > 0);
    return `<div class="panel"><div class="head"><h3>${esc(title)}</h3>${has ? `<button type="button" class="linkish" data-toggle="${id}">Show table</button>` : ""}</div>` +
      (has ? barsHtml(rows, id) : `<div class="empty-panel">${esc(emptyText)}</div>`) + `</div>`;
  }

  async function loadDashboard() {
    els.dashBody.innerHTML = `<div class="muted">Loading…</div>`;
    let d;
    try { d = await api("/api/dashboard"); } catch (e) { els.dashBody.innerHTML = `<div class="notice">${esc(e.message)}</div>`; return; }
    const f = d.feedback, u = d.usage;
    const downTotal = f.down || 0;
    const reasonRows = f.reasons.map((r) => ({ label: r.label, value: r.count, share: downTotal ? r.count / downTotal : null })).sort((a, b) => b.value - a.value);
    const intentLabels = { research: "Research question", conversational: "About the conversation", smalltalk: "Small talk (skipped)", off_topic: "Off-topic (skipped)", error: "Failed", unknown: "Unknown" };
    const intentRows = Object.entries(u.intents).map(([k, v]) => ({ label: intentLabels[k] || k, value: v, share: u.answers ? v / u.answers : null })).sort((a, b) => b.value - a.value);
    const modelRows = Object.entries(u.models).map(([k, v]) => ({ label: k, value: v })).sort((a, b) => b.value - a.value);
    const neg = d.recent_negative || [];
    els.dashBody.innerHTML =
      `<div class="tiles">
        <div class="tile hero"><div class="label">Satisfaction (thumbs up share)</div><div class="value">${pct(f.satisfaction)}</div><div class="sub">${fmt(f.up)} helpful · ${fmt(f.down)} not helpful · ${fmt(f.total)} ratings</div></div>
        <div class="tile"><div class="label">Answers given</div><div class="value">${fmt(u.answers)}</div><div class="sub">in ${fmt(u.conversations)} conversations</div></div>
        <div class="tile"><div class="label">Thumbs down</div><div class="value">${fmt(f.down)}</div><div class="sub">with reasons below</div></div>
        <div class="tile"><div class="label">Irrelevant queries skipped</div><div class="value">${fmt(u.skipped_queries)}</div><div class="sub">no retrieval, no answer model</div></div>
        <div class="tile"><div class="label">Avg tokens per answer</div><div class="value">${fmt(u.avg_tokens_per_answer)}</div><div class="sub">${fmt(u.tokens.input_tokens)} in · ${fmt(u.tokens.output_tokens)} out total</div></div>
        <div class="tile"><div class="label">Avg response time</div><div class="value">${(u.avg_latency_ms / 1000).toFixed(1)} s</div><div class="sub">${fmt(u.no_evidence)} answered “not in library”</div></div>
      </div>
      <div class="panels">
        ${panel("Why users gave a thumbs down", "reasons", reasonRows, "No thumbs-down feedback yet.")}
        ${panel("Query types (planner sub-agent)", "intents", intentRows, "No questions yet.")}
        ${panel("Model routing (calls per model)", "models", modelRows, "No model calls yet.")}
        <div class="panel"><div class="head"><h3>Token usage</h3></div>
          <table class="data-table"><tbody>
            <tr><td>Input tokens</td><td class="num">${u.tokens.input_tokens.toLocaleString()}</td></tr>
            <tr><td>Output tokens</td><td class="num">${u.tokens.output_tokens.toLocaleString()}</td></tr>
            <tr><td>Input tokens served from cache</td><td class="num">${u.tokens.cache_read_tokens.toLocaleString()}</td></tr>
            <tr><td>Answers that skipped the answer model</td><td class="num">${(u.skipped_queries + u.no_evidence).toLocaleString()}</td></tr>
          </tbody></table></div>
      </div>
      <div class="panel"><div class="head"><h3>Recent thumbs-down feedback</h3><span class="muted small">${neg.length} shown</span></div>
        ${neg.length ? `<table class="data-table"><thead><tr><th style="width:22%">Question</th><th style="width:34%">Answer</th><th>Reasons</th><th>Comment</th><th>When</th><th></th></tr></thead><tbody>` +
          neg.map((n) => `<tr><td><div class="clip">${esc(n.question)}</div></td><td><div class="clip">${esc(plain(n.answer))}</div></td><td>${(n.reasons || []).map((r) => `<span class="tag">${esc(d.reason_labels[r] || r)}</span>`).join("") || "—"}</td><td>${esc(n.comment) || "—"}</td><td class="small muted">${esc(when(n.updated_at))}</td><td><button type="button" class="linkish" data-open="${esc(n.conversation_id)}">Open</button></td></tr>`).join("") + `</tbody></table>`
          : `<div class="empty-panel">No thumbs-down feedback yet. When users click 👎 and say what went wrong, it appears here.</div>`}
      </div>`;
  }

  els.dashBody.addEventListener("click", (e) => {
    const t = e.target.closest("[data-toggle]");
    if (t) {
      const id = t.dataset.toggle, chart = $(`#${id}-chart`), table = $(`#${id}-table`);
      const showTable = table.hidden;
      table.hidden = !showTable; chart.hidden = showTable;
      t.textContent = showTable ? "Show chart" : "Show table";
    }
    const o = e.target.closest("[data-open]");
    if (o) openConversation(o.dataset.open);
  });
  els.dashBody.addEventListener("mousemove", (e) => {
    const tr = e.target.closest("[data-tip]");
    if (!tr) { els.tooltip.hidden = true; return; }
    els.tooltip.textContent = tr.dataset.tip;
    els.tooltip.hidden = false;
    els.tooltip.style.left = `${e.clientX + 12}px`;
    els.tooltip.style.top = `${e.clientY + 12}px`;
  });
  els.dashBody.addEventListener("mouseleave", () => { els.tooltip.hidden = true; });

  // ---------- views & wiring ----------
  function showView(view) {
    document.querySelectorAll(".view-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    els.chatView.hidden = view !== "chat";
    els.dashView.hidden = view !== "dashboard";
    if (view === "dashboard") loadDashboard();
  }

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 180) + "px";
    els.count.textContent = `${els.input.value.length} / 2000`;
  }

  document.querySelectorAll(".view-btn").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
  $("#newChat").addEventListener("click", newConversation);
  $("#refreshDash").addEventListener("click", loadDashboard);
  els.memToggle.addEventListener("click", () => {
    const body = $(".chat-body");
    const hidden = body.classList.toggle("no-memory");
    els.memToggle.setAttribute("aria-expanded", String(!hidden));
  });
  els.form.addEventListener("submit", (e) => { e.preventDefault(); ask(els.input.value); });
  els.input.addEventListener("input", autosize);
  els.input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(els.input.value); } });
  document.querySelectorAll(".suggestions .chip").forEach((c) => c.addEventListener("click", () => ask(c.textContent)));

  api("/api/feedback/reasons").then((r) => { state.reasons = r; }).catch(() => {});
  loadHealth();
  loadConversations();
  els.input.focus();
})();
