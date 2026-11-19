/* ==========================================================
   DUK Tutor — front-end logic (no framework, no build step)

   Data flow for one question:
     1. POST /api/chat/stream {message, history, year}
     2. Server answers with Server-Sent Events, one JSON per "data:" line:
          {type:"sources", sources:[...], search_query, confident}
          {type:"token",   text:"..."}          (many)
          {type:"done",    timings:{...}}
     3. We re-render the markdown after every token, then save the chat.

   Chats live in localStorage (this browser only). The last 12 messages
   are sent as `history` so the tutor can resolve follow-ups.
   ========================================================== */

const $ = (s) => document.getElementById(s);
const els = {
  app: $("app"), thread: $("thread"), welcome: $("welcome"), scroll: $("scroll"),
  form: $("form"), input: $("input"), send: $("send"), year: $("year"),
  chatList: $("chatList"), chatTitle: $("chatTitle"), status: $("status"), statusText: $("statusText"),
};

const STORE_KEY = "duk.chats.v1";
const HISTORY_TURNS = 12;

const ICONS = {
  copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="M5 12l5 5L20 7"/></svg>',
  book: '<svg viewBox="0 0 24 24"><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 21V5"/></svg>',
  retry: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>',
  alert: '<svg viewBox="0 0 24 24"><path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
};

// ---------------- storage (wrapped: private mode can throw) ----------------
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} },
};

let chats = store.get(STORE_KEY, []);        // [{id, title, updated, messages:[...]}]
let currentId = null;
let controller = null;                         // AbortController of the running request

const current = () => chats.find((c) => c.id === currentId);
const save = () => store.set(STORE_KEY, chats.slice(0, 50));

// ---------------- helpers ----------------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

marked.setOptions({ gfm: true, breaks: false });

/** Markdown → sanitized HTML, then turn [S1] / [S1, S2] into clickable chips. */
function renderMarkdown(md) {
  const html = DOMPurify.sanitize(marked.parse(md || ""));
  return html.replace(/\[((?:S\d+\s*,?\s*)+)\]/g, (_, inner) =>
    inner.match(/S\d+/g).map((id) => `<button type="button" class="cite" data-src="${id}">${id.slice(1)}</button>`).join("")
  );
}

function toast(text) {
  let t = document.querySelector(".toast");
  if (!t) { t = document.createElement("div"); t.className = "toast"; document.body.appendChild(t); }
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 1600);
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied"); } catch { toast("Copy failed"); }
}

const nearBottom = () => els.scroll.scrollHeight - els.scroll.scrollTop - els.scroll.clientHeight < 120;
const scrollDown = (force) => { if (force || nearBottom()) els.scroll.scrollTop = els.scroll.scrollHeight; };

// ---------------- sidebar ----------------
function renderChatList() {
  if (!chats.length) {
    els.chatList.innerHTML = '<div class="chat-empty">No conversations yet</div>';
    return;
  }
  els.chatList.innerHTML = chats.map((c) => `
    <div class="chat-item ${c.id === currentId ? "active" : ""}" data-id="${c.id}" role="button" tabindex="0">
      <span class="t">${esc(c.title)}</span>
      <button class="del" type="button" data-del="${c.id}" aria-label="Delete chat">${ICONS.trash}</button>
    </div>`).join("");
}

els.chatList.addEventListener("click", (e) => {
  const del = e.target.closest("[data-del]");
  if (del) {
    chats = chats.filter((c) => c.id !== del.dataset.del);
    save();
    if (del.dataset.del === currentId) newChat(); else renderChatList();
    return;
  }
  const item = e.target.closest(".chat-item");
  if (item) { openChat(item.dataset.id); closeMenu(); }
});
els.chatList.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.classList.contains("chat-item")) e.target.click();
});

function openChat(id) {
  if (controller) controller.abort();
  currentId = id;
  const chat = current();
  els.thread.innerHTML = "";
  els.welcome.classList.toggle("hidden", !!chat?.messages.length);
  els.chatTitle.textContent = chat?.title || "New chat";
  chat?.messages.forEach((m, i) => {
    if (m.role === "user") addUser(m.content);
    else fillAssistant(addAssistant(), m, i === chat.messages.length - 1);
  });
  renderChatList();
  scrollDown(true);
}

function newChat() {
  if (controller) controller.abort();
  currentId = null;
  els.thread.innerHTML = "";
  els.welcome.classList.remove("hidden");
  els.chatTitle.textContent = "New chat";
  renderChatList();
  els.input.focus();
  closeMenu();
}

// ---------------- message DOM ----------------
function addUser(text) {
  const row = document.createElement("div");
  row.className = "msg user";
  row.innerHTML = `<div class="bubble">${esc(text)}</div>`;
  els.thread.appendChild(row);
}

function addAssistant() {
  const row = document.createElement("div");
  row.className = "msg assistant";
  row.innerHTML = `
    <svg class="logo avatar" aria-hidden="true"><use href="#logo"/></svg>
    <div class="body">
      <div class="answer"></div>
      <div class="extra"></div>
    </div>`;
  els.thread.appendChild(row);
  return row;
}

function sourcesHtml(m) {
  if (!m.sources?.length) return "";
  const cards = m.sources.map((s) => {
    const title = s.course_title || s.label || "Programme overview";
    const meta = [s.course_code, s.years && `Syllabus ${s.years.replaceAll(",", ", ")}`, s.programs, s.part > 1 && `part ${s.part}`]
      .filter(Boolean).map(esc).join(" · ");
    // rerank_score is a cross-encoder logit; squash it to 0–100 % for the bar
    const pct = s.rerank_score == null ? null : Math.round(100 / (1 + Math.exp(-s.rerank_score / 2)));
    return `
      <div class="src" data-id="${esc(s.id)}">
        <div class="src-head"><span class="src-id">${esc(s.id)}</span><span class="src-title">${esc(title)}</span></div>
        ${meta ? `<div class="src-meta">${meta}</div>` : ""}
        ${s.preview ? `<div class="src-preview" title="Click to expand">${esc(s.preview)}</div>` : ""}
        ${pct == null ? "" : `<div class="src-bar" title="Relevance ${pct}%"><i style="width:${pct}%"></i></div>`}
      </div>`;
  }).join("");
  return `<div class="sources"><div class="q">Searched the syllabus for “${esc(m.searchQuery)}”</div>${cards}</div>`;
}

/** Draw a finished (or saved) assistant message, with its sources and actions. */
function fillAssistant(row, m, isLast) {
  const answerEl = row.querySelector(".answer");
  answerEl.innerHTML = renderMarkdown(m.content);
  answerEl.classList.remove("caret");          // streaming cursor off
  addCodeCopyButtons(row);

  const warn = m.confident === false
    ? `<div class="notice">${ICONS.alert}<span>Weak match with the syllabus. If this is about a DUK course, verify it against the sources; otherwise the answer is general knowledge.</span></div>`
    : "";
  const n = m.sources?.length || 0;
  const t = m.timings;
  row.querySelector(".extra").innerHTML = `
    ${warn}
    <div class="actions">
      ${n ? `<button type="button" class="chip-btn" data-act="sources" aria-expanded="false">${ICONS.book}${n} source${n > 1 ? "s" : ""}</button>` : ""}
      <button type="button" class="chip-btn" data-act="copy">${ICONS.copy}Copy</button>
      ${isLast ? `<button type="button" class="chip-btn" data-act="retry">${ICONS.retry}Regenerate</button>` : ""}
      ${t ? `<span class="timing" title="retrieval · first token · total">${t.retrieve_s}s · ${t.first_token_s}s · ${t.generate_s}s</span>` : ""}
    </div>
    ${sourcesHtml(m)}`;
  row._message = m;
}

function addCodeCopyButtons(row) {
  row.querySelectorAll(".answer pre").forEach((pre) => {
    if (pre.querySelector(".copy-code")) return;
    const b = document.createElement("button");
    b.type = "button"; b.className = "copy-code"; b.textContent = "Copy";
    b.onclick = () => copyText(pre.querySelector("code")?.innerText ?? pre.innerText);
    pre.appendChild(b);
  });
}

// One delegated listener handles every button inside every message.
els.thread.addEventListener("click", (e) => {
  const row = e.target.closest(".msg.assistant");
  if (!row) return;

  const cite = e.target.closest(".cite");
  if (cite) {
    const panel = row.querySelector(".sources");
    const toggle = row.querySelector('[data-act="sources"]');
    if (!panel) return;
    panel.classList.add("open");
    toggle?.setAttribute("aria-expanded", "true");
    const card = panel.querySelector(`.src[data-id="${cite.dataset.src}"]`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      card.classList.add("flash");
      setTimeout(() => card.classList.remove("flash"), 1200);
    }
    return;
  }

  if (e.target.closest(".src-preview")) { e.target.closest(".src-preview").classList.toggle("full"); return; }

  const act = e.target.closest("[data-act]")?.dataset.act;
  if (act === "sources") {
    const open = row.querySelector(".sources").classList.toggle("open");
    e.target.closest("[data-act]").setAttribute("aria-expanded", String(open));
  } else if (act === "copy") {
    copyText(row._message?.content || "");
  } else if (act === "retry") {
    regenerate();
  }
});

// ---------------- streaming ----------------
async function ask(question, { retry = false } = {}) {
  if (controller) return;

  let chat = current();
  if (!chat) {
    chat = { id: crypto.randomUUID?.() || String(Date.now()), title: question.slice(0, 60), updated: Date.now(), messages: [] };
    chats.unshift(chat);
    currentId = chat.id;
    els.chatTitle.textContent = chat.title;
  }

  // history = everything *before* this question
  const prior = retry ? chat.messages.slice(0, -1) : chat.messages;
  const history = prior.map(({ role, content }) => ({ role, content })).slice(-HISTORY_TURNS);
  if (!retry) {
    chat.messages.push({ role: "user", content: question });
    addUser(question);
  }
  els.welcome.classList.add("hidden");
  renderChatList();

  // drop the "Regenerate" button from the previous answer
  els.thread.querySelectorAll('[data-act="retry"]').forEach((b) => b.remove());

  const row = addAssistant();
  const answerEl = row.querySelector(".answer");
  answerEl.innerHTML = '<span class="thinking"><span class="dots"><i></i><i></i><i></i></span>Searching the syllabus…</span>';
  scrollDown(true);

  const m = { role: "assistant", content: "", sources: [], searchQuery: question, confident: null, timings: null };
  setBusy(true);
  controller = new AbortController();

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, history, year: els.year.value || null }),
      signal: controller.signal,
    });
    if (!res.ok) {
      // FastAPI puts a readable message in "detail" (e.g. the 429 rate-limit text)
      let detail = `Server returned ${res.status}`;
      try {
        const body = await res.json();
        if (typeof body.detail === "string") detail = body.detail;
      } catch {}
      const err = new Error(detail);
      err.fromServer = true;
      throw err;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let frame = 0;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();                        // last piece may be incomplete

      for (const raw of events) {
        if (!raw.startsWith("data: ")) continue;
        const ev = JSON.parse(raw.slice(6));
        if (ev.type === "sources") {
          m.sources = ev.sources; m.searchQuery = ev.search_query; m.confident = ev.confident;
          answerEl.innerHTML = `<span class="thinking"><span class="dots"><i></i><i></i><i></i></span>${ev.sources.length ? `Reading ${ev.sources.length} syllabus sections…` : "Thinking…"}</span>`;
        } else if (ev.type === "token") {
          m.content += ev.text;
        } else if (ev.type === "error") {
          m.content += `\n\n> ⚠ ${ev.message}`;
        } else if (ev.type === "done") {
          m.timings = ev.timings;
        }
      }

      // render at most once per animation frame: cheap even for long answers
      if (m.content && !frame) {
        frame = requestAnimationFrame(() => {
          frame = 0;
          answerEl.innerHTML = renderMarkdown(m.content);
          answerEl.classList.add("caret");
          scrollDown();
        });
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      m.content += m.content ? "\n\n*— stopped —*" : "*Stopped.*";
    } else if (err.fromServer) {
      m.content += `${m.content ? "\n\n" : ""}> ⚠ ${err.message}`;
    } else {
      m.content += `${m.content ? "\n\n" : ""}> ⚠ Request failed: ${err.message}. Is the server running?`;
    }
  } finally {
    controller = null;
    setBusy(false);
  }

  chat.messages.push(m);
  chat.updated = Date.now();
  chats = [chat, ...chats.filter((c) => c.id !== chat.id)];   // most recent first
  save();
  renderChatList();
  // wait one frame so a pending token render can't overwrite the final one
  requestAnimationFrame(() => { fillAssistant(row, m, true); scrollDown(); });
  els.input.focus();
}

// Regenerate: drop the last answer and ask the same question again.
// The question stays in chat.messages; ask({retry}) leaves it out of `history`.
function regenerate() {
  const chat = current();
  if (!chat || controller || chat.messages.at(-1)?.role !== "assistant") return;
  chat.messages.pop();
  els.thread.lastElementChild?.remove();
  ask(chat.messages.at(-1).content, { retry: true });
}

function setBusy(busy) {
  els.send.classList.toggle("busy", busy);
  els.send.setAttribute("aria-label", busy ? "Stop" : "Send");
  updateSendState();
}
function updateSendState() {
  els.send.disabled = !controller && !els.input.value.trim();
}

// ---------------- composer ----------------
function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px";
}

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (controller) { controller.abort(); return; }   // button is "Stop" while streaming
  const q = els.input.value.trim();
  if (!q) return;
  els.input.value = "";
  autosize();
  ask(q);
});
els.input.addEventListener("input", () => { autosize(); updateSendState(); });
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) els.form.requestSubmit();
  }
});

$("suggestions").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) ask(b.querySelector("span").textContent);
});

$("newChat").onclick = newChat;
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newChat(); }
  if (e.key === "Escape" && controller) controller.abort();
});

// ---------------- theme ----------------
$("themeBtn").onclick = () => {
  const root = document.documentElement;
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("duk.theme", root.dataset.theme); } catch {}
};

// ---------------- mobile menu ----------------
const closeMenu = () => els.app.classList.remove("menu-open");
$("menuBtn").onclick = () => els.app.classList.add("menu-open");
$("scrim").onclick = closeMenu;

// ---------------- server status ----------------
async function loadStatus() {
  try {
    const [meta, health] = await Promise.all([
      fetch("/api/meta").then((r) => r.json()),
      fetch("/api/health").then((r) => r.json()),
    ]);
    if (els.year.options.length === 1) meta.years.forEach((y) => els.year.add(new Option(y, y)));
    const ok = health.llm_available;
    els.status.className = "status " + (ok ? "ok" : "warn");
    els.statusText.textContent = ok
      ? `${meta.llm_model} · ${health.chunks.toLocaleString()} chunks`
      : `LLM offline (${meta.llm_model})`;
    els.status.title = `Embedding: ${meta.embedding_model}`;
  } catch {
    els.status.className = "status";
    els.statusText.textContent = "API offline";
  }
}

// ---------------- boot ----------------
renderChatList();
updateSendState();
loadStatus();
setInterval(loadStatus, 30000);
els.input.focus();
