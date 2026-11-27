/* ==========================================================
   CurricuLens (DUK Tutor) — Gemini-style persistent client
   Server-owned history (SQLite) + HttpOnly session auth +
   Zero-redundancy retrieval badges + message feedback.
   ========================================================== */

const $ = (s) => document.getElementById(s);
const els = {
  app: $("app"), thread: $("thread"), welcome: $("welcome"), scroll: $("scroll"),
  form: $("form"), input: $("input"), send: $("send"), year: $("year"),
  chatList: $("chatList"), chatTitle: $("chatTitle"), chatSearch: $("chatSearch"),
  contextPill: $("contextPill"), status: $("status"), statusText: $("statusText"),
  accountBtn: $("accountBtn"), accountAvatar: $("accountAvatar"),
  accountName: $("accountName"), accountSub: $("accountSub"),
  topAuthBtn: $("topAuthBtn"),
  authModal: $("authModal"), authModalTitle: $("authModalTitle"), closeAuthModal: $("closeAuthModal"),
  guestAuthView: $("guestAuthView"), profileView: $("profileView"),
  authForm: $("authForm"), authEmail: $("authEmail"), authPassword: $("authPassword"),
  authName: $("authName"), regNameField: $("regNameField"), authError: $("authError"),
  authSubmit: $("authSubmit"),
  profileEmail: $("profileEmail"), profileForm: $("profileForm"),
  profName: $("profName"), profProgram: $("profProgram"), profYear: $("profYear"),
  logoutBtn: $("logoutBtn"),
};

const ICONS = {
  copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></svg>',
  book: '<svg viewBox="0 0 24 24"><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 21V5"/></svg>',
  retry: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>',
  alert: '<svg viewBox="0 0 24 24"><path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  pin: '<svg viewBox="0 0 24 24"><path d="M12 17v5M9 11V4h6v7l2 3H7l2-3z"/></svg>',
  edit: '<svg viewBox="0 0 24 24"><path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>',
  up: '<svg viewBox="0 0 24 24"><path d="M7 10v12M15 5.88L14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88z"/></svg>',
  down: '<svg viewBox="0 0 24 24"><path d="M17 14V2M9 18.12L10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88z"/></svg>',
};

const MODE_LABELS = {
  reused_pinned: "Pinned · 0 ms",
  cache_hit_exact: "Exact cache",
  cache_hit_semantic: "Semantic cache",
  delta: "Delta search",
  fresh: "Hybrid RAG",
  smalltalk: "Direct chat",
};

let currentUser = null;
let conversations = [];
let currentId = null;
let currentMessages = [];
let controller = null;
let authTab = "login";
let searchTimer = null;

// ---------------- helpers ----------------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

marked.setOptions({ gfm: true, breaks: false });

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
  t._h = setTimeout(() => t.classList.remove("show"), 1800);
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied"); } catch { toast("Copy failed"); }
}

const nearBottom = () => els.scroll.scrollHeight - els.scroll.scrollTop - els.scroll.clientHeight < 120;
const scrollDown = (force) => { if (force || nearBottom()) els.scroll.scrollTop = els.scroll.scrollHeight; };

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function setActiveCoursePill(course) {
  if (course && course.trim()) {
    els.contextPill.innerHTML = `<span>Context: ${esc(course)}</span><button type="button" class="unpin-btn" title="Clear pinned course context" aria-label="Clear context">×</button>`;
    els.contextPill.classList.remove("hidden");
  } else {
    els.contextPill.innerHTML = "";
    els.contextPill.classList.add("hidden");
  }
}

els.contextPill.addEventListener("click", async (e) => {
  if (!e.target.closest(".unpin-btn")) return;
  if (currentId) {
    try { await apiJson(`/api/conversations/${currentId}/pin`, { method: "DELETE" }); } catch {}
  }
  setActiveCoursePill("");
  toast("Course context cleared");
});

// ---------------- auth & user profile ----------------
function renderAccount() {
  if (!currentUser) return;
  const name = currentUser.display_name || "Guest Student";
  els.accountName.textContent = name;
  els.accountAvatar.textContent = (name[0] || "G").toUpperCase();
  if (currentUser.is_guest) {
    els.accountSub.textContent = "Sign in or create account";
    if (els.topAuthBtn) {
      els.topAuthBtn.textContent = "Sign in / Sign up";
      els.topAuthBtn.title = "Create an account or sign in to sync your chats";
    }
  } else {
    const bits = [currentUser.default_program, currentUser.default_year].filter(Boolean);
    els.accountSub.textContent = bits.length ? bits.join(" · ") : currentUser.email;
    if (els.topAuthBtn) {
      els.topAuthBtn.textContent = `${name} · Account`;
      els.topAuthBtn.title = "View profile or sign out";
    }
  }
  if (currentUser.default_year && !els.year.value) {
    els.year.value = currentUser.default_year;
  }
}

function openAuthModal() {
  els.authError.classList.add("hidden");
  if (!currentUser || currentUser.is_guest) {
    els.guestAuthView.classList.remove("hidden");
    els.profileView.classList.add("hidden");
    els.authModalTitle.textContent = "Account & Cross-Device Sync";
  } else {
    els.guestAuthView.classList.add("hidden");
    els.profileView.classList.remove("hidden");
    els.authModalTitle.textContent = "Student Profile";
    els.profileEmail.textContent = `Signed in as ${currentUser.email}`;
    els.profName.value = currentUser.display_name || "";
    els.profProgram.value = currentUser.default_program || "";
    els.profYear.value = currentUser.default_year || "";
  }
  els.authModal.classList.remove("hidden");
}

function closeAuthModal() {
  els.authModal.classList.add("hidden");
}

els.accountBtn.onclick = openAuthModal;
if (els.topAuthBtn) els.topAuthBtn.onclick = openAuthModal;
els.closeAuthModal.onclick = closeAuthModal;
els.authModal.addEventListener("click", (e) => { if (e.target === els.authModal) closeAuthModal(); });

document.querySelectorAll("[data-auth-tab]").forEach((btn) => {
  btn.onclick = () => {
    authTab = btn.dataset.authTab;
    document.querySelectorAll("[data-auth-tab]").forEach((b) => b.classList.toggle("active", b === btn));
    els.regNameField.classList.toggle("hidden", authTab !== "register");
    els.authSubmit.textContent = authTab === "register" ? "Create account" : "Sign in";
    els.authError.classList.add("hidden");
  };
});

els.authForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.authError.classList.add("hidden");
  try {
    const payload = { email: els.authEmail.value.trim(), password: els.authPassword.value };
    if (authTab === "register") payload.display_name = els.authName.value.trim();
    const endpoint = authTab === "register" ? "/api/auth/register" : "/api/auth/login";
    const data = await apiJson(endpoint, { method: "POST", body: JSON.stringify(payload) });
    currentUser = data.user;
    renderAccount();
    closeAuthModal();
    els.authPassword.value = "";
    toast(authTab === "register" ? "Account created & chats synced" : "Signed in");
    await refreshConversations();
  } catch (err) {
    els.authError.textContent = err.message;
    els.authError.classList.remove("hidden");
  }
});

els.profileForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const data = await apiJson("/api/auth/profile", {
      method: "PATCH",
      body: JSON.stringify({
        display_name: els.profName.value.trim(),
        default_program: els.profProgram.value.trim() || null,
        default_year: els.profYear.value || null,
      }),
    });
    currentUser = data.user;
    if (currentUser.default_year) els.year.value = currentUser.default_year;
    renderAccount();
    closeAuthModal();
    toast("Profile saved");
  } catch (err) {
    toast(err.message);
  }
});

els.logoutBtn.onclick = async () => {
  try {
    const data = await apiJson("/api/auth/logout", { method: "POST" });
    currentUser = data.user;
    renderAccount();
    closeAuthModal();
    newChat();
    await refreshConversations();
    toast("Signed out");
  } catch (err) {
    toast(err.message);
  }
};

// ---------------- server-synced sidebar ----------------
async function refreshConversations(query = "") {
  try {
    const q = query ? `?q=${encodeURIComponent(query)}` : "";
    const data = await apiJson(`/api/conversations${q}`);
    conversations = data.conversations || [];
    renderChatList();
  } catch {}
}

function renderChatList() {
  if (!conversations.length) {
    els.chatList.innerHTML = '<div class="chat-empty">No conversations yet</div>';
    return;
  }
  els.chatList.innerHTML = conversations.map((c) => `
    <div class="chat-item ${c.id === currentId ? "active" : ""}" data-id="${esc(c.id)}" role="button" tabindex="0">
      ${c.is_pinned ? `<svg class="pin-dot" viewBox="0 0 24 24" aria-label="Pinned"><path d="M12 17v5M9 11V4h6v7l2 3H7l2-3z"/></svg>` : ""}
      <span class="t">${esc(c.title)}</span>
      <span class="row-acts">
        <button type="button" data-pin="${esc(c.id)}" title="${c.is_pinned ? "Unpin" : "Pin"}">${ICONS.pin}</button>
        <button type="button" data-rename="${esc(c.id)}" title="Rename">${ICONS.edit}</button>
        <button type="button" data-del="${esc(c.id)}" title="Delete">${ICONS.trash}</button>
      </span>
    </div>`).join("");
}

els.chatSearch.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => refreshConversations(els.chatSearch.value.trim()), 180);
});

els.chatList.addEventListener("click", async (e) => {
  const pin = e.target.closest("[data-pin]");
  if (pin) {
    const c = conversations.find((x) => x.id === pin.dataset.pin);
    if (c) {
      await apiJson(`/api/conversations/${c.id}`, {
        method: "PATCH", body: JSON.stringify({ is_pinned: !c.is_pinned }),
      });
      await refreshConversations(els.chatSearch.value.trim());
    }
    return;
  }
  const ren = e.target.closest("[data-rename]");
  if (ren) {
    const c = conversations.find((x) => x.id === ren.dataset.rename);
    const next = c && prompt("Rename conversation:", c.title);
    if (next && next.trim()) {
      await apiJson(`/api/conversations/${c.id}`, {
        method: "PATCH", body: JSON.stringify({ title: next.trim() }),
      });
      if (c.id === currentId) els.chatTitle.textContent = next.trim();
      await refreshConversations(els.chatSearch.value.trim());
    }
    return;
  }
  const del = e.target.closest("[data-del]");
  if (del) {
    await apiJson(`/api/conversations/${del.dataset.del}`, { method: "DELETE" });
    if (del.dataset.del === currentId) newChat();
    await refreshConversations(els.chatSearch.value.trim());
    return;
  }
  const item = e.target.closest(".chat-item");
  if (item) { await openChat(item.dataset.id); closeMenu(); }
});

els.chatList.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.classList.contains("chat-item")) e.target.click();
});

async function openChat(id) {
  if (controller) controller.abort();
  try {
    const data = await apiJson(`/api/conversations/${id}`);
    currentId = id;
    currentMessages = data.messages || [];
    els.thread.innerHTML = "";
    els.welcome.classList.toggle("hidden", currentMessages.length > 0);
    els.chatTitle.textContent = data.conversation.title || "New chat";
    setActiveCoursePill(data.state?.active_course || "");
    currentMessages.forEach((m, i) => {
      if (m.role === "user") addUser(m.content);
      else fillAssistant(addAssistant(), normalizeMsg(m), i === currentMessages.length - 1);
    });
    renderChatList();
    scrollDown(true);
  } catch (err) {
    toast(err.message);
  }
}

function newChat() {
  if (controller) controller.abort();
  currentId = null;
  currentMessages = [];
  els.thread.innerHTML = "";
  els.welcome.classList.remove("hidden");
  els.chatTitle.textContent = "New chat";
  setActiveCoursePill("");
  renderChatList();
  els.input.focus();
  closeMenu();
}

function normalizeMsg(m) {
  return {
    id: m.id || null,
    role: m.role,
    content: m.content || "",
    sources: m.sources || [],
    searchQuery: m.search_query || m.searchQuery || "",
    retrievalMode: m.retrieval_mode || m.retrievalMode || m.timings?.retrieval_mode || "",
    confident: m.confident ?? null,
    timings: m.timings || null,
    feedback: m.feedback ?? 0,
  };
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
    const pct = s.rerank_score == null ? null : Math.round(100 / (1 + Math.exp(-s.rerank_score / 2)));
    return `
      <div class="src" data-id="${esc(s.id)}">
        <div class="src-head"><span class="src-id">${esc(s.id)}</span><span class="src-title">${esc(title)}</span></div>
        ${meta ? `<div class="src-meta">${meta}</div>` : ""}
        ${s.preview ? `<div class="src-preview" title="Click to expand">${esc(s.preview)}</div>` : ""}
        ${pct == null ? "" : `<div class="src-bar" title="Relevance ${pct}%"><i style="width:${pct}%"></i></div>`}
      </div>`;
  }).join("");
  const heading = m.retrievalMode === "reused_pinned"
    ? `Reused pinned syllabus context (0 ms retrieval)`
    : `Searched the syllabus for “${esc(m.searchQuery)}”`;
  return `<div class="sources"><div class="q">${heading}</div>${cards}</div>`;
}

function fillAssistant(row, m, isLast) {
  const answerEl = row.querySelector(".answer");
  answerEl.innerHTML = renderMarkdown(m.content);
  answerEl.classList.remove("caret");
  addCodeCopyButtons(row);

  const warn = m.confident === false
    ? `<div class="notice">${ICONS.alert}<span>Weak match with the syllabus. If this is about a DUK course, verify it against the sources; otherwise the answer is general knowledge.</span></div>`
    : "";
  const n = m.sources?.length || 0;
  const t = m.timings;
  const modeLabel = MODE_LABELS[m.retrievalMode] || "";
  row.querySelector(".extra").innerHTML = `
    ${warn}
    <div class="actions">
      ${n ? `<button type="button" class="chip-btn" data-act="sources" aria-expanded="false">${ICONS.book}${n} source${n > 1 ? "s" : ""}</button>` : ""}
      <button type="button" class="chip-btn" data-act="copy">${ICONS.copy}Copy</button>
      ${m.id ? `
        <button type="button" class="chip-btn ${m.feedback === 1 ? "active" : ""}" data-act="fb" data-val="1" title="Helpful">${ICONS.up}</button>
        <button type="button" class="chip-btn ${m.feedback === -1 ? "active" : ""}" data-act="fb" data-val="-1" title="Needs improvement">${ICONS.down}</button>
      ` : ""}
      ${isLast ? `<button type="button" class="chip-btn" data-act="retry">${ICONS.retry}Regenerate</button>` : ""}
      ${modeLabel ? `<span class="mode-badge" title="Retrieval strategy used">${esc(modeLabel)}</span>` : ""}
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

els.thread.addEventListener("click", async (e) => {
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

  const btn = e.target.closest("[data-act]");
  if (!btn) return;
  const act = btn.dataset.act;
  if (act === "sources") {
    const open = row.querySelector(".sources").classList.toggle("open");
    btn.setAttribute("aria-expanded", String(open));
  } else if (act === "copy") {
    copyText(row._message?.content || "");
  } else if (act === "retry") {
    regenerate();
  } else if (act === "fb" && row._message?.id) {
    const val = Number(btn.dataset.val);
    const next = row._message.feedback === val ? 0 : val;
    try {
      await apiJson(`/api/messages/${row._message.id}/feedback`, {
        method: "POST", body: JSON.stringify({ feedback: next }),
      });
      row._message.feedback = next;
      row.querySelectorAll('[data-act="fb"]').forEach((b) =>
        b.classList.toggle("active", Number(b.dataset.val) === next)
      );
      toast(next === 1 ? "Marked helpful" : next === -1 ? "Feedback saved" : "Feedback cleared");
    } catch {}
  }
});

// ---------------- streaming ----------------
async function ask(question, { retry = false } = {}) {
  if (controller) return;

  if (!retry) {
    currentMessages.push({ role: "user", content: question });
    addUser(question);
  }
  els.welcome.classList.add("hidden");
  els.thread.querySelectorAll('[data-act="retry"]').forEach((b) => b.remove());

  const row = addAssistant();
  const answerEl = row.querySelector(".answer");
  answerEl.innerHTML = '<span class="thinking"><span class="dots"><i></i><i></i><i></i></span>Checking context &amp; syllabus…</span>';
  scrollDown(true);

  const m = normalizeMsg({ role: "assistant", content: "", search_query: question });
  setBusy(true);
  controller = new AbortController();

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: question,
        conversation_id: currentId,
        persist: true,
        regenerate: retry,
        year: els.year.value || null,
      }),
      signal: controller.signal,
    });
    if (!res.ok) {
      let detail = `Server returned ${res.status}`;
      try { const body = await res.json(); if (typeof body.detail === "string") detail = body.detail; } catch {}
      const err = new Error(detail); err.fromServer = true; throw err;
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
      buffer = events.pop();

      for (const raw of events) {
        if (!raw.startsWith("data: ")) continue;
        const ev = JSON.parse(raw.slice(6));
        if (ev.type === "meta") {
          currentId = ev.conversation_id;
          if (ev.title) els.chatTitle.textContent = ev.title;
        } else if (ev.type === "sources") {
          m.sources = ev.sources || [];
          m.searchQuery = ev.search_query || question;
          m.confident = ev.confident;
          m.retrievalMode = ev.retrieval_mode || "";
          setActiveCoursePill(ev.active_course || "");
          const statusMsg = m.retrievalMode === "reused_pinned"
            ? "Reusing active course context…"
            : (m.sources.length ? `Reading ${m.sources.length} syllabus sections…` : "Thinking…");
          answerEl.innerHTML = `<span class="thinking"><span class="dots"><i></i><i></i><i></i></span>${statusMsg}</span>`;
        } else if (ev.type === "token") {
          m.content += ev.text;
        } else if (ev.type === "error") {
          m.content += `\n\n> ⚠ ${ev.message}`;
        } else if (ev.type === "done") {
          m.timings = ev.timings;
          if (ev.assistant_message_id) m.id = ev.assistant_message_id;
          if (ev.title) els.chatTitle.textContent = ev.title;
          if ("active_course" in ev) setActiveCoursePill(ev.active_course || "");
          if (ev.retrieval_mode) m.retrievalMode = ev.retrieval_mode;
        }
      }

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

  currentMessages.push(m);
  await refreshConversations(els.chatSearch.value.trim());
  requestAnimationFrame(() => { fillAssistant(row, m, true); scrollDown(); });
  els.input.focus();
}

function regenerate() {
  if (!currentId || controller || currentMessages.at(-1)?.role !== "assistant") return;
  currentMessages.pop();
  els.thread.lastElementChild?.remove();
  const lastUser = currentMessages.at(-1);
  if (lastUser) ask(lastUser.content, { retry: true });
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
  if (controller) { controller.abort(); return; }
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
  if (e.key === "Escape") {
    if (!els.authModal.classList.contains("hidden")) closeAuthModal();
    else if (controller) controller.abort();
  }
});

// ---------------- theme & mobile ----------------
$("themeBtn").onclick = () => {
  const root = document.documentElement;
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("duk.theme", root.dataset.theme); } catch {}
};

const closeMenu = () => els.app.classList.remove("menu-open");
$("menuBtn").onclick = () => els.app.classList.add("menu-open");
$("scrim").onclick = closeMenu;

// ---------------- boot ----------------
async function loadStatus() {
  try {
    const [meta, health] = await Promise.all([
      fetch("/api/meta").then((r) => r.json()),
      fetch("/api/health").then((r) => r.json()),
    ]);
    if (els.year.options.length === 1) {
      meta.years.forEach((y) => {
        els.year.add(new Option(y, y));
        els.profYear.add(new Option(y, y));
      });
      if (currentUser?.default_year) els.year.value = currentUser.default_year;
    }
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

async function boot() {
  try {
    const me = await apiJson("/api/auth/me");
    currentUser = me.user;
    renderAccount();
    await refreshConversations();
  } catch {}
  updateSendState();
  await loadStatus();
  setInterval(loadStatus, 30000);
  els.input.focus();
}

boot();
