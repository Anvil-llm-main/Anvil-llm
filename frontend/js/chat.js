/**
 * Built-in Chat tab (v1.8.0l).
 * Talks to the dashboard session routes, which run the same /v1 chat pipeline.
 */

import { handleUnauthorized } from "./auth.js";

const STORE_KEY = "anvil-chat";
let storeUser = "local";
let historyReady = false;
let historyRevision = 0;
let deletedIds = [];

function storeKey() {
  return `${STORE_KEY}:${storeUser}`;
}
const MODEL_KEY = "anvil-chat-model";

let apiFn = null;
let toastFn = null;
let store = null;
let abort = null;
let wired = false;

function $(id) {
  return document.getElementById(id);
}

function newId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
  return `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function blankConversation() {
  return { id: newId(), title: "", system: "", messages: [], updated: Date.now() };
}

function normalizeMessage(raw) {
  if (!raw || (raw.role !== "user" && raw.role !== "assistant")) return null;
  return {
    id: typeof raw.id === "string" && raw.id ? raw.id : newId(),
    role: raw.role,
    content: typeof raw.content === "string" ? raw.content : "",
    reasoning: typeof raw.reasoning === "string" ? raw.reasoning : "",
    stats: raw.stats && typeof raw.stats === "object" ? raw.stats : null,
    error: typeof raw.error === "string" ? raw.error : "",
    stopped: Boolean(raw.stopped),
    shortened: Boolean(raw.shortened),
    overflow: Boolean(raw.overflow),
    images: normalizeImages(raw.images),
  };
}

function normalizeImages(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  raw.forEach((item) => {
    if (!item || typeof item !== "object") return;
    const proxy = String(item.proxy_url || "");
    const source = String(item.source_url || "");
    if (!proxy.startsWith("/") || proxy.startsWith("//")) return;
    out.push({
      title: typeof item.title === "string" ? item.title : "",
      proxy_url: proxy,
      source_url: /^https?:\/\//i.test(source) ? source : "",
    });
  });
  return out;
}

function imagesFromMetadata(payload) {
  const meta = payload?.anvil_metadata;
  if (!meta || typeof meta !== "object") return [];
  const images = [];
  Object.values(meta).forEach((entry) => {
    if (entry && Array.isArray(entry.images)) images.push(...entry.images);
  });
  return normalizeImages(images);
}

function normalizeConversation(raw) {
  const messages = Array.isArray(raw?.messages) ? raw.messages.map(normalizeMessage).filter(Boolean) : [];
  return {
    id: typeof raw?.id === "string" && raw.id ? raw.id : newId(),
    title: typeof raw?.title === "string" ? raw.title.trim().slice(0, 80) : "",
    system: typeof raw?.system === "string" ? raw.system : "",
    messages,
    updated: Number(raw?.updated) || Date.now(),
  };
}

function loadStore() {
  try {
    const raw = JSON.parse(localStorage.getItem(storeKey()) || "null");
    const conversations = Array.isArray(raw?.conversations) ? raw.conversations.map(normalizeConversation) : [];
    return {
      activeId: typeof raw?.activeId === "string" ? raw.activeId : "",
      collapsed: Boolean(raw?.collapsed),
      conversations,
    };
  } catch {
    return { activeId: "", collapsed: false, conversations: [] };
  }
}

function ensureStore() {
  if (!store) store = loadStore();
  if (!store.conversations.length) {
    const fresh = blankConversation();
    store.conversations.push(fresh);
    store.activeId = fresh.id;
  }
  if (!store.conversations.some((item) => item.id === store.activeId)) {
    store.activeId = store.conversations[0].id;
  }
  return store;
}

function saveStore() {
  const payload = {
    activeId: store.activeId,
    collapsed: Boolean(store.collapsed),
    deleted: deletedIds.slice(-200),
    conversations: store.conversations.slice(0, 40).map((item) => ({
      id: item.id,
      title: item.title || "",
      system: item.system || "",
      updated: item.updated || Date.now(),
      messages: (item.messages || []).slice(-200).map((msg) => ({
        id: msg.id,
        role: msg.role,
        content: msg.content || "",
        reasoning: msg.reasoning || "",
        stats: msg.stats || null,
        error: msg.error || "",
        stopped: Boolean(msg.stopped),
        shortened: Boolean(msg.shortened),
        overflow: Boolean(msg.overflow),
        images: normalizeImages(msg.images),
      })),
    })),
  };
  try {
    localStorage.setItem(storeKey(), JSON.stringify(payload));
    if (apiFn && historyReady) putHistory(payload);
  } catch {
    payload.conversations = payload.conversations.slice(0, 8).map((item) => ({
      ...item,
      messages: item.messages.slice(-20).map((msg) => ({ ...msg, reasoning: "" })),
    }));
    try {
      localStorage.setItem(storeKey(), JSON.stringify(payload));
    if (apiFn && historyReady) putHistory(payload);
    } catch {
      /* keep the in-memory chat if storage is full */
    }
  }
}

function active() {
  ensureStore();
  return store.conversations.find((item) => item.id === store.activeId) || store.conversations[0];
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function stashCode(blocks, lang, code) {
  const index = blocks.length;
  const language = String(lang || "").trim();
  const body = String(code || "").replace(/\n$/, "");
  blocks.push(
    `<div class="chat-code"><div class="chat-code-bar"><span class="chat-code-lang">${language}</span>` +
      `<button type="button" class="btn btn-ghost btn-compact chat-copy">Copy</button></div>` +
      `<pre><code>${body}</code></pre></div>`,
  );
  return `\u0000B${index}\u0000`;
}

function renderMarkdown(source) {
  const blocks = [];
  let text = escapeHtml(source == null ? "" : String(source));
  text = text.replace(/```([^\n]*)\n([\s\S]*?)```/g, (_, lang, code) => stashCode(blocks, lang, code));
  text = text.replace(/```([^\n]*)(?:\n([\s\S]*))?$/g, (full, lang, code) => {
    if (code == null && !String(lang || "").trim()) return full;
    return stashCode(blocks, lang, code || "");
  });
  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  const lines = text.split("\n");
  let html = "";
  let list = null;
  let para = [];
  const flushList = () => {
    if (!list) return;
    html += list === "ol" ? "</ol>" : "</ul>";
    list = null;
  };
  const flushPara = () => {
    if (!para.length) return;
    html += `<p>${para.join("<br>")}</p>`;
    para = [];
  };
  for (const line of lines) {
    const block = line.match(/^\u0000B(\d+)\u0000$/);
    if (block) {
      flushPara();
      flushList();
      html += blocks[Number(block[1])] || "";
      continue;
    }
    const ol = line.match(/^\s*\d+\.\s+(.*)$/);
    const ul = line.match(/^\s*[-*]\s+(.*)$/);
    if (ol || ul) {
      flushPara();
      const kind = ol ? "ol" : "ul";
      if (list !== kind) {
        flushList();
        html += kind === "ol" ? "<ol>" : "<ul>";
        list = kind;
      }
      html += `<li>${(ol || ul)[1]}</li>`;
      continue;
    }
    flushList();
    if (!line.trim()) flushPara();
    else para.push(line);
  }
  flushPara();
  flushList();
  return html;
}

function titleOf(convo) {
  const custom = String(convo?.title || "").replace(/\s+/g, " ").trim();
  if (custom) return custom.length > 42 ? `${custom.slice(0, 41)}…` : custom;
  const first = (convo.messages || []).find((msg) => msg.role === "user" && String(msg.content || "").trim());
  const text = String(first?.content || "New chat").replace(/\s+/g, " ").trim();
  return text.length > 42 ? `${text.slice(0, 41)}…` : text;
}

let renaming = false;
let renameSnapshot = "";

function setRenameMode(on) {
  renaming = Boolean(on);
  const select = $("chat-convo-select");
  const input = $("chat-title-input");
  const renameBtn = $("chat-rename");
  if (select) select.hidden = renaming;
  if (input) input.hidden = !renaming;
  if (renameBtn) renameBtn.textContent = renaming ? "Save" : "Rename";
}

function startRename() {
  if (abort) {
    toastFn?.("Stop the reply before renaming a chat.", "error");
    return;
  }
  const convo = active();
  const input = $("chat-title-input");
  if (!convo || !input) return;
  renameSnapshot = titleOf(convo);
  input.value = String(convo.title || "").trim() || titleOf(convo);
  setRenameMode(true);
  input.focus();
  input.select();
}

function finishRename({ save = true } = {}) {
  if (!renaming) return;
  const convo = active();
  const input = $("chat-title-input");
  if (save && convo && input) {
    const next = String(input.value || "").replace(/\s+/g, " ").trim().slice(0, 80);
    convo.title = next;
    convo.updated = Date.now();
    saveStore();
  } else if (input) {
    input.value = renameSnapshot;
  }
  setRenameMode(false);
  renderConversations();
}

function cancelRename() {
  finishRename({ save: false });
}

function formatStats(stats) {
  if (!stats) return "";
  const parts = [];
  const tps = Number(stats.tps);
  if (Number.isFinite(tps) && tps > 0) parts.push(`${tps.toFixed(1)} tok/s`);
  const prompt = Number(stats.prompt);
  const completion = Number(stats.completion);
  if (stats.promptKnown && Number.isFinite(prompt) && prompt >= 0) parts.push(`${Math.round(prompt)} prompt`);
  if (stats.completionKnown && Number.isFinite(completion) && completion >= 0) parts.push(`${Math.round(completion)} completion`);
  return parts.join(" · ");
}

function paintMessage(el, msg) {
  const thinkingOpen = el.querySelector(".chat-thinking")?.open;
  el.className = `chat-msg chat-msg-${msg.role}${msg.streaming ? " is-streaming" : ""}`;
  el.replaceChildren();
  const role = document.createElement("div");
  role.className = "chat-msg-role";
  role.textContent = msg.role === "user" ? "You" : "Assistant";
  el.append(role);
  if (msg.reasoning) {
    const details = document.createElement("details");
    details.className = "chat-thinking";
    details.open = thinkingOpen != null ? thinkingOpen : Boolean(msg.streaming && !msg.content);
    const summary = document.createElement("summary");
    summary.textContent = "Thinking";
    const body = document.createElement("div");
    body.className = "chat-thinking-body";
    body.textContent = msg.reasoning;
    details.append(summary, body);
    el.append(details);
  }
  const body = document.createElement("div");
  body.className = "chat-msg-body";
  if (msg.role === "assistant") body.innerHTML = renderMarkdown(msg.content || "");
  else body.textContent = msg.content || "";
  el.append(body);
  if (msg.role === "assistant" && Array.isArray(msg.images) && msg.images.length) {
    el.append(paintImageGallery(msg.images));
  }
  if (msg.error) {
    const err = document.createElement("p");
    err.className = "chat-error";
    err.textContent = msg.error;
    el.append(err);
  }
  if (msg.role === "assistant" && msg.shortened) {
    const note = document.createElement("p");
    note.className = "chat-shortened";
    note.textContent = "Older messages were shortened to fit.";
    el.append(note);
  }
  const stats = formatStats(msg.stats);
  if (msg.role === "assistant" && (stats || msg.stopped)) {
    const foot = document.createElement("footer");
    foot.className = "chat-stats";
    const bits = [];
    if (msg.stopped) bits.push("Stopped");
    if (stats) bits.push(stats);
    foot.textContent = bits.join(" · ");
    el.append(foot);
  }
}

function renderMessages({ stick = false } = {}) {
  const box = $("chat-messages");
  const convo = active();
  if (!box || !convo) return;
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 96;
  if (!convo.messages.length) {
    const empty = document.createElement("p");
    empty.className = "chat-empty";
    empty.textContent = "Send a message to the loaded model. Leave the system prompt blank to use Prompt Profiles and the model default.";
    box.replaceChildren(empty);
    return;
  }
  const ids = new Set(convo.messages.map((msg) => msg.id));
  [...box.children].forEach((node) => {
    if (!ids.has(node.dataset.id)) node.remove();
  });
  for (const msg of convo.messages) {
    const safeId = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(msg.id) : String(msg.id).replace(/["\\]/g, "");
    let el = box.querySelector(`[data-id="${safeId}"]`);
    if (!el) {
      el = document.createElement("article");
      el.dataset.id = msg.id;
      el.setAttribute("aria-label", msg.role === "user" ? "You" : "Assistant");
      box.append(el);
    }
    paintMessage(el, msg);
  }
  if (stick || nearBottom) box.scrollTop = box.scrollHeight;
}

function renderConversations() {
  const select = $("chat-convo-select");
  if (!select) return;
  const current = active();
  if (renaming) return;
  const previous = select.value;
  select.replaceChildren();
  for (const convo of store.conversations) {
    const option = document.createElement("option");
    option.value = convo.id;
    option.textContent = titleOf(convo);
    select.append(option);
  }
  select.value = current?.id || previous || select.options[0]?.value || "";
}

function syncSystemPrompt() {
  const convo = active();
  const wrap = $("chat-system-wrap");
  const toggle = $("chat-system-toggle");
  const box = $("chat-system-prompt");
  if (!convo || !box) return;
  if (document.activeElement !== box) box.value = convo.system || "";
  const open = Boolean(convo.system && convo.system.trim()) || toggle?.getAttribute("aria-expanded") === "true";
  if (wrap) wrap.hidden = !open;
  toggle?.setAttribute("aria-expanded", open ? "true" : "false");
}

function setStatus(text) {
  const el = $("chat-status");
  if (el) el.textContent = text;
}

function setStreaming(on) {
  const send = $("chat-send");
  const stop = $("chat-stop");
  if (send) send.disabled = on;
  if (stop) stop.hidden = !on;
  setStatus(on ? "Streaming" : "Ready");
}

function selectConversation(id) {
  if (abort) return;
  if (renaming) finishRename({ save: true });
  store.activeId = id;
  saveStore();
  const toggle = $("chat-system-toggle");
  const convo = active();
  if (toggle && !(convo.system || "").trim()) toggle.setAttribute("aria-expanded", "false");
  syncSystemPrompt();
  renderConversations();
  renderMessages({ stick: true });
  $("chat-input")?.focus();
}

function deleteConversation(id) {
  if (abort) {
    toastFn?.("Stop the reply before deleting a chat.", "error");
    return;
  }
  if (renaming) cancelRename();
  const convo = store.conversations.find((item) => item.id === id);
  if (!convo) return;
  if (convo.messages.length && !window.confirm(`Delete “${titleOf(convo)}”?`)) return;
  store.conversations = store.conversations.filter((item) => item.id !== id);
  if (id && !deletedIds.includes(id)) deletedIds.push(id);
  if (!store.conversations.length) store.conversations.push(blankConversation());
  if (!store.conversations.some((item) => item.id === store.activeId)) store.activeId = store.conversations[0].id;
  saveStore();
  syncSystemPrompt();
  renderConversations();
  renderMessages({ stick: true });
}

function newChat() {
  if (abort) {
    toastFn?.("Stop the reply before starting a new chat.", "error");
    return;
  }
  if (renaming) finishRename({ save: true });
  const current = active();
  if (current && !current.messages.length && !(current.system || "").trim()) {
    $("chat-input")?.focus();
    return;
  }
  const fresh = blankConversation();
  store.conversations.unshift(fresh);
  store.activeId = fresh.id;
  const toggle = $("chat-system-toggle");
  if (toggle) toggle.setAttribute("aria-expanded", "false");
  saveStore();
  syncSystemPrompt();
  renderConversations();
  renderMessages({ stick: true });
  $("chat-input")?.focus();
}

function clearChat() {
  if (abort) {
    toastFn?.("Stop the reply before clearing.", "error");
    return;
  }
  const convo = active();
  if (!convo) return;
  if (convo.messages.length && !window.confirm("Clear this conversation?")) return;
  convo.messages = [];
  convo.updated = Date.now();
  saveStore();
  renderConversations();
  renderMessages({ stick: true });
}

function growInput() {
  const input = $("chat-input");
  if (!input) return;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
}

function num(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

function statsFrom(payload, startedAt, pieces) {
  const usage = payload && typeof payload.usage === "object" ? payload.usage : null;
  const timings = payload && typeof payload.timings === "object" ? payload.timings : null;
  const promptKnown = Boolean(usage && usage.prompt_tokens != null) || Boolean(timings && timings.prompt_n != null);
  const completionKnown = Boolean(usage && usage.completion_tokens != null) || Boolean(timings && timings.predicted_n != null);
  const prompt = promptKnown ? num(usage?.prompt_tokens) || num(timings?.prompt_n) : 0;
  let completion = completionKnown ? num(usage?.completion_tokens) || num(timings?.predicted_n) : pieces;
  let tps = num(timings?.predicted_per_second);
  if (tps <= 0 && completion > 0 && startedAt) {
    const elapsed = (performance.now() - startedAt) / 1000;
    if (elapsed > 0.2) tps = completion / elapsed;
  }
  if (!promptKnown && !completionKnown && tps <= 0 && !pieces) return null;
  if (!completionKnown) completion = pieces;
  return { tps, prompt, completion, promptKnown, completionKnown: completionKnown || pieces > 0 };
}

function paintImageGallery(images) {
  const gallery = document.createElement("div");
  gallery.className = "chat-image-gallery";
  images.forEach((item) => {
    const link = document.createElement("a");
    link.href = item.source_url || item.proxy_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const img = document.createElement("img");
    img.src = item.proxy_url;
    img.loading = "lazy";
    img.alt = item.title || "";
    img.addEventListener("error", () => {
      const fallback = document.createElement("a");
      fallback.className = "chat-image-missing";
      fallback.href = item.source_url || item.proxy_url;
      fallback.target = "_blank";
      fallback.rel = "noopener noreferrer";
      fallback.textContent = "image unavailable";
      link.replaceWith(fallback);
    });
    link.append(img);
    gallery.append(link);
  });
  return gallery;
}

function takeDelta(payload, msg) {
  const images = imagesFromMetadata(payload);
  if (images.length) msg.images = images;
  const choice = (payload?.choices || [])[0] || {};
  const delta = choice.delta && typeof choice.delta === "object" ? choice.delta : {};
  const message = choice.message && typeof choice.message === "object" ? choice.message : {};
  const reasoning = delta.reasoning_content ?? delta.reasoning ?? message.reasoning_content ?? message.reasoning;
  const content = delta.content ?? message.content;
  if (typeof reasoning === "string" && reasoning) msg.reasoning += reasoning;
  if (typeof content === "string" && content) {
    msg.content += content;
    return content.length;
  }
  return 0;
}

function overflowInfo(value) {
  if (!value) return null;
  if (typeof value === "string") {
    const text = value.trim();
    if (text.startsWith("{")) {
      try {
        return overflowInfo(JSON.parse(text));
      } catch {
        return null;
      }
    }
    return null;
  }
  if (typeof value !== "object") return null;
  if (value.type === "exceed_context_size_error" || value.error?.type === "exceed_context_size_error") {
    const src = value.type === "exceed_context_size_error" ? value : value.error;
    return { need: Number(src.n_prompt_tokens) || 0, allow: Number(src.n_ctx) || 0 };
  }
  return overflowInfo(value.detail) || overflowInfo(value.error) || overflowInfo(value.message);
}

export function overflowMessage(info, slots) {
  const need = Number(info?.need || 0).toLocaleString("en-US");
  const allow = Number(info?.allow || 0).toLocaleString("en-US");
  const tail = Number(slots) > 1
    ? "Raise the server's context size, lower its parallel slots, or send a shorter message."
    : "Raise the server's context size or send a shorter message.";
  return `This chat needs ${need} tokens, but this server allows ${allow} per chat. ${tail}`;
}

function errorText(payload, fallback, slots) {
  const overflow = overflowInfo(payload);
  if (overflow && overflow.need && overflow.allow) return overflowMessage(overflow, slots);
  if (!payload) return fallback;
  if (typeof payload === "string") return payload;
  const detail = payload.detail ?? payload.error ?? payload.message;
  if (typeof detail === "string") return detail;
  if (detail && typeof detail === "object") return detail.message || fallback;
  return fallback;
}

export function messagesForRequest(convo) {
  const messages = [];
  const system = (convo.system || "").trim();
  if (system) messages.push({ role: "system", content: system });
  for (const msg of convo.messages || []) {
    if (msg.streaming || msg.role === "system" || msg.overflow) continue;
    if ((msg.role === "user" || msg.role === "assistant") && msg.content) {
      messages.push({ role: msg.role, content: msg.content });
    }
  }
  return messages;
}

async function readBody(response) {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

async function consumeSse(response, msg, startedAt) {
  const reader = response.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buffer = "";
  let pieces = 0;
  const box = $("chat-messages");
  while (true) {
    const step = await reader.read();
    if (step.done) break;
    buffer += decoder.decode(step.value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.startsWith(": anvil-chat-shortened")) {
        msg.shortened = true;
        continue;
      }
      if (!trimmed.startsWith("data:")) continue;
      const data = trimmed.slice(5).trim();
      if (!data || data === "[DONE]") continue;
      let payload;
      try {
        payload = JSON.parse(data);
      } catch {
        continue;
      }
      if (payload?.error) {
        msg.error = errorText(payload, "The model returned an error.", msg.slots || 1);
        continue;
      }
      const added = takeDelta(payload, msg);
      if (added) pieces += 1;
      const stats = statsFrom(payload, startedAt, pieces);
      if (stats) msg.stats = stats;
      renderMessages();
      if (box) box.scrollTop = box.scrollHeight;
    }
  }
}

async function sendMessage() {
  if (abort) return;
  const input = $("chat-input");
  const text = (input?.value || "").trim();
  if (!text) return;
  const select = $("chat-model-select");
  if (!select || select.disabled || !select.value) {
    toastFn?.("Load a chat model first.", "error");
    setStatus("No model loaded");
    return;
  }
  const convo = active();
  convo.messages.push({ id: newId(), role: "user", content: text });
  const reply = {
    id: newId(),
    role: "assistant",
    content: "",
    reasoning: "",
    stats: null,
    error: "",
    stopped: false,
    streaming: true,
  };
  convo.messages.push(reply);
  convo.updated = Date.now();
  if (input) {
    input.value = "";
    growInput();
  }
  saveStore();
  renderConversations();
  renderMessages({ stick: true });

  const messages = messagesForRequest(convo);
  const body = {
    model: select.value,
    messages,
    stream: true,
    anvil_tools: true,
    stream_options: { include_usage: true },
  };
  abort = new AbortController();
  setStreaming(true);
  const startedAt = performance.now();
  try {
    const response = await fetch("/api/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
        "X-Anvil-Client": "Anvil-Chat",
        "X-Anvil-Tools": "on",
      },
      body: JSON.stringify(body),
      signal: abort.signal,
    });
    if (response.status === 401) {
      handleUnauthorized();
      reply.error = "Sign in required.";
      return;
    }
    const slots = Number(response.headers.get("X-Anvil-Parallel-Slots") || 1) || 1;
    reply.slots = slots;
    if (response.headers.get("X-Anvil-Chat-Shortened") === "1") reply.shortened = true;
    if (!response.ok) {
      const body = await readBody(response);
      reply.error = errorText(body, `Request failed (${response.status}).`, slots);
      if (overflowInfo(body)) {
        const failed = [...convo.messages].reverse().find((item) => item.role === "user");
        if (failed) failed.overflow = true;
      }
      return;
    }
    const ctype = response.headers.get("content-type") || "";
    if (ctype.includes("application/json")) {
      const payload = await response.json();
      takeDelta(payload, reply);
      reply.stats = statsFrom(payload, startedAt, reply.content ? 1 : 0);
    } else {
      await consumeSse(response, reply, startedAt);
    }
    if (overflowInfo(reply.error) || (reply.error || "").includes("per chat")) {
      const failed = [...convo.messages].reverse().find((item) => item.role === "user" && item !== reply);
      if (failed && (reply.error || "").includes("This chat needs")) failed.overflow = true;
    }
    if (!reply.content && !reply.reasoning && !reply.error && !(reply.images || []).length) reply.error = "The model returned an empty reply.";
  } catch (error) {
    if (error?.name === "AbortError") {
      reply.stopped = true;
      if (!reply.content && !reply.reasoning) reply.content = "";
    } else {
      reply.error = error?.message || "Could not reach the chat API.";
    }
  } finally {
    reply.streaming = false;
    abort = null;
    convo.updated = Date.now();
    setStreaming(false);
    if (reply.stopped) setStatus("Stopped");
    else if (reply.error) setStatus("Error");
    saveStore();
    renderConversations();
    renderMessages({ stick: true });
  }
}

function wire() {
  if (wired) return;
  wired = true;
  $("chat-convo-select")?.addEventListener("change", (event) => {
    const id = event.currentTarget.value;
    if (id) selectConversation(id);
  });
  $("chat-rename")?.addEventListener("mousedown", (event) => {
    if (renaming) event.preventDefault();
  });
  $("chat-rename")?.addEventListener("click", () => {
    if (renaming) finishRename({ save: true });
    else startRename();
  });
  $("chat-delete")?.addEventListener("mousedown", (event) => {
    if (renaming) event.preventDefault();
  });
  $("chat-delete")?.addEventListener("click", () => deleteConversation(active()?.id));
  $("chat-title-input")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      finishRename({ save: true });
    } else if (event.key === "Escape") {
      event.preventDefault();
      cancelRename();
    }
  });
  $("chat-title-input")?.addEventListener("blur", () => {
    if (renaming) finishRename({ save: true });
  });
  $("chat-system-toggle")?.addEventListener("click", () => {
    const wrap = $("chat-system-wrap");
    const toggle = $("chat-system-toggle");
    const open = toggle?.getAttribute("aria-expanded") !== "true";
    if (wrap) wrap.hidden = !open;
    toggle?.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) $("chat-system-prompt")?.focus();
  });
  $("chat-system-prompt")?.addEventListener("input", (event) => {
    const convo = active();
    convo.system = event.currentTarget.value;
    convo.updated = Date.now();
    saveStore();
  });
  $("chat-new")?.addEventListener("click", newChat);
  $("chat-clear")?.addEventListener("click", clearChat);
  $("chat-stop")?.addEventListener("click", () => abort?.abort());
  $("chat-model-select")?.addEventListener("change", (event) => {
    const value = event.currentTarget.value;
    if (value) localStorage.setItem(MODEL_KEY, value);
    setStatus("Ready");
  });
  const input = $("chat-input");
  input?.addEventListener("input", growInput);
  input?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendMessage();
    }
  });
  $("chat-composer")?.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });
  $("chat-messages")?.addEventListener("click", async (event) => {
    const btn = event.target.closest(".chat-copy");
    if (!btn) return;
    const code = btn.closest(".chat-code")?.querySelector("code");
    const value = code?.textContent || "";
    try {
      await navigator.clipboard.writeText(value);
      const previous = btn.textContent;
      btn.textContent = "Copied";
      window.setTimeout(() => {
        btn.textContent = previous;
      }, 1200);
    } catch {
      toastFn?.("Could not copy that code.", "error");
    }
  });
}

async function refreshTools() {
  const badge = $("chat-tools-badge");
  if (!badge || !apiFn) return;
  try {
    const data = await apiFn("/api/plugin-manager/tools");
    const tools = Array.isArray(data?.tools) ? data.tools : [];
    const mode = data?.tool_settings?.mode || "request";
    if (mode === "off") {
      badge.textContent = "Tools off";
      badge.title = "Plugin tools are turned off. Turn them on under Plugins.";
      return;
    }
    if (!tools.length) {
      badge.textContent = "No tools";
      badge.title = "No plugin tools are loaded.";
      return;
    }
    badge.textContent = `Tools · ${tools.length}`;
    const names = tools.map((tool) => tool.function || tool.name).filter(Boolean);
    badge.title = names.length ? names.join(", ") : "Plugin tools are available.";
  } catch {
    badge.textContent = "Tools";
    badge.title = "Could not load plugin tools.";
  }
}

export function initChat({ api, showToast } = {}) {
  apiFn = api || apiFn;
  toastFn = showToast || toastFn;
  syncServerHistory().finally(() => {
    ensureStore();
    renderConversations();
    renderMessages();
  });
  ensureStore();
  wire();
  syncSystemPrompt();
  renderConversations();
  renderMessages();
  growInput();
}

function mergeConversations(localList, remoteList, deleted) {
  const gone = new Set(deleted || []);
  const byId = new Map();
  for (const item of [...(remoteList || []), ...(localList || [])]) {
    if (!item || gone.has(item.id)) continue;
    const prev = byId.get(item.id);
    if (!prev || Number(item.updated || 0) >= Number(prev.updated || 0)) byId.set(item.id, item);
  }
  return [...byId.values()];
}

async function putHistory(payload, retried = false) {
  try {
    const saved = await apiFn("/api/chat/history", { method: "PUT", body: JSON.stringify({ ...payload, revision: historyRevision }) });
    historyRevision = Number(saved?.revision) || historyRevision + 1;
  } catch (error) {
    if (error?.status === 413) {
      toastFn?.(error.message || "Chat history is full. Delete some chats or raise the history size limit.", "error");
      return;
    }
    if (error?.status === 409 && !retried) {
      const remote = await apiFn("/api/chat/history");
      historyRevision = Number(remote?.revision) || 0;
      deletedIds = [...new Set([...(deletedIds || []), ...((remote && remote.deleted) || [])])];
      store.conversations = mergeConversations(store.conversations, (remote?.conversations || []).map(normalizeConversation), deletedIds);
      const next = { ...payload, conversations: store.conversations, deleted: deletedIds };
      await putHistory(next, true);
      return;
    }
    toastFn?.(error?.message || "Could not save chat history.", "error");
  }
}

async function syncServerHistory() {
  if (!apiFn) return;
  historyReady = false;
  try {
    const me = await apiFn("/api/auth/status").catch(() => null);
    storeUser = String(me?.username || "local");
    store = null;
    const remote = await apiFn("/api/chat/history");
    historyRevision = Number(remote?.revision) || 0;
    deletedIds = Array.isArray(remote?.deleted) ? remote.deleted : [];
    const local = loadStore();
    store = {
      activeId: remote?.activeId || local.activeId || "",
      collapsed: Boolean(remote?.collapsed ?? local.collapsed),
      conversations: mergeConversations(local.conversations, (remote?.conversations || []).map(normalizeConversation), deletedIds),
    };
    historyReady = true;
    ensureStore();
  } catch {
    historyReady = false;
  }
}

let chatModelsSignature = "";

export async function refreshChatModels({ quiet = false } = {}) {
  ensureStore();
  const select = $("chat-model-select");
  if (!select || !apiFn) return;
  const previous = select.value || localStorage.getItem(MODEL_KEY) || "";
  try {
    const data = await apiFn("/api/chat/models");
    const models = Array.isArray(data?.data) ? data.data : [];
    const ids = models.map((model) => String(model?.id || "").trim()).filter(Boolean);
    const signature = ids.join("\n");
    if (quiet && signature === chatModelsSignature && select.options.length) return;
    chatModelsSignature = signature;
    select.replaceChildren();
    if (!ids.length) {
      const empty = document.createElement("option");
      empty.value = "";
      empty.textContent = "No model loaded";
      select.append(empty);
      select.disabled = true;
      setStatus("No model loaded");
    } else {
      select.disabled = false;
      const fallback = document.createElement("option");
      fallback.value = "default";
      fallback.textContent = "default";
      select.append(fallback);
      for (const id of ids) {
        if (id === "default") continue;
        const option = document.createElement("option");
        option.value = id;
        option.textContent = id;
        select.append(option);
      }
      const valid = previous && [...select.options].some((option) => option.value === previous);
      const wanted = valid ? previous : "default";
      select.value = wanted;
      if (wanted) localStorage.setItem(MODEL_KEY, wanted);
      if ($("chat-status")?.textContent === "No model loaded") setStatus("Ready");
    }
  } catch (error) {
    if (!quiet) {
      setStatus("Models unavailable");
      toastFn?.(error?.message || "Could not load chat models.", "error");
    }
  }
  if (!quiet) refreshTools();
}
