/* v1.6.2h: dashboard Usage card (tokens read, tokens written, money saved) with a rolling count-up,
 * plus a details panel: per-client breakdown, reset totals and the example API prices. */

const POLL_MS = 5000;
const LIVE_POLL_MS = 1000;
const FIRST_ROLL_MS = 1800;
const UPDATE_ROLL_MS = 900;

let api = null;
let showToast = () => {};
let isDashboardVisible = () => document.visibilityState === "visible";
let timer = null;
let busy = false;
let latest = null;
const rolls = new Map();

const prefersReducedMotion = () => Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

/** 5.2B, 107M, 12K, 842. Money keeps two decimals under 1,000. */
export function compact(value, { money = false } = {}) {
  const num = Math.max(0, Number(value) || 0);
  if (num < 1000) return money ? num.toFixed(2) : String(Math.round(num));
  const units = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]];
  for (const [size, suffix] of units) {
    if (num >= size) {
      const scaled = num / size;
      const text = scaled >= 100 ? scaled.toFixed(0) : scaled.toFixed(1).replace(/\.0$/, "");
      return text + suffix;
    }
  }
  return String(Math.round(num));
}

function fullNumber(value, money, symbol) {
  const num = Math.max(0, Number(value) || 0);
  return money ? symbol + num.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : num.toLocaleString();
}

function paint(node, value, money, symbol) {
  node.textContent = (money ? symbol : "") + compact(value, { money });
}

/** Roll a number from what is on screen now to the new value (ease-out). */
function rollTo(key, node, target, { money = false, symbol = "" } = {}) {
  const state = rolls.get(key) || { shown: 0, target: null, frame: 0, first: true };
  rolls.set(key, state);
  const next = Math.max(0, Number(target) || 0);
  node.dataset.value = String(next);
  if (state.target === next) return;
  state.target = next;
  cancelAnimationFrame(state.frame);
  const from = state.shown;
  const duration = state.first ? FIRST_ROLL_MS : UPDATE_ROLL_MS;
  if (from !== next) state.first = false;
  if (prefersReducedMotion() || from === next || document.visibilityState !== "visible") {
    state.shown = next;
    paint(node, next, money, symbol);
    return;
  }
  const started = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - started) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    state.shown = from + (next - from) * eased;
    paint(node, t >= 1 ? next : state.shown, money, symbol);
    if (t < 1) state.frame = requestAnimationFrame(step);
    else state.shown = next;
  };
  state.frame = requestAnimationFrame(step);
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function ago(stamp) {
  const seconds = Math.max(0, Math.round(Date.now() / 1000 - Number(stamp || 0)));
  if (!stamp) return "—";
  if (seconds < 90) return "just now";
  if (seconds < 5400) return Math.round(seconds / 60) + " min ago";
  if (seconds < 172800) return Math.round(seconds / 3600) + " h ago";
  return Math.round(seconds / 86400) + " d ago";
}

function applyStats(data) {
  latest = data;
  const symbol = data.prices?.currency || "$";
  const read = document.getElementById("usage-read");
  const written = document.getElementById("usage-written");
  const saved = document.getElementById("usage-saved");
  if (!read || !written || !saved) return;
  const live = data.live || {};
  const readNow = (Number(data.totals?.prompt_tokens) || 0) + (Number(live.inflight_read) || 0);
  const writtenNow = (Number(data.totals?.completion_tokens) || 0) + (Number(live.inflight_written) || 0);
  rollTo("read", read, readNow, {});
  rollTo("written", written, writtenNow, {});
  rollTo("saved", saved, data.saved, { money: true, symbol });
  const card = document.getElementById("usage-card");
  if (card) {
    card.setAttribute("aria-label", "Usage: " + fullNumber(data.totals?.prompt_tokens) + " tokens read, "
      + fullNumber(data.totals?.completion_tokens) + " tokens written, " + fullNumber(data.saved, true, symbol) + " saved. Open details.");
    card.classList.toggle("is-live", Number(data.live?.active) > 0);
  }
  const modal = document.getElementById("usage-modal");
  if (modal && !modal.hidden) renderModal();
}

function renderModal() {
  if (!latest) return;
  const data = latest;
  const symbol = data.prices?.currency || "$";
  const summary = document.getElementById("usage-modal-summary");
  if (summary) {
    const t = data.totals || {};
    summary.textContent = fullNumber(t.prompt_tokens) + " read · " + fullNumber(t.completion_tokens) + " written · "
      + fullNumber(t.requests) + " requests" + (t.since ? " · since " + t.since : "");
  }
  const live = document.getElementById("usage-modal-live");
  if (live) {
    const l = data.live || {};
    live.textContent = Number(l.active) > 0
      ? "Live now: reading " + (Number(l.read_tps) || 0).toFixed(1) + " tok/s · writing " + (Number(l.write_tps) || 0).toFixed(1) + " tok/s"
      : "Nothing running right now.";
  }
  const body = document.getElementById("usage-clients-body");
  if (body) {
    const rows = data.clients || [];
    if (!rows.length) {
      body.replaceChildren(el("tr", {}, el("td", { colspan: 6, class: "usage-empty", text: "No requests counted per client yet. They appear here as apps use /v1." })));
    } else {
      body.replaceChildren(...rows.map((r) => el("tr", {},
        el("td", { text: r.client }), el("td", { text: r.model }),
        el("td", { class: "num", text: compact(r.prompt_tokens) }), el("td", { class: "num", text: compact(r.completion_tokens) }),
        el("td", { class: "num", text: symbol + compact(r.saved, { money: true }) }), el("td", { text: ago(r.last_at) }))));
    }
  }
  const note = document.getElementById("usage-modal-note");
  if (note) note.textContent = data.client_note || "";
  const prices = data.prices || {};
  const active = document.activeElement;
  const setIfIdle = (id, value) => {
    const input = document.getElementById(id);
    if (input && input !== active) input.value = value;
  };
  setIfIdle("usage-price-input", prices.input_per_million);
  setIfIdle("usage-price-output", prices.output_per_million);
  setIfIdle("usage-price-currency", prices.currency);
  const label = document.getElementById("usage-price-label");
  if (label) label.textContent = prices.is_default ? prices.label + " (change below)" : "Your own prices (per 1M tokens)";
}

async function pull() {
  if (busy || !api) return;
  busy = true;
  try {
    applyStats(await api("/api/usage/stats"));
  } catch {
    /* next tick retries */
  } finally {
    busy = false;
  }
}

function openModal() {
  const modal = document.getElementById("usage-modal");
  if (!modal) return;
  modal.hidden = false;
  renderModal();
  pull();
  document.getElementById("usage-modal-close")?.focus();
}

function closeModal() {
  const modal = document.getElementById("usage-modal");
  if (modal) modal.hidden = true;
  document.getElementById("usage-card")?.focus();
}

async function savePrices() {
  const input = Number(document.getElementById("usage-price-input")?.value);
  const output = Number(document.getElementById("usage-price-output")?.value);
  const currency = (document.getElementById("usage-price-currency")?.value || "").trim();
  if (!Number.isFinite(input) || !Number.isFinite(output) || input < 0 || output < 0 || !currency) {
    showToast("Enter prices of 0 or more and a currency symbol.", "error");
    return;
  }
  try {
    applyStats(await api("/api/usage/prices", { method: "PUT", body: JSON.stringify({ input_per_million: input, output_per_million: output, currency }) }));
    showToast("Usage prices saved.", "info");
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function resetTotals() {
  if (!window.confirm("Reset the lifetime token totals, the per-client breakdown and the savings counter to zero? This cannot be undone.")) return;
  try {
    await api("/api/usage/tokens", { method: "DELETE" });
    rolls.forEach((state) => { state.target = null; });
    showToast("Usage totals reset.", "info");
    await pull();
  } catch (error) {
    showToast(error.message, "error");
  }
}

export function initUsageCard(ctx) {
  api = ctx.api;
  showToast = ctx.showToast || showToast;
  if (typeof ctx.isDashboardVisible === "function") isDashboardVisible = ctx.isDashboardVisible;
  const card = document.getElementById("usage-card");
  if (!card) return;
  card.addEventListener("click", openModal);
  card.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openModal();
    }
  });
  document.querySelectorAll("[data-close-usage]").forEach((node) => node.addEventListener("click", closeModal));
  document.getElementById("usage-modal")?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeModal();
  });
  document.getElementById("usage-prices-save")?.addEventListener("click", savePrices);
  document.getElementById("usage-reset")?.addEventListener("click", resetTotals);
  let every = 0;
  const tick = async () => {
    if (isDashboardVisible() || !document.getElementById("usage-modal")?.hidden) await pull();
    const want = Number(latest?.live?.active) > 0 ? LIVE_POLL_MS : POLL_MS;
    if (want === every) return;
    every = want;
    clearInterval(timer);
    timer = window.setInterval(tick, want);
  };
  tick();
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") tick(); });
}

export function refreshUsageCard() {
  return pull();
}
