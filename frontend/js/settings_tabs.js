/* Anvil-LLM v1.6.0 — Settings sub-tabs (General, Security, Updates, Servers & API, Engines, Plugins, Advanced), collapsible cards, deep links,
   auto-collapse when leaving Settings or switching General/Advanced, and the top-header
   server status LED pill. bindCollapsible / setCardOpen are also used by the Library
   Upload Model pop-down. No inline scripts (CSP: script-src 'self'). */

const TAB_KEY = "llm-dash-settings-tab";
const COLLAPSE_KEY = "llm-dash-settings-open";
// v1.6.0: Settings split into more tabs (Plugins is new).
const TABS = ["general", "security", "updates", "servers", "engines", "plugins", "advanced"];

const $ = (id) => document.getElementById(id);

export function settingsTabForCard(cardId) {
  const card = cardId ? $(cardId) : null;
  const panel = card?.closest("[data-settings-panel]");
  return panel?.dataset.settingsPanel || null;
}

export function setSettingsTab(name, { persist = true, focus = false } = {}) {
  const tab = TABS.includes(name) ? name : "general";
  const current = document.querySelector("[data-settings-tab][aria-selected='true']")?.dataset.settingsTab;
  if (current && current !== tab) collapseAllSettingsCards();
  document.querySelectorAll("[data-settings-tab]").forEach((btn) => {
    const selected = btn.dataset.settingsTab === tab;
    btn.setAttribute("aria-selected", selected ? "true" : "false");
    btn.tabIndex = selected ? 0 : -1;
    if (selected && focus) btn.focus();
  });
  document.querySelectorAll("[data-settings-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.settingsPanel !== tab;
  });
  if (persist) {
    try {
      localStorage.setItem(TAB_KEY, tab);
    } catch {
      /* private mode */
    }
  }
  window.dispatchEvent(new CustomEvent("anvil:settings-tab", { detail: { tab } }));
}

function readOpenSet() {
  try {
    const raw = JSON.parse(localStorage.getItem(COLLAPSE_KEY) || "[]");
    return new Set(Array.isArray(raw) ? raw : []);
  } catch {
    return new Set();
  }
}

function writeOpenSet(set) {
  try {
    localStorage.setItem(COLLAPSE_KEY, JSON.stringify([...set]));
  } catch {
    /* private mode */
  }
}

/** Collapse every Settings card and forget which ones were open. */
export function collapseAllSettingsCards() {
  document.querySelectorAll(".settings-collapsible").forEach((card) => {
    setCardOpen(card, false, { remember: false });
  });
  writeOpenSet(new Set());
}

export function setCardOpen(card, open, { remember = true } = {}) {
  if (!card) return;
  card.classList.toggle("is-collapsed", !open);
  const toggle = card.querySelector(":scope > .card-head .card-chevron");
  toggle?.setAttribute("aria-expanded", open ? "true" : "false");
  if (remember && card.id && card.classList.contains("settings-collapsible")) {
    const set = readOpenSet();
    if (open) set.add(card.id);
    else set.delete(card.id);
    writeOpenSet(set);
  }
}

/** Switch to the right sub-tab and expand a Settings card (used by deep links and notifications). */
export function openSettingsCard(cardId, { scroll = true } = {}) {
  const card = cardId ? $(cardId) : null;
  if (!card) return false;
  const tab = settingsTabForCard(cardId);
  if (tab) setSettingsTab(tab);
  if (card.classList.contains("settings-collapsible")) setCardOpen(card, true);
  if (scroll) card.scrollIntoView({ behavior: "smooth", block: "start" });
  return true;
}

export function bindCollapsible(card) {
  const head = card.querySelector(":scope > .card-head");
  if (!head || head.querySelector(".card-chevron")) return;
  const body = card.id ? `${card.id}-body` : "";
  const chevron = document.createElement("button");
  chevron.type = "button";
  chevron.className = "server-chevron card-chevron";
  chevron.setAttribute("aria-label", "Expand or collapse section");
  chevron.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  // Prefer a static wrapper (engines-card) so the body is present even before JS runs;
  // otherwise wrap everything after the header.
  let wrap = card.querySelector(":scope > .card-collapse-body");
  if (!wrap) {
    wrap = document.createElement("div");
    wrap.className = "card-collapse-body";
    while (head.nextSibling) wrap.append(head.nextSibling);
    card.append(wrap);
  }
  if (body) {
    wrap.id = body;
    chevron.setAttribute("aria-controls", body);
  }
  head.append(chevron);
  head.classList.add("is-clickable");
  head.tabIndex = 0;
  head.setAttribute("role", "button");
  const open = !card.classList.contains("is-collapsed");
  chevron.setAttribute("aria-expanded", open ? "true" : "false");
  const toggle = () => setCardOpen(card, card.classList.contains("is-collapsed"));
  head.addEventListener("click", (event) => {
    if (event.target.closest("a, input, select, textarea, label") || (event.target.closest("button") && event.target.closest("button") !== chevron)) return;
    toggle();
  });
  head.addEventListener("keydown", (event) => {
    if (event.target !== head) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      toggle();
    }
  });
}

export function applyServerLeds(runtimes, servers = []) {
  const map = runtimes || {};
  const ids = new Set([...(servers || []).map((s) => s.id), ...Object.keys(map)]);
  let running = 0;
  let stopped = 0;
  ids.forEach((id) => {
    const status = map[id]?.status || "stopped";
    if (status === "running") running += 1;
    else stopped += 1;
  });
  const pill = $("server-led-pill");
  const r = $("led-running-count");
  const s = $("led-stopped-count");
  if (r) r.textContent = String(running);
  if (s) s.textContent = String(stopped);
  if (pill) {
    pill.setAttribute("aria-label", `Server status: ${running} running, ${stopped} not running`);
    pill.classList.toggle("has-running", running > 0);
    pill.classList.toggle("has-stopped", stopped > 0);
  }
  return { running, stopped };
}

export function initSettingsTabs({ goToServers } = {}) {
  let saved = "general";
  try {
    saved = localStorage.getItem(TAB_KEY) || "general";
  } catch {
    /* ignore */
  }
  setSettingsTab(saved, { persist: false });

  // Always start collapsed on load. We used to re-open cards saved in
  // llm-dash-settings-open, which brought previously opened sections back
  // after a refresh. Deep links still call openSettingsCard() after init.
  collapseAllSettingsCards();
  document.querySelectorAll(".settings-collapsible").forEach((card) => {
    bindCollapsible(card);
  });

  const tabs = $("settings-tabs");
  tabs?.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-settings-tab]");
    if (btn) setSettingsTab(btn.dataset.settingsTab);
  });
  tabs?.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const current = TABS.indexOf(document.querySelector("[data-settings-tab][aria-selected='true']")?.dataset.settingsTab);
    const next = TABS[(current + (event.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length];
    setSettingsTab(next, { focus: true });
  });

  window.addEventListener("anvil:open-settings-card", (event) => {
    const id = event.detail?.card;
    window.dispatchEvent(new CustomEvent("anvil:goto-view", { detail: { view: "settings" } }));
    window.setTimeout(() => openSettingsCard(id), 30);
  });

  $("server-led-pill")?.addEventListener("click", () => goToServers?.());
}
