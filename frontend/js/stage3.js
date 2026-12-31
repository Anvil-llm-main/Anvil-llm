/* Anvil-LLM v1.5.2 — Stage 3 UI: telemetry history, updates + auto-updates, network drives,
   backup & restore, first-run wizard, factory reset, and multi-modal engine testers. */
import { pushNotification, setNotificationHooks, setUpdateNotices } from "./notifications.js";
import { TELEMETRY_HISTORY_POLL_MS } from "./telemetry_config.js";

let ctx = {
  api: async () => null,
  showToast: () => {},
  refreshLibrary: async () => {},
  reloadAll: () => window.location.reload(),
};
let overview = null;
let historyState = { series: "cpu", window: 900, timer: null };
let wizardState = { step: 1, status: null, selectedModel: "" };
let enginesTimer = null;

const SERIES_FROM_CANVAS = { cpu: "cpu", gpu: "gpu", vram: "vram", ram: "ram", pp: "pp", tps: "tg" };
const SERIES_LABEL = { cpu: "CPU %", ram: "RAM %", gpu: "GPU %", vram: "VRAM %", pp: "pp tok/s", tg: "tg tok/s" };
const PERCENT_SERIES = new Set(["cpu", "ram", "gpu", "vram"]);

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function toast(message, kind = "info", detail = "", options) {
  ctx.showToast(message, kind, detail, options);
}

function openModal(id) {
  const modal = $(id);
  if (!modal) return;
  modal.hidden = false;
  const focusable = modal.querySelector("input, select, textarea, button:not([data-close-notes]):not([data-close-history]):not([data-close-reset])");
  focusable?.focus?.();
}

function closeModal(id) {
  const modal = $(id);
  if (modal) modal.hidden = true;
}

/* ------------------------------------------------------------------------------------------ */
/* Release notes modal                                                                        */
/* ------------------------------------------------------------------------------------------ */
function notesPlainText(text) {
  let value = String(text || "");
  value = value.replace(/<\s*br\s*\/?\s*>/gi, "\n");
  value = value.replace(/<\s*\/\s*(p|div|h[1-6]|tr|table|section|article|header|footer|blockquote)\s*>/gi, "\n");
  value = value.replace(/<\s*li\b[^>]*>/gi, "\n- ");
  value = value.replace(/<\s*\/\s*li\s*>/gi, "\n");
  value = value.replace(/<\s*a\b[^>]*href\s*=\s*["']([^"']+)["'][^>]*>([\s\S]*?)<\s*\/\s*a\s*>/gi, (_, href, label) => {
    const name = String(label || "").replace(/<[^>]+>/g, "").trim();
    return name && name !== href ? `${name} (${href})` : href;
  });
  value = value.replace(/<\s*img\b[^>]*alt\s*=\s*["']([^"']*)["'][^>]*>/gi, "$1");
  value = value.replace(/<[^>]+>/g, "");
  value = value.replace(/&nbsp;/gi, " ").replace(/&amp;/gi, "&").replace(/&lt;/gi, "<").replace(/&gt;/gi, ">").replace(/&quot;/gi, '"').replace(/&#39;/gi, "'");
  return value.replace(/\n{3,}/g, "\n\n").trim();
}

function renderNotes(container, text) {
  container.replaceChildren();
  const lines = notesPlainText(text).split(/\r?\n/);
  let list = null;
  lines.forEach((raw) => {
    const line = raw.trim();
    if (!line) {
      list = null;
      return;
    }
    const bullet = line.match(/^(?:[-*•]|\d+\.)\s+(.*)$/);
    if (bullet) {
      if (!list) {
        list = el("ul", "release-notes-list");
        container.append(list);
      }
      list.append(el("li", "", bullet[1]));
      return;
    }
    list = null;
    container.append(el("p", "", line));
  });
  if (!container.childElementCount) container.append(el("p", "hint", "No release notes were published for this update."));
}

function renderEngineUpdates(rows) {
  const box = $("engine-updates");
  if (!box) return;
  box.replaceChildren();
  rows.forEach((row) => {
    const section = document.createElement("section");
    section.className = "settings-subsection radar-update";
    const job = row.job || {};
    const checked = row.checked_at ? ` · ${row.name || row.id || "engine"} checked ${row.checked_at}` : "";
    const installed = row.is_installed === true || (row.is_installed !== false && Boolean(row.installed));
    const latest = row.error ? row.error : (row.latest ? `${row.latest}${row.update_available ? "" : " · up to date"}` : "Not checked yet");
    const why = (!installed && (row.problems || []).length) ? ` ${(row.problems || []).join(" ")}` : (!row.can_update && installed ? ` ${(row.problems || []).join(" ")}` : "");
    const prep = row.prepare_again && String(row.prepare_again).includes("after this Strata update") ? ` ${row.prepare_again}` : "";
    const rebuild = row.update_available && row.rebuild_note ? ` ${row.rebuild_note}` : "";
    const progress = job.state === "running" ? ` ${job.stage || "Updating"}… ${job.progress || 0}%` : "";
    const installLabel = row.install_label || "Install";
    const canInstall = row.can_install !== false && !(row.problems || []).length;
    section.innerHTML = `<h3>${row.name}</h3>
      <dl class="meta-list updates-meta">
        <div><dt>Installed version</dt><dd>${installed ? (row.installed || "Installed, version unknown") : "Not installed"}</dd></div>
        <div><dt>Latest available</dt><dd class="update-line"><span>${latest}</span>${row.update_available ? ' <span class="pill update-pill">Update available</span>' : ""}</dd></div>
        <div><dt>Last checked</dt><dd>${row.checked_at || "Not checked yet"}</dd></div>
      </dl>
      <div class="btn-row">
        <button type="button" class="btn btn-accent-outline" data-engine-check="${row.id}">Check for updates</button>
        <button type="button" class="btn btn-ghost btn-compact info-btn" data-engine-notes="${row.id}" ${row.latest ? "" : "hidden"}>Info</button>
        <button type="button" class="btn btn-accent" data-engine-install="${row.id}" ${!installed && canInstall && job.state !== "running" ? "" : "hidden"}>${installLabel} ${row.name}</button>
        <button type="button" class="btn btn-accent" data-engine-apply="${row.id}" ${row.update_available && row.can_update && job.state !== "running" ? "" : "hidden"}>Update ${row.name}</button>
        <button type="button" class="btn btn-ghost" data-engine-rollback="${row.id}" ${row.rollback_available ? "" : "hidden"}>Rollback ${row.name}</button>
      </div>
      <p class="hint">${why}${prep}${rebuild}${progress}${checked}</p>`;
    box.append(section);
  });
  box.querySelectorAll("[data-engine-notes]").forEach((btn) => btn.addEventListener("click", () => openReleaseNotes(btn.dataset.engineNotes)));
  box.querySelectorAll("[data-engine-check]").forEach((btn) => btn.addEventListener("click", () => checkEngineUpdate(btn.dataset.engineCheck)));
  box.querySelectorAll("[data-engine-install]").forEach((btn) => btn.addEventListener("click", () => installListedEngine(btn.dataset.engineInstall)));
  box.querySelectorAll("[data-engine-apply]").forEach((btn) => btn.addEventListener("click", () => applyEngineUpdate(btn.dataset.engineApply)));
  box.querySelectorAll("[data-engine-rollback]").forEach((btn) => btn.addEventListener("click", () => rollbackEngine(btn.dataset.engineRollback)));
  if (rows.some((row) => (row.job || {}).state === "running")) {
    setTimeout(() => loadOverview().catch(() => {}), 1500);
  }
}

async function checkEngineUpdate(name) {
  try {
    await ctx.api(`/api/updates/engines/${name}/check`, { method: "POST", body: "{}" });
    await loadOverview();
  } catch (error) {
    toast(error.message || `Could not check ${name}.`, "error");
  }
}

async function installListedEngine(name) {
  try {
    const path = name === "basalt" ? "/api/basalt/install" : `/api/engines/${name}/install`;
    const row = (overview?.engines || []).find((item) => item.id === name) || {};
    const query = name === "strata" && row.engine_choice === "build" ? "?source_build=true" : "";
    await ctx.api(`${path}${query}`, { method: "POST", body: "{}" });
    await loadOverview();
  } catch (error) {
    toast(error.message || `Could not install ${name}.`, "error");
  }
}

async function applyEngineUpdate(name) {
  try {
    await ctx.api(`/api/updates/engines/${name}/apply`, { method: "POST", body: "{}" });
    await loadOverview();
  } catch (error) {
    toast(error.message || `Could not update ${name}.`, "error");
  }
}

async function rollbackEngine(name) {
  try {
    await ctx.api(`/api/updates/engines/${name}/rollback`, { method: "POST", body: "{}" });
    await loadOverview();
  } catch (error) {
    toast(error.message || `Could not roll back ${name}.`, "error");
  }
}

export function openReleaseNotes(component) {
  const engine = (overview?.engines || []).find((row) => row.id === component || row.name === component);
  if (engine) {
    const title = $("notes-modal-title");
    const sub = $("notes-modal-sub");
    const body = $("notes-modal-body");
    const link = $("notes-modal-link");
    const update = $("notes-modal-update");
    title.textContent = `What's Changed · ${engine.name}`;
    sub.textContent = `${engine.installed || "installed"} → ${engine.latest || "?"}`;
    renderNotes(body, engine.notes);
    link.hidden = !engine.html_url;
    if (engine.html_url) link.href = engine.html_url;
    update.hidden = !engine.update_available || !engine.can_update;
    update.onclick = () => applyEngineUpdate(engine.id);
    openModal("notes-modal");
    return;
  }
  const isAnvil = component === "anvil" || component === "Anvil-LLM";
  const data = overview || {};
  const title = $("notes-modal-title");
  const sub = $("notes-modal-sub");
  const body = $("notes-modal-body");
  const link = $("notes-modal-link");
  const update = $("notes-modal-update");
  if (!body) return;
  if (component === "radar" || component === "GGUF-Radar") {
    const radar = data.radar || {};
    const latest = radar.latest || {};
    title.textContent = "What's Changed · GGUF-Radar";
    sub.textContent = `${(radar.installed || {}).version || "built-in rules"} → ${latest.version || "?"} · by @Root0ne (MIT)`;
    renderNotes(body, latest.notes || (latest.commits || []).map((c) => `• ${c}`).join("\n") || radar.message);
    link.hidden = !latest.html_url;
    if (latest.html_url) link.href = latest.html_url;
    update.hidden = !radar.update_available;
    update.onclick = () => applyUpdate({ component: "GGUF-Radar" });
    openModal("notes-modal");
    return;
  }
  if (isAnvil) {
    const anvil = data.anvil || {};
    title.textContent = "What's Changed · Anvil-LLM";
    sub.textContent = anvil.latest_version ? `v${anvil.current_version} → v${anvil.latest_version}` : `v${anvil.current_version || ""}`;
    renderNotes(body, anvil.notes || (anvil.commits || []).map((c) => `• ${c}`).join("\n") || anvil.message);
    link.hidden = !anvil.html_url;
    if (anvil.html_url) link.href = anvil.html_url;
    update.hidden = !anvil.update_available;
    update.onclick = () => applyUpdate({ component: "Anvil-LLM" });
  } else {
    const llama = data.llama_update || {};
    const release = data.release || {};
    title.textContent = "What's Changed · llama.cpp";
    sub.textContent = release.tag ? `${llama.current || "Not installed"} → ${release.tag}${release.stable_tag ? ` (${release.stable_tag})` : ""}` : "";
    renderNotes(body, release.notes);
    link.hidden = !release.html_url;
    if (release.html_url) link.href = release.html_url;
    update.hidden = !llama.update_available;
    update.onclick = () => applyUpdate({ component: "llama.cpp" });
  }
  openModal("notes-modal");
}

/* ------------------------------------------------------------------------------------------ */
/* Updates + Auto-Updates                                                                     */
/* ------------------------------------------------------------------------------------------ */
export function applyOverview(payload) {
  if (!payload) return;
  overview = { ...(overview || {}), ...payload };
  const data = overview;
  applyChannels(data.channels);
  const release = data.release || {};
  const llama = data.llama_update || {};
  const anvil = data.anvil || {};
  const notesBtn = $("updates-notes-btn");
  if (notesBtn) notesBtn.hidden = !release.tag;
  const llamaPill = $("llama-update-pill");
  if (llamaPill) llamaPill.hidden = !llama.update_available;
  const llamaApply = $("llama-apply");
  if (llamaApply) llamaApply.hidden = !llama.update_available;
  const latest = $("anvil-latest");
  if (latest) {
    if (anvil.latest_version) latest.textContent = `v${anvil.latest_version}${anvil.update_available ? "" : " · up to date"}`;
    else latest.textContent = anvil.status === "not-checked" || !anvil.status ? "Not checked yet" : (anvil.status === "private" ? "Private repo — token needed" : anvil.status === "offline" ? "Offline" : "Unknown");
  }
  const anvilPill = $("anvil-update-pill");
  if (anvilPill) anvilPill.hidden = !anvil.update_available;
  const anvilNotes = $("anvil-notes-btn");
  if (anvilNotes) anvilNotes.hidden = !(anvil.notes || (anvil.commits || []).length);
  const anvilApply = $("anvil-apply");
  if (anvilApply) anvilApply.hidden = !anvil.update_available;
  const anvilRollback = $("anvil-rollback");
  if (anvilRollback) {
    const rb = anvil.rollback || {};
    anvilRollback.hidden = !(rb.available || anvil.backup_available);
    anvilRollback.textContent = rb.version ? `Rollback Anvil-LLM to v${rb.version}` : "Rollback Anvil-LLM";
  }
  const hint = $("anvil-status-hint");
  if (hint) {
    const checked = anvil.checked_at ? ` · checked ${anvil.checked_at}` : "";
    hint.textContent = anvil.message ? `Anvil-LLM (${anvil.repo || ""}@${anvil.branch || "main"}): ${anvil.message}${checked}` : "";
  }
  applySchedule(data.schedule);
  renderEngineUpdates(data.engines || []);
  setUpdateNotices(data.notices || []);
  window.dispatchEvent(new CustomEvent("anvil:overview", { detail: data }));
}

function applySchedule(schedule) {
  if (!schedule) return;
  const set = (id, fn) => {
    const node = $(id);
    if (node) fn(node);
  };
  set("auto-update-enabled", (n) => { n.checked = Boolean(schedule.enabled); });
  set("auto-update-day", (n) => { n.value = schedule.day || "sun"; });
  set("auto-update-time", (n) => { n.value = schedule.time || "03:00"; });
  set("auto-update-llama", (n) => { n.checked = schedule.llama !== false; });
  set("auto-update-anvil", (n) => { n.checked = schedule.anvil !== false; });
  set("auto-update-radar", (n) => { n.checked = schedule.radar !== false; });
  set("auto-update-strata", (n) => { n.checked = schedule.strata === true; });
  set("auto-update-qengine", (n) => { n.checked = schedule.qengine === true; });
  set("auto-update-basalt", (n) => { n.checked = schedule.basalt === true; });
  set("auto-update-next", (n) => {
    const parts = [];
    if (schedule.enabled && schedule.next_run) parts.push(`Next run: ${schedule.next_run} (${schedule.timezone || "server time"})`);
    else parts.push("Auto-updates are off.");
    if (schedule.last_run) parts.push(`Last run: ${schedule.last_run}`);
    const last = schedule.last_result;
    if (last) parts.push(`llama.cpp: ${last.llama || "skipped"} · GGUF-Radar: ${last.radar || "skipped"} · Anvil-LLM: ${last.anvil || "skipped"} · Strata: ${last.strata || "off"} · QEngine: ${last.qengine || "off"} · Basalt: ${last.basalt || "off"}`);
    n.textContent = parts.join(" · ");
  });
  ["auto-update-day", "auto-update-time", "auto-update-llama", "auto-update-anvil", "auto-update-radar", "auto-update-strata", "auto-update-qengine", "auto-update-basalt"].forEach((id) => {
    const node = $(id);
    if (node) node.disabled = !schedule.enabled;
  });
}

/* v1.5.6: update channels (Settings → Advanced → Update Channels). */
function applyChannels(channels) {
  if (!channels) return;
  [["llama", channels.llama || "stable"], ["anvil", channels.anvil || "stable"]].forEach(([kind, value]) => {
    document.querySelectorAll(`[data-channel-${kind}]`).forEach((btn) => {
      const on = btn.dataset[`channel${kind[0].toUpperCase()}${kind.slice(1)}`] === value;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-checked", on ? "true" : "false");
    });
  });
  const status = $("update-channels-status");
  if (status && !status.dataset.busy) {
    const llama = channels.llama === "nightly" ? "llama.cpp Nightly" : "llama.cpp Stable";
    const anvil = channels.anvil === "beta" ? `Anvil-LLM Beta (${channels.beta_branch || "beta"} branch)` : "Anvil-LLM Stable (main)";
    status.textContent = `Following ${llama} and ${anvil}.`;
  }
}

async function setChannel(kind, value) {
  const status = $("update-channels-status");
  if (kind === "llama" && value === "nightly" && !window.confirm("Switch llama.cpp to Nightly? Nightly builds land several times a day and can occasionally break. Rollback keeps the previous core.")) return;
  if (kind === "anvil" && value === "beta" && !window.confirm("Switch Anvil-LLM to Beta? Beta builds get new features earlier but are less tested. Every update still backs up your code and database, and Rollback stays available.")) return;
  try {
    if (status) {
      status.dataset.busy = "1";
      status.textContent = "Saving channel and checking for updates…";
    }
    const channels = await ctx.api("/api/updates/channels", { method: "POST", body: JSON.stringify({ [kind]: value }) });
    overview = { ...(overview || {}), channels };
    applyChannels(channels);
    await checkAllUpdates().catch(() => loadOverview().catch(() => {}));
    toast(`Update channel: ${kind === "llama" ? "llama.cpp" : "Anvil-LLM"} ${value[0].toUpperCase()}${value.slice(1)}.`, "success", "", { notify: false });
  } catch (error) {
    toast(error.message || "Could not change the update channel.", "error");
  } finally {
    if (status) delete status.dataset.busy;
    applyChannels(overview?.channels);
  }
}

function bindChannels() {
  document.querySelectorAll("[data-channel-llama]").forEach((btn) => btn.addEventListener("click", () => setChannel("llama", btn.dataset.channelLlama)));
  document.querySelectorAll("[data-channel-anvil]").forEach((btn) => btn.addEventListener("click", () => setChannel("anvil", btn.dataset.channelAnvil)));
}

export async function loadOverview() {
  const data = await ctx.api("/api/updates/overview");
  applyOverview(data);
  return data;
}

export async function checkAllUpdates() {
  const data = await ctx.api("/api/updates/check-all", { method: "POST", body: "{}" });
  applyOverview(data);
  return data;
}

async function saveSchedule() {
  const body = {
    enabled: $("auto-update-enabled")?.checked || false,
    day: $("auto-update-day")?.value || "sun",
    time: $("auto-update-time")?.value || "03:00",
    llama: $("auto-update-llama")?.checked !== false,
    anvil: $("auto-update-anvil")?.checked !== false,
    radar: $("auto-update-radar")?.checked !== false,
    strata: $("auto-update-strata")?.checked === true,
    qengine: $("auto-update-qengine")?.checked === true,
    basalt: $("auto-update-basalt")?.checked === true,
  };
  try {
    const schedule = await ctx.api("/api/updates/schedule", { method: "POST", body: JSON.stringify(body) });
    applyOverview({ schedule });
    toast(schedule.enabled ? `Auto-updates on · ${schedule.day === "daily" ? "daily" : schedule.day} at ${schedule.time}.` : "Auto-updates off.", "success", "", { notify: false });
  } catch (error) {
    toast(error.message || "Could not save the auto-update schedule.", "error");
  }
}

const UPDATE_POLL_MS = 1500;
const UPDATE_GRACE_MS = 3000;
const UPDATE_TIMEOUT_MS = 90000;
const UPDATE_RELOAD_PAUSE_MS = 600;
const UPDATE_STEP_IDS = ["download", "apply", "wait", "reload"];

let updatePollTimer = null;

function currentAppVersion() {
  const fromOverview = overview?.anvil?.current_version || overview?.app_version || "";
  const fromPill = ($("version-pill")?.textContent || "").replace(/^v/i, "").trim();
  return String(fromOverview || fromPill || "").replace(/^v/i, "").trim();
}

function setUpdateOverlayStep(stepId, statusText) {
  const idx = UPDATE_STEP_IDS.indexOf(stepId);
  document.querySelectorAll("#anvil-update-steps [data-update-step]").forEach((li) => {
    const i = UPDATE_STEP_IDS.indexOf(li.dataset.updateStep);
    li.classList.toggle("is-done", i >= 0 && idx >= 0 && i < idx);
    li.classList.toggle("is-current", li.dataset.updateStep === stepId);
    li.classList.toggle("is-pending", idx < 0 || i > idx);
  });
  const status = $("anvil-update-status");
  if (status && statusText) status.textContent = statusText;
  if (stepId === "reload" && statusText) {
    const reloadLi = document.querySelector('#anvil-update-steps [data-update-step="reload"]');
    if (reloadLi) reloadLi.textContent = statusText;
  }
}

function resetUpdateOverlayChrome() {
  const spinner = $("anvil-update-spinner");
  if (spinner) spinner.hidden = false;
  const err = $("anvil-update-error");
  if (err) {
    err.hidden = true;
    err.textContent = "";
  }
  const actions = $("anvil-update-actions");
  const reloadBtn = $("anvil-update-reload");
  const closeBtn = $("anvil-update-close");
  if (actions) actions.hidden = true;
  if (reloadBtn) reloadBtn.hidden = true;
  if (closeBtn) closeBtn.hidden = true;
  const dialog = document.querySelector("#anvil-update-overlay .anvil-update-dialog");
  if (dialog) {
    dialog.setAttribute("aria-busy", "true");
    dialog.classList.remove("is-error");
  }
  const reloadLi = document.querySelector('#anvil-update-steps [data-update-step="reload"]');
  if (reloadLi) reloadLi.textContent = "Back online — reloading…";
}

function openUpdateOverlay(title) {
  const overlay = $("anvil-update-overlay");
  if (!overlay) return;
  if (updatePollTimer) {
    clearTimeout(updatePollTimer);
    updatePollTimer = null;
  }
  overlay.hidden = false;
  overlay.dataset.locked = "true";
  const heading = $("anvil-update-title");
  if (heading) heading.textContent = title || "Updating Anvil-LLM";
  resetUpdateOverlayChrome();
  setUpdateOverlayStep("download", "Please keep this tab open while the update finishes.");
}

function failUpdateOverlay(message, { showReload = false } = {}) {
  const overlay = $("anvil-update-overlay");
  if (!overlay) return;
  overlay.dataset.locked = "false";
  const err = $("anvil-update-error");
  if (err) {
    err.hidden = false;
    err.textContent = message || "The update could not be applied.";
  }
  const actions = $("anvil-update-actions");
  const closeBtn = $("anvil-update-close");
  const reloadBtn = $("anvil-update-reload");
  if (actions) actions.hidden = false;
  if (closeBtn) closeBtn.hidden = false;
  if (reloadBtn) reloadBtn.hidden = !showReload;
  const spinner = $("anvil-update-spinner");
  if (spinner) spinner.hidden = true;
  const dialog = overlay.querySelector(".anvil-update-dialog");
  if (dialog) {
    dialog.setAttribute("aria-busy", "false");
    dialog.classList.add("is-error");
  }
}

function closeUpdateOverlay() {
  if (updatePollTimer) {
    clearTimeout(updatePollTimer);
    updatePollTimer = null;
  }
  const overlay = $("anvil-update-overlay");
  if (!overlay) return;
  overlay.hidden = true;
  overlay.dataset.locked = "false";
  resetUpdateOverlayChrome();
}

function showReloadFallback(keepPolling) {
  const actions = $("anvil-update-actions");
  const reloadBtn = $("anvil-update-reload");
  if (actions) actions.hidden = false;
  if (reloadBtn) reloadBtn.hidden = false;
  const status = $("anvil-update-status");
  if (status) status.textContent = "This is taking longer than expected. You can reload now, or wait a little longer.";
  const overlay = $("anvil-update-overlay");
  if (overlay) overlay.dataset.locked = "false";
  if (!keepPolling && updatePollTimer) {
    clearTimeout(updatePollTimer);
    updatePollTimer = null;
  }
}

function bindUpdateOverlay() {
  $("anvil-update-reload")?.addEventListener("click", () => {
    window.location.reload();
  });
  $("anvil-update-close")?.addEventListener("click", () => closeUpdateOverlay());
}

function finishUpdateReload(version) {
  const label = String(version || currentAppVersion() || "").replace(/^v/i, "");
  const message = label ? `Back online on v${label} — reloading…` : "Back online — reloading…";
  setUpdateOverlayStep("reload", message);
  const dialog = document.querySelector("#anvil-update-overlay .anvil-update-dialog");
  if (dialog) dialog.setAttribute("aria-busy", "false");
  setTimeout(() => window.location.reload(), UPDATE_RELOAD_PAUSE_MS);
}

async function waitForRestart(previousVersion, applyReturnedAt = Date.now(), timedOut = false) {
  setUpdateOverlayStep("wait", "Waiting for Anvil-LLM to come back online…");
  const poll = async () => {
    try {
      const res = await fetch(`/api/health?t=${Date.now()}`, { cache: "no-store" });
      if (res.ok) {
        const data = await res.json().catch(() => ({}));
        const version = String(data.version || "").replace(/^v/i, "").trim();
        const prev = String(previousVersion || "").replace(/^v/i, "").trim();
        const changed = Boolean(version && prev && version !== prev);
        const graceElapsed = Date.now() - applyReturnedAt >= UPDATE_GRACE_MS;
        if (changed || graceElapsed) {
          finishUpdateReload(version || prev);
          return;
        }
      }
    } catch {
      /* still restarting */
    }
    if (Date.now() - applyReturnedAt >= UPDATE_TIMEOUT_MS) {
      if (!timedOut) showReloadFallback(true);
      timedOut = true;
    }
    updatePollTimer = setTimeout(poll, UPDATE_POLL_MS);
  };
  updatePollTimer = setTimeout(poll, 0);
}

async function runAnvilSelfUpdate({ url, body, title, confirmMessage, successVerb }) {
  if (!window.confirm(confirmMessage)) return;
  closeModal("notes-modal");
  const previousVersion = currentAppVersion();
  openUpdateOverlay(title);
  setUpdateOverlayStep("download", "Downloading update & backing up database/code");
  try {
    const data = await ctx.api(url, { method: "POST", body });
    setUpdateOverlayStep("apply", "Applying update & restarting Anvil-LLM service (running llama-server instances stay online and re-attach)");
    if (data?.restarting) {
      waitForRestart(previousVersion, Date.now());
      return;
    }
    const toVersion = data?.to_version ? `v${data.to_version}` : "the new version";
    failUpdateOverlay(`Anvil-LLM ${successVerb} ${toVersion}, but the service did not restart automatically. Restart the Anvil-LLM service (llm-dash.service), then reload this page.`, { showReload: true });
  } catch (error) {
    failUpdateOverlay(error.message || "Could not update Anvil-LLM.");
  }
}

async function applyUpdate(notice) {
  if (["Strata", "QEngine", "Basalt"].includes(notice?.component)) {
    const row = (overview?.engines || []).find((item) => item.name === notice.component);
    if (row) await applyEngineUpdate(row.id);
    return;
  }
  if (notice?.component === "GGUF-Radar") {
    window.dispatchEvent(new CustomEvent("anvil:radar-apply"));
    return;
  }
  const isAnvil = notice?.component === "Anvil-LLM";
  if (isAnvil) {
    await runAnvilSelfUpdate({
      url: "/api/updates/anvil/apply",
      body: JSON.stringify({ restart: true, restart_servers: true }),
      title: "Updating Anvil-LLM",
      confirmMessage: "Update Anvil-LLM now? The dashboard backs up its code and database, applies the update, and restarts the service. Running llama-server instances stay online and re-attach automatically (llama.cpp core updates still restart them).",
      successVerb: "updated to",
    });
    return;
  }
  if (!window.confirm("Update the llama.cpp core now? Running llama-server instances stop, the core is swapped (the previous core is kept for Rollback), then they restart.")) return;
  closeModal("notes-modal");
  try {
    const data = await ctx.api("/api/updates/core/apply", { method: "POST", body: JSON.stringify({ restart: true, restart_servers: true }) });
    toast("llama.cpp core updated.", "success", data.restarted?.length ? `Restarted ${data.restarted.length} server(s).` : "", { notify: true });
    await loadOverview().catch(() => {});
  } catch (error) {
    toast(error.message || "Could not update llama.cpp core.", "error");
  }
}

async function rollbackAnvil() {
  const info = overview?.anvil?.rollback || {};
  const target = info.version ? `v${info.version}${info.commit ? ` (${info.commit})` : ""}` : "the code backup taken before the last self-update";
  await runAnvilSelfUpdate({
    url: "/api/updates/anvil/rollback",
    body: "{}",
    title: "Rolling back Anvil-LLM",
    confirmMessage: `Roll Anvil-LLM back to ${target}? The service restarts afterwards.`,
    successVerb: "rolled back to",
  });
}

async function saveToken(clear = false) {
  const input = $("anvil-token");
  const token = clear ? "" : (input?.value || "").trim();
  if (!clear && !token) return;
  try {
    await ctx.api("/api/updates/anvil/token", { method: "POST", body: JSON.stringify({ token }) });
    if (input) input.value = "";
    toast(clear ? "GitHub token removed." : "GitHub token saved.", "success", "", { notify: false });
    await ctx.api("/api/updates/anvil/check", { method: "POST", body: "{}" }).catch(() => null);
    await loadOverview();
  } catch (error) {
    toast(error.message || "Could not save the token.", "error");
  }
}

function bindUpdates() {
  document.querySelectorAll("[data-notes-for]").forEach((btn) => {
    btn.addEventListener("click", (event) => {
      event.preventDefault();
      openReleaseNotes(btn.dataset.notesFor);
    });
  });
  $("llama-apply")?.addEventListener("click", () => applyUpdate({ component: "llama.cpp" }));
  $("anvil-apply")?.addEventListener("click", () => applyUpdate({ component: "Anvil-LLM" }));
  $("anvil-rollback")?.addEventListener("click", () => rollbackAnvil());
  $("anvil-token-save")?.addEventListener("click", () => saveToken(false));
  $("anvil-token-clear")?.addEventListener("click", () => saveToken(true));
  ["auto-update-enabled", "auto-update-day", "auto-update-time", "auto-update-llama", "auto-update-anvil", "auto-update-radar", "auto-update-strata", "auto-update-qengine", "auto-update-basalt"].forEach((id) => {
    $(id)?.addEventListener("change", () => {
      if (id === "auto-update-enabled") applySchedule({ ...(overview?.schedule || {}), enabled: $(id).checked });
      saveSchedule();
    });
  });
  setNotificationHooks({
    onUpdateInfo: (notice) => openReleaseNotes(["Strata", "QEngine", "Basalt"].includes(notice.component) ? notice.component : notice.component === "Anvil-LLM" ? "anvil" : notice.component === "GGUF-Radar" ? "radar" : "llama"),
    onUpdateApply: (notice) => applyUpdate(notice),
  });
}

/* ------------------------------------------------------------------------------------------ */
/* Telemetry history                                                                          */
/* ------------------------------------------------------------------------------------------ */
function formatValue(series, value) {
  const n = Number(value) || 0;
  return PERCENT_SERIES.has(series) ? `${n.toFixed(1)}%` : `${n.toFixed(1)} tok/s`;
}

function formatClock(ts) {
  if (!ts) return "";
  return new Date(ts * 1000).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
}

export function buildHistorySvg(points, series, { width = 640, height = 220 } = {}) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "history-svg");
  svg.setAttribute("role", "img");
  const values = points.map((p) => Number(p[series]) || 0);
  const pad = { l: 44, r: 10, t: 12, b: 24 };
  const w = width - pad.l - pad.r;
  const h = height - pad.t - pad.b;
  let max = PERCENT_SERIES.has(series) ? 100 : Math.max(10, ...values) * 1.1;
  if (PERCENT_SERIES.has(series) && Math.max(0, ...values) < 25) max = Math.max(10, Math.ceil(Math.max(...values, 1) / 5) * 5 + 5);
  svg.setAttribute("aria-label", `${SERIES_LABEL[series]} history, ${points.length} samples`);
  for (let i = 0; i <= 4; i += 1) {
    const y = pad.t + (h * i) / 4;
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", pad.l);
    line.setAttribute("x2", width - pad.r);
    line.setAttribute("y1", y);
    line.setAttribute("y2", y);
    line.setAttribute("class", "history-grid");
    svg.append(line);
    const label = document.createElementNS(ns, "text");
    label.setAttribute("x", pad.l - 6);
    label.setAttribute("y", y + 4);
    label.setAttribute("text-anchor", "end");
    label.setAttribute("class", "history-axis");
    const v = max - (max * i) / 4;
    label.textContent = PERCENT_SERIES.has(series) ? `${Math.round(v)}%` : v.toFixed(v >= 100 ? 0 : 1);
    svg.append(label);
  }
  if (points.length) {
    const t0 = points[0].ts;
    const t1 = points[points.length - 1].ts;
    const span = Math.max(1, t1 - t0);
    const xy = points.map((p) => {
      const x = pad.l + (points.length === 1 ? w : ((p.ts - t0) / span) * w);
      const y = pad.t + h - (Math.min(max, Number(p[series]) || 0) / max) * h;
      return [x, y];
    });
    const d = xy.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const area = document.createElementNS(ns, "path");
    area.setAttribute("d", `${d} L${xy[xy.length - 1][0].toFixed(1)},${pad.t + h} L${xy[0][0].toFixed(1)},${pad.t + h} Z`);
    area.setAttribute("class", "history-area");
    svg.append(area);
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    path.setAttribute("class", "history-line");
    svg.append(path);
    [[t0, "start"], [t1, "end"]].forEach(([ts, anchor]) => {
      const text = document.createElementNS(ns, "text");
      text.setAttribute("x", anchor === "start" ? pad.l : width - pad.r);
      text.setAttribute("y", height - 6);
      text.setAttribute("text-anchor", anchor);
      text.setAttribute("class", "history-axis");
      text.textContent = formatClock(ts);
      svg.append(text);
    });
    const cursor = document.createElementNS(ns, "line");
    cursor.setAttribute("class", "history-cursor");
    cursor.setAttribute("y1", pad.t);
    cursor.setAttribute("y2", pad.t + h);
    cursor.style.display = "none";
    const dot = document.createElementNS(ns, "circle");
    dot.setAttribute("r", "3.5");
    dot.setAttribute("class", "history-dot");
    dot.style.display = "none";
    const readout = document.createElementNS(ns, "text");
    readout.setAttribute("class", "history-readout");
    readout.setAttribute("y", pad.t + 12);
    svg.append(cursor, dot, readout);
    const move = (clientX) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const x = ((clientX - rect.left) / rect.width) * width;
      let best = 0;
      xy.forEach(([px], i) => {
        if (Math.abs(px - x) < Math.abs(xy[best][0] - x)) best = i;
      });
      const [px, py] = xy[best];
      cursor.setAttribute("x1", px);
      cursor.setAttribute("x2", px);
      cursor.style.display = "";
      dot.setAttribute("cx", px);
      dot.setAttribute("cy", py);
      dot.style.display = "";
      readout.setAttribute("x", Math.min(width - pad.r - 4, Math.max(pad.l + 4, px + 6)));
      readout.setAttribute("text-anchor", px > width * 0.7 ? "end" : "start");
      readout.textContent = `${formatValue(series, points[best][series])} · ${formatClock(points[best].ts)}`;
    };
    svg.addEventListener("pointermove", (event) => move(event.clientX));
    svg.addEventListener("pointerleave", () => {
      cursor.style.display = "none";
      dot.style.display = "none";
      readout.textContent = "";
    });
  }
  return svg;
}

async function refreshHistory() {
  const chart = $("history-chart");
  if (!chart) return;
  const gpu = document.getElementById("telemetry-gpu")?.value || "all";
  try {
    const data = await ctx.api(`/api/telemetry/history?window=${historyState.window}&series=${historyState.series}&gpu=${encodeURIComponent(gpu)}&max_points=480`);
    const points = data.points || [];
    chart.replaceChildren(buildHistorySvg(points, historyState.series));
    const stats = (data.stats || {})[historyState.series] || {};
    document.querySelectorAll("#history-stats [data-stat]").forEach((dd) => {
      dd.textContent = formatValue(historyState.series, stats[dd.dataset.stat]);
    });
    const hint = $("history-hint");
    if (hint) {
      const minutes = Math.round((data.window_seconds || 0) / 60);
      hint.textContent = data.sample_count
        ? `${data.sample_count} samples over the last ${minutes} min · ~${data.sample_interval_seconds || 1}s resolution · history keeps up to ${Math.round((data.max_window_seconds || 7200) / 3600)}h since the service started.`
        : "Collecting samples… history fills in as the service runs.";
    }
  } catch (error) {
    chart.replaceChildren(el("p", "hint", error.message || "Could not load telemetry history."));
  }
}

export function openTelemetryHistory(series) {
  historyState.series = SERIES_LABEL[series] ? series : "cpu";
  const select = $("history-series");
  if (select) select.value = historyState.series;
  const sub = $("history-sub");
  if (sub) sub.textContent = SERIES_LABEL[historyState.series];
  openModal("telemetry-history-modal");
  refreshHistory();
  clearInterval(historyState.timer);
  historyState.timer = setInterval(() => {
    if ($("telemetry-history-modal")?.hidden) {
      clearInterval(historyState.timer);
      return;
    }
    if (document.visibilityState !== "visible") return;
    refreshHistory();
  }, TELEMETRY_HISTORY_POLL_MS);
}

function bindTelemetryHistory() {
  document.querySelectorAll("canvas.idle-chart[data-series]").forEach((canvas) => {
    const series = SERIES_FROM_CANVAS[canvas.dataset.series];
    const wrap = canvas.closest(".chart-wrap");
    if (!series || !wrap || wrap.dataset.historyBound) return;
    wrap.dataset.historyBound = "1";
    wrap.classList.add("is-history-link");
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "button");
    wrap.setAttribute("aria-label", `Open ${SERIES_LABEL[series]} history`);
    wrap.title = `Open ${SERIES_LABEL[series]} history`;
    wrap.addEventListener("click", () => openTelemetryHistory(series));
    wrap.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openTelemetryHistory(series);
      }
    });
  });
  document.querySelectorAll("#history-range [data-window]").forEach((btn) => {
    btn.addEventListener("click", () => {
      historyState.window = Number(btn.dataset.window) || 900;
      document.querySelectorAll("#history-range [data-window]").forEach((other) => {
        const active = other === btn;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-checked", active ? "true" : "false");
      });
      refreshHistory();
    });
  });
  $("history-series")?.addEventListener("change", (event) => {
    historyState.series = event.target.value;
    const sub = $("history-sub");
    if (sub) sub.textContent = SERIES_LABEL[historyState.series];
    refreshHistory();
  });
}

/* ------------------------------------------------------------------------------------------ */
/* Network drives                                                                             */
/* ------------------------------------------------------------------------------------------ */
function renderMounts(data) {
  const system = $("system-mounts");
  const managed = $("managed-mounts");
  if (!system || !managed) return;
  system.replaceChildren();
  managed.replaceChildren();
  (data.system || []).forEach((item) => {
    const row = el("div", "mount-row is-system");
    const main = el("div", "mount-main");
    main.append(el("strong", "", item.mount_point), el("span", "hint", `${item.fstype}${item.read_only ? " · read-only" : ""} · system-managed`));
    const pill = el("span", "pill location-pill is-nas", "SYSTEM");
    pill.title = "Managed by the host (e.g. /etc/fstab) — Anvil-LLM never changes it";
    row.append(main, pill);
    system.append(row);
  });
  if (!(data.managed || []).length) {
    managed.append(el("p", "hint", "No network drives mounted by Anvil-LLM yet."));
  }
  (data.managed || []).forEach((item) => {
    const row = el("div", "mount-row");
    const main = el("div", "mount-main");
    const source = item.protocol === "smb" ? `//${item.host}/${item.share}` : `${item.host}:${item.share}`;
    main.append(
      el("strong", "", `${item.name} → ${item.mount_point}`),
      el("span", "hint", `${item.protocol.toUpperCase()} ${source}${item.read_only ? " · read-only" : " · read-write"}${item.guest ? " · guest" : item.username ? ` · ${item.username}` : ""}`),
    );
    const state = el("span", `pill ${item.mounted ? "is-live" : ""}`, item.mounted ? "Mounted" : "Not mounted");
    const actions = el("div", "mount-actions");
    if (!item.mounted) {
      const remount = el("button", "btn btn-ghost btn-compact", "Mount");
      remount.type = "button";
      remount.addEventListener("click", async () => {
        try {
          await ctx.api(`/api/storage/mounts/${encodeURIComponent(item.name)}/remount`, { method: "POST", body: "{}" });
          toast(`Mounted ${item.name}.`, "success");
          loadMounts();
          ctx.refreshLibrary().catch(() => {});
        } catch (error) {
          toast(error.message || "Mount failed.", "error");
        }
      });
      actions.append(remount);
    }
    const remove = el("button", "btn btn-danger btn-compact", "Unmount & Remove");
    remove.type = "button";
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Unmount ${item.mount_point} and remove it from Anvil-LLM? Files on the share are not touched.`)) return;
      try {
        await ctx.api(`/api/storage/mounts/${encodeURIComponent(item.name)}`, { method: "DELETE" });
        toast(`Removed ${item.name}.`, "success");
        loadMounts();
        ctx.refreshLibrary().catch(() => {});
      } catch (error) {
        toast(error.message || "Unmount failed.", "error");
      }
    });
    actions.append(remove);
    row.append(main, state, actions);
    managed.append(row);
  });
  const point = $("mount-point");
  if (point && !point.value) point.placeholder = `${data.mount_root || "/mnt/anvil-mounts"}/${$("mount-name")?.value || "<name>"}`;
}

async function loadMounts() {
  try {
    renderMounts(await ctx.api("/api/storage/mounts"));
  } catch {
    /* optional card */
  }
}

function syncMountForm() {
  const protocol = $("mount-protocol")?.value || "smb";
  const guest = $("mount-guest")?.checked;
  const guestField = $("mount-guest-field");
  if (guestField) guestField.hidden = protocol !== "smb";
  const creds = $("mount-credentials");
  if (creds) creds.hidden = protocol !== "smb" || guest;
  const share = $("mount-share");
  if (share) share.placeholder = protocol === "smb" ? "general/AI/models" : "/export/models";
  const point = $("mount-point");
  if (point) point.placeholder = `/mnt/anvil-mounts/${$("mount-name")?.value || "<name>"}`;
}

async function submitMount(event) {
  event.preventDefault();
  const body = {
    name: $("mount-name").value.trim(),
    protocol: $("mount-protocol").value,
    host: $("mount-host").value.trim(),
    share: $("mount-share").value.trim(),
    mount_point: $("mount-point").value.trim() || null,
    read_only: $("mount-readonly").checked,
    guest: $("mount-guest").checked,
    username: $("mount-username").value.trim() || null,
    password: $("mount-password").value || null,
  };
  const btn = $("mount-submit");
  if (btn) btn.disabled = true;
  try {
    const data = await ctx.api("/api/storage/mounts", { method: "POST", body: JSON.stringify(body) });
    $("mount-password").value = "";
    renderMounts(data);
    toast(`Mounted ${body.name} at ${data.mount?.mount_point}.`, "success", "Added to the Library scan folders.", { notify: true });
    ctx.refreshLibrary().catch(() => {});
  } catch (error) {
    toast(error.message || "Mount failed.", "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function bindMounts() {
  $("mount-form")?.addEventListener("submit", submitMount);
  ["mount-protocol", "mount-guest", "mount-name"].forEach((id) => $(id)?.addEventListener("input", syncMountForm));
  $("mount-protocol")?.addEventListener("change", syncMountForm);
  $("mount-guest")?.addEventListener("change", syncMountForm);
  syncMountForm();
}

/* ------------------------------------------------------------------------------------------ */
/* Backup & restore                                                                           */
/* ------------------------------------------------------------------------------------------ */
const BACKUP_CATEGORIES = ["backend", "media", "servers", "presets", "storage", "marketplace", "switching", "chat_history"];

function selectedBackupCategories() {
  return [...document.querySelectorAll("#backup-categories [data-backup-cat]:checked")].map((el) => el.dataset.backupCat);
}

async function exportBackup() {
  const categories = selectedBackupCategories();
  if (!categories.length) {
    toast("Select at least one backup category.", "error");
    return;
  }
  try {
    const query = categories.length === BACKUP_CATEGORIES.length ? "" : `?categories=${encodeURIComponent(categories.join(","))}`;
    const res = await fetch(`/api/backup/export${query}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`Export failed (${res.status})`);
    const blob = await res.blob();
    const name = (res.headers.get("content-disposition") || "").match(/filename="([^"]+)"/)?.[1] || "anvil-llm-backup.json";
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    const status = $("backup-status");
    if (status) status.textContent = `Downloaded ${name}.`;
  } catch (error) {
    toast(error.message || "Could not export a backup.", "error");
  }
}

async function restoreBackup(file) {
  if (!file) return;
  const categories = selectedBackupCategories();
  if (!categories.length) {
    toast("Select at least one category to restore.", "error");
    return;
  }
  let text = "";
  let parsed = null;
  try {
    text = await file.text();
    parsed = JSON.parse(text);
    if (parsed?.format !== "anvil-llm-backup") throw new Error("This file is not an Anvil-LLM backup.");
  } catch (error) {
    toast(error.message || "That file is not valid JSON.", "error");
    return;
  }
  if (!window.confirm(`Restore ${file.name}? Selected categories replace the matching current data (a pre-restore snapshot is saved first).`)) return;
  try {
    const allSelected = categories.length === BACKUP_CATEGORIES.length;
    const body = allSelected ? text : JSON.stringify({ ...parsed, restore_categories: categories });
    const data = await ctx.api("/api/backup/restore", { method: "POST", body });
    const r = data.restored || {};
    const status = $("backup-status");
    if (status) status.textContent = `Restored ${r.servers || 0} server(s), ${r.settings || 0} setting(s), ${r.folders || 0} folder(s). Snapshot: ${data.pre_restore_snapshot || "n/a"}`;
    toast("Backup restored.", "success", "Reloading…", { notify: true });
    setTimeout(() => ctx.reloadAll(), 1500);
  } catch (error) {
    toast(error.message || "Restore failed.", "error");
  }
}

function bindBackup() {
  $("backup-export")?.addEventListener("click", exportBackup);
  $("backup-file")?.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    restoreBackup(file);
    event.target.value = "";
  });
}

/* ------------------------------------------------------------------------------------------ */
/* Factory reset                                                                              */
/* ------------------------------------------------------------------------------------------ */
function bindFactoryReset() {
  $("factory-reset-open")?.addEventListener("click", () => {
    const input = $("reset-confirm");
    if (input) input.value = "";
    const box = $("reset-remove-models");
    if (box) box.checked = false;
    const submit = $("reset-submit");
    if (submit) submit.disabled = true;
    openModal("factory-reset-modal");
    input?.focus();
  });
  $("reset-confirm")?.addEventListener("input", (event) => {
    const submit = $("reset-submit");
    if (submit) submit.disabled = event.target.value !== "RESET";
  });
  $("reset-submit")?.addEventListener("click", async () => {
    if ($("reset-confirm")?.value !== "RESET") return;
    const submit = $("reset-submit");
    submit.disabled = true;
    try {
      const data = await ctx.api("/api/system/factory-reset", {
        method: "POST",
        body: JSON.stringify({ confirm: "RESET", remove_local_models: Boolean($("reset-remove-models")?.checked) }),
      });
      closeModal("factory-reset-modal");
      Object.keys(localStorage).filter((key) => key.startsWith("llm-dash") || key.startsWith("anvil")).forEach((key) => localStorage.removeItem(key));
      const removed = data.models ? ` · removed ${data.models.removed} local model file(s)` : "";
      toast("Factory reset complete.", "success", `Snapshot: ${data.pre_reset_snapshot || "n/a"}${removed}`, { notify: false });
      setTimeout(() => window.location.reload(), 1500);
    } catch (error) {
      submit.disabled = false;
      toast(error.message || "Factory reset failed.", "error");
    }
  });
}

/* ------------------------------------------------------------------------------------------ */
/* First-run setup wizard                                                                     */
/* ------------------------------------------------------------------------------------------ */
function renderWizardStep() {
  const step = wizardState.step;
  const labels = ["Hardware", "Storage", "Password", "Model"];
  document.querySelectorAll("[data-wizard-step]").forEach((section) => {
    section.hidden = Number(section.dataset.wizardStep) !== step;
  });
  document.querySelectorAll("#wizard-steps li").forEach((li, index) => {
    li.classList.toggle("is-active", index + 1 === step);
    li.classList.toggle("is-done", index + 1 < step);
  });
  const label = $("wizard-step-label");
  if (label) label.textContent = `Step ${step} of 4 · ${labels[step - 1]}`;
  const back = $("wizard-back");
  if (back) back.disabled = step === 1;
  const next = $("wizard-next");
  if (next) next.textContent = step === 4 ? "Finish" : "Next";
  const err = $("wizard-error");
  if (err) err.hidden = true;
}

function fillWizard(status) {
  const hw = status.hardware || {};
  const list = $("wizard-hardware");
  if (list) {
    list.replaceChildren();
    const rows = [
      ["CPU", `${hw.cpu?.name || "Unknown"} · ${hw.cpu?.cores || "?"} cores / ${hw.cpu?.threads || "?"} threads`],
      ["Memory", hw.ram_gb ? `${hw.ram_gb} GB` : "Unknown"],
      ["GPU", (hw.gpus || []).map((g) => g.label || g.name).join(", ") || "None detected (CPU inference)"],
      ["Detected backend", String(hw.detected_backend || "cpu").toUpperCase()],
    ];
    rows.forEach(([dt, dd]) => {
      const div = el("div");
      div.append(el("dt", "", dt), el("dd", "", dd));
      list.append(div);
    });
  }
  const folder = $("wizard-models-folder");
  if (folder && !folder.value) folder.value = status.default_models_dir || "";
  const models = $("wizard-models");
  if (models) {
    models.replaceChildren();
    const none = el("label", "check-field wizard-model");
    const noneInput = document.createElement("input");
    noneInput.type = "radio";
    noneInput.name = "wizard-model";
    noneInput.value = "";
    noneInput.checked = true;
    none.append(noneInput, el("span", "", "Skip — I'll add models later"));
    models.append(none);
    (status.starter_models || []).forEach((item) => {
      const label = el("label", "check-field wizard-model");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "wizard-model";
      input.value = item.id;
      const fits = item.fits_vram !== false;
      input.disabled = !fits;
      const note = fits ? (item.note || "") : `${item.note || ""} Needs ${item.min_vram_gb} GB VRAM (this host has ${item.host_vram_gb ?? 0} GB).`;
      const text = el("span");
      text.append(el("strong", "", item.label), el("span", "hint", ` ${note}`));
      label.append(input, text);
      models.append(label);
    });
  }
  const userField = $("wizard-username");
  if (status.has_users && userField) {
    userField.disabled = true;
    $("wizard-password").disabled = true;
    userField.placeholder = "An admin account already exists";
  }
}

export async function openWizard() {
  try {
    wizardState.status = await ctx.api("/api/setup/status");
  } catch (error) {
    toast(error.message || "Could not load setup status.", "error");
    return;
  }
  wizardState.step = 1;
  fillWizard(wizardState.status);
  renderWizardStep();
  openModal("setup-wizard-modal");
}

function wizardError(message) {
  const err = $("wizard-error");
  if (err) {
    err.textContent = message;
    err.hidden = false;
  }
}

async function wizardNext() {
  const step = wizardState.step;
  if (step === 3) {
    const username = $("wizard-username")?.value.trim();
    const password = $("wizard-password")?.value || "";
    if (username && !$("wizard-username").disabled) {
      if (password.length < 8) {
        wizardError("Password must be at least 8 characters (or clear the username to skip).");
        return;
      }
      try {
        const data = await ctx.api("/api/auth/setup", {
          method: "POST",
          body: JSON.stringify({ username, password, login_required: Boolean($("wizard-login-required")?.checked) }),
        });
        $("wizard-username").disabled = true;
        $("wizard-password").disabled = true;
        $("wizard-password").value = "";
        const rec = $("wizard-recovery");
        if (rec && data?.recovery_key) {
          rec.hidden = false;
          rec.textContent = `Recovery key (save it now — shown once): ${data.recovery_key}`;
          return; // let the user copy the key, then press Next again
        }
      } catch (error) {
        wizardError(error.message || "Could not create the admin account.");
        return;
      }
    }
  }
  if (step < 4) {
    wizardState.step += 1;
    renderWizardStep();
    return;
  }
  await finishWizard(false);
}

async function finishWizard(skipped) {
  const body = skipped
    ? { skipped: true }
    : { models_folder: $("wizard-models-folder")?.value.trim() || null, gpu_backend: $("wizard-backend")?.value || null };
  try {
    await ctx.api("/api/setup/complete", { method: "POST", body: JSON.stringify(body) });
  } catch (error) {
    wizardError(error.message || "Could not finish setup.");
    return;
  }
  const choice = document.querySelector("input[name='wizard-model']:checked")?.value;
  const starter = (wizardState.status?.starter_models || []).find((item) => item.id === choice);
  closeModal("setup-wizard-modal");
  if (!skipped && starter) {
    if (starter.fits_vram === false) {
      toast(`${starter.label} needs ${starter.min_vram_gb} GB VRAM. Pick another model or add it later from the Marketplace.`, "error");
      return;
    }
    try {
      await ctx.api("/api/marketplace/downloads", {
        method: "POST",
        body: JSON.stringify({ repo_id: starter.repo_id, filename: starter.filename, target_folder: body.models_folder || "", source: "huggingface" }),
      });
      pushNotification({ title: `Downloading ${starter.filename}`, detail: starter.repo_id, kind: "info" });
    } catch (error) {
      toast(error.message || "Could not start the starter model download.", "error");
    }
  }
  toast(skipped ? "Setup skipped — re-run it any time from Settings." : "Setup complete. Welcome to Anvil-LLM!", "success", "", { notify: false });
  ctx.refreshLibrary().catch(() => {});
}

function bindWizard() {
  $("wizard-next")?.addEventListener("click", () => wizardNext());
  $("wizard-back")?.addEventListener("click", () => {
    if (wizardState.step > 1) {
      wizardState.step -= 1;
      renderWizardStep();
    }
  });
  $("wizard-skip")?.addEventListener("click", () => finishWizard(true));
  $("wizard-rerun")?.addEventListener("click", () => openWizard());
}

async function maybeShowWizard() {
  try {
    const status = await ctx.api("/api/setup/status");
    // Only a genuinely fresh install (no saved servers, no users, flag unset) auto-opens it.
    if (status?.show_wizard) {
      wizardState.status = status;
      wizardState.step = 1;
      fillWizard(status);
      renderWizardStep();
      openModal("setup-wizard-modal");
    }
  } catch {
    /* login gate or offline: never block the dashboard */
  }
}

/* ------------------------------------------------------------------------------------------ */
/* Multi-modal engines                                                                        */
/* ------------------------------------------------------------------------------------------ */
function applyEngines(data) {
  Object.entries(data || {}).forEach(([name, info]) => {
    const pill = document.querySelector(`[data-engine-status="${name}"]`);
    if (pill) {
      if (name === "embeddings") pill.textContent = info.ready ? "Ready" : "No server";
      else pill.textContent = info.ready ? "Ready" : info.installed ? "Needs model" : "Not installed";
      pill.classList.toggle("is-live", Boolean(info.ready));
      pill.classList.remove("is-running");
    }
    const msg = document.querySelector(`[data-engine-message="${name}"]`);
    if (msg) {
      const install = info.install && info.install.state && info.install.state !== "idle"
        ? ` · ${info.install.state === "running" ? `Downloading… ${info.install.progress || 0}%` : info.install.message}`
        : "";
      const where = info.binary && !info.plugin_backend ? ` · ${info.binary}` : "";
      msg.textContent = `${info.message || ""}${where}${install}`;
    }
    const cfgBox = document.querySelector(`[data-engine-config="${name}"]`);
    if (cfgBox && info.config) {
      cfgBox.querySelectorAll("[data-engine-field]").forEach((input) => {
        if (document.activeElement === input) return;
        input.value = info.config[input.dataset.engineField] || (input.tagName === "SELECT" ? input.options[0]?.value : "");
      });
      cfgBox.querySelectorAll("[data-engine-install]").forEach((btn) => {
        const action = btn.dataset.action;
        btn.hidden = action === "binary" ? !info.can_install_binary : !info.can_download_model;
        btn.disabled = info.install?.state === "running";
      });
    }
  });
  applyImageOverride(data?.image);
  applySttDevice(data?.stt);
  window.dispatchEvent(new CustomEvent("anvil:engines", { detail: data }));
  const running = Object.values(data || {}).some((info) => info?.install?.state === "running");
  clearTimeout(enginesTimer);
  if (running) enginesTimer = setTimeout(() => loadEngines(), 2000);
}

/* v1.5.6: while a diffusion server (Servers list) is running it serves every image request, so the
 * built-in Image Generation engine settings are greyed out with a note naming that server. */
export function imageOverrideServer(image) {
  const list = Array.isArray(image?.servers) ? image.servers : [];
  return list.find((item) => item?.status === "running") || null;
}

function applyImageOverride(image) {
  const panel = document.querySelector('[data-engine-panel="image"]');
  if (!panel) return;
  const active = imageOverrideServer(image);
  panel.classList.toggle("is-overridden", Boolean(active));
  let note = panel.querySelector("[data-engine-override]");
  if (!active) {
    note?.remove();
  } else {
    if (!note) {
      note = document.createElement("p");
      note.className = "hint engine-override-note";
      note.dataset.engineOverride = "image";
      note.setAttribute("role", "status");
      const anchor = panel.querySelector('[data-engine-message="image"]');
      if (anchor) anchor.after(note);
      else panel.querySelector(".engine-head")?.after(note);
    }
    note.textContent = `Images are being served by ${active.name || active.id}. These built-in settings are paused until that server stops.`;
  }
  panel.querySelectorAll('[data-engine-config="image"] input, [data-engine-config="image"] select, [data-engine-config="image"] button, [data-addon-install="image"]').forEach((el) => {
    if (active) {
      if (!el.dataset.overrideDisabled) el.dataset.overrideDisabled = el.disabled ? "keep" : "set";
      el.disabled = true;
    } else if (el.dataset.overrideDisabled) {
      if (el.dataset.overrideDisabled === "set") el.disabled = false;
      delete el.dataset.overrideDisabled;
    }
  });
}

/* v1.6.2k: Speech-to-Text CPU / GPU switch (whisper.cpp builds kept side by side). */
function applySttDevice(info) {
  const box = document.querySelector("[data-stt-device]");
  const dev = info?.stt_device;
  if (!box || !dev) return;
  const building = info.install?.state === "running";
  box.querySelectorAll("[data-stt-device-btn]").forEach((btn) => {
    const kind = btn.dataset.sttDeviceBtn;
    const active = dev.device === kind;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
    btn.disabled = building || (kind === "cuda" && !dev.cuda_available);
    btn.title = kind === "cuda" && !dev.cuda_available ? "No NVIDIA / CUDA GPU detected" : "";
  });
  const gpuField = box.querySelector("[data-stt-gpu-field]");
  const select = box.querySelector("[data-stt-gpu]");
  if (gpuField && select) {
    gpuField.hidden = !(dev.device === "cuda" && dev.gpus?.length);
    if (document.activeElement !== select) {
      select.replaceChildren(...(dev.gpus || []).map((g) => {
        const opt = document.createElement("option");
        opt.value = String(g.index);
        opt.textContent = g.label || "GPU " + g.index;
        return opt;
      }));
      select.value = String(dev.gpu_index);
    }
    select.disabled = building;
  }
  const rebuild = box.querySelector("[data-stt-rebuild]");
  if (rebuild) {
    rebuild.disabled = building || Boolean(dev.custom_binary);
    rebuild.textContent = "Rebuild " + (dev.device === "cuda" ? "GPU" : "CPU") + " build";
  }
  const note = box.querySelector("[data-stt-device-note]");
  if (note) {
    const parts = [];
    if (dev.custom_binary) parts.push("Using your custom binary; the switch only sets which GPU it can see.");
    else parts.push("CPU build: " + (dev.builds.cpu ? "ready" : "not built") + " · GPU build: " + (dev.builds.cuda ? "ready" : "not built"));
    if (dev.cuda_available && !dev.nvcc) parts.push(dev.nvcc_message);
    if (dev.notice) parts.push(dev.notice);
    note.textContent = parts.join(" · ");
    note.dataset.kind = dev.notice ? "error" : "";
  }
}

async function sttDeviceCall(path, body) {
  try {
    const info = await ctx.api("/api/engines/stt/" + path, { method: "POST", body: JSON.stringify(body) });
    applySttDevice(info);
    toast(path === "rebuild" ? "Rebuilding Speech-to-Text…" : "Speech-to-Text device saved.", "info", "Progress shows on the Speech-to-Text card.", { notify: false });
  } catch (error) {
    toast(error.message || "Could not change the Speech-to-Text device.", "error");
  }
  loadEngines();
}

function bindSttDevice() {
  const box = document.querySelector("[data-stt-device]");
  if (!box) return;
  box.querySelectorAll("[data-stt-device-btn]").forEach((btn) => btn.addEventListener("click", () => {
    const body = { device: btn.dataset.sttDeviceBtn };
    const select = box.querySelector("[data-stt-gpu]");
    if (body.device === "cuda" && select?.value !== "" && select) body.gpu_index = Number(select.value) || 0;
    sttDeviceCall("device", body);
  }));
  box.querySelector("[data-stt-gpu]")?.addEventListener("change", (event) => sttDeviceCall("device", { device: "cuda", gpu_index: Number(event.target.value) || 0 }));
  box.querySelector("[data-stt-rebuild]")?.addEventListener("click", () => sttDeviceCall("rebuild", {}));
}

async function loadEngines() {
  try {
    applyEngines(await ctx.api("/api/engines"));
  } catch {
    /* optional */
  }
}

async function saveEngine(name) {
  const box = document.querySelector(`[data-engine-config="${name}"]`);
  if (!box) return;
  const body = {};
  box.querySelectorAll("[data-engine-field]").forEach((input) => {
    body[input.dataset.engineField] = input.value.trim();
  });
  try {
    await ctx.api(`/api/engines/${name}/config`, { method: "POST", body: JSON.stringify(body) });
    toast("Engine settings saved.", "success", "", { notify: false });
    loadEngines();
  } catch (error) {
    toast(error.message || "Could not save engine settings.", "error");
  }
}

async function installEngine(name, action) {
  try {
    await ctx.api(`/api/engines/${name}/install`, { method: "POST", body: JSON.stringify({ action }) });
    toast("Download started.", "info", "Progress shows on the engine card.", { notify: false });
    loadEngines();
  } catch (error) {
    toast(error.message || "Could not start the download.", "error");
  }
}

function setResult(id, text, kind = "") {
  const node = $(id);
  if (!node) return;
  node.textContent = text;
  node.dataset.kind = kind;
}

function bindEngines() {
  bindSttDevice();
  $("engines-refresh")?.addEventListener("click", () => loadEngines());
  document.querySelectorAll("[data-engine-save]").forEach((btn) => btn.addEventListener("click", () => saveEngine(btn.dataset.engineSave)));
  document.querySelectorAll("[data-engine-install]").forEach((btn) => btn.addEventListener("click", () => installEngine(btn.dataset.engineInstall, btn.dataset.action)));
  $("embed-test-btn")?.addEventListener("click", async () => {
    setResult("embed-test-result", "Embedding…");
    try {
      const data = await ctx.api("/api/engines/embeddings/test", { method: "POST", body: JSON.stringify({ input: $("embed-test-input").value || "test" }) });
      setResult("embed-test-result", `${data.dimensions} dimensions from ${data.model} · [${(data.preview || []).map((v) => Number(v).toFixed(3)).join(", ")}, …]`, "ok");
    } catch (error) {
      setResult("embed-test-result", error.message || "Embedding failed.", "error");
    }
  });
  // v1.5.7: the Image Generation test box (prompt modes, img2img) lives in media.js.
  $("tts-test-btn")?.addEventListener("click", async () => {
    setResult("tts-test-result", "Synthesising…");
    try {
      const data = await ctx.api("/api/engines/tts/test", { method: "POST", body: JSON.stringify({ input: $("tts-test-input").value || "Hello" }) });
      const audio = $("tts-test-audio");
      audio.src = data.audio;
      audio.hidden = false;
      audio.play?.().catch(() => {});
      setResult("tts-test-result", `${Math.round((data.bytes || 0) / 1024)} KB ${data.media_type}`, "ok");
    } catch (error) {
      setResult("tts-test-result", error.message || "Speech synthesis failed.", "error");
    }
  });
  $("stt-test-btn")?.addEventListener("click", async () => {
    const file = $("stt-test-file")?.files?.[0];
    if (!file) {
      setResult("stt-test-result", "Choose an audio file first.", "error");
      return;
    }
    setResult("stt-test-result", "Transcribing…");
    const form = new FormData();
    form.append("file", file, file.name);
    form.append("response_format", "verbose_json");
    try {
      const res = await fetch("/api/engines/stt/test", { method: "POST", body: form });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Transcription failed (${res.status})`);
      setResult("stt-test-result", data.text || "(no speech detected)", "ok");
    } catch (error) {
      setResult("stt-test-result", error.message || "Transcription failed.", "error");
    }
  });
}

/* ------------------------------------------------------------------------------------------ */
function bindModals() {
  document.body.addEventListener("click", (event) => {
    if (event.target.closest("[data-close-notes]")) closeModal("notes-modal");
    if (event.target.closest("[data-close-history]")) {
      closeModal("telemetry-history-modal");
      clearInterval(historyState.timer);
    }
    if (event.target.closest("[data-close-reset]")) closeModal("factory-reset-modal");
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    ["notes-modal", "telemetry-history-modal", "factory-reset-modal"].forEach((id) => {
      if (!$(id)?.hidden) closeModal(id);
    });
  });
}

let bound = false;

export function refreshEngines() {
  return loadEngines();
}

export function initStage3(nextCtx) {
  ctx = { ...ctx, ...(nextCtx || {}) };
  if (bound) {
    loadOverview().catch(() => {});
    loadMounts();
    loadEngines();
    return;
  }
  bound = true;
  bindModals();
  bindUpdateOverlay();
  bindUpdates();
  bindChannels();
  bindTelemetryHistory();
  bindMounts();
  bindBackup();
  bindFactoryReset();
  bindWizard();
  bindEngines();
  loadOverview().catch(() => {});
  loadMounts();
  loadEngines();
  maybeShowWizard();
}
