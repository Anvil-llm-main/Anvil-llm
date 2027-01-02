import { initMarketplace, refreshMarketplace } from "./marketplace.js";
import { initLoraMarket } from "./lora_market.js";
import { closeNotifications, initNotifications, pushNotification, refreshNotifications } from "./notifications.js";
import { canCopyToLocal, initCopyLocal, openCopyLocalModal } from "./copy_local.js";
import { closeUserMenu, handleUnauthorized, initAuth } from "./auth.js";
import { applyOverview, checkAllUpdates, initStage3 } from "./stage3.js";
import { openTelemetryHistory } from "./stage3.js";
import { loadOverview as reloadOverview, refreshEngines } from "./stage3.js";
import { ensureEngineInstallButtons, initStage4 } from "./stage4.js";
import { initMedia } from "./media.js";
import { loadMediaLibrary } from "./media.js";
import { initTokenUsage } from "./token_usage.js";
import { initUsageCard } from "./usage_card.js";
import { applyClusterGate, bindClusterControls, clusterFieldset, clusterStartFields, initCluster, setClusterVisible } from "./cluster.js";
import { noteConnectionLost, noteRestarting, setLoadedVersion } from "./reconnect.js";
import { initPlugins, openPlugin } from "./plugins.js";
import { applyServerLeds, bindCollapsible, collapseAllSettingsCards, initSettingsTabs, openSettingsCard, setCardOpen } from "./settings_tabs.js";
import { RUNTIME_SYNC_ACTIVE_MS, RUNTIME_SYNC_IDLE_MS, SERVER_STATS_POLL_MS, TELEMETRY_POLL_MS } from "./telemetry_config.js";
import { initChat, refreshChatModels } from "./chat.js";

const VIEWS = {
  dashboard: {
    title: "Dashboard",
    subtitle: "Host telemetry and inference instances.",
  },
  models: {
    title: "Models",
    subtitle: "Local library, configured folders, and uploads.",
  },
  marketplace: {
    title: "Marketplace",
    subtitle: "Browse and download GGUF models from Hugging Face, Ollama Library, and ModelScope.",
  },
  cluster: {
    title: "Cluster",
    subtitle: "Worker machines, their health, and splitting models across them.",
  },
  logs: {
    title: "Logs",
    subtitle: "Instance output and system events.",
  },
  plugins: {
    title: "Plugins",
    subtitle: "Installed plugins, the catalogue, and plugin tools.",
  },
  chat: {
    title: "Chat",
    subtitle: "Talk to a loaded model. Prompt Profiles, plugin tools, and usage tracking all apply.",
  },
  settings: {
    title: "Settings",
    subtitle: "License, appearance, access, web interface, logs, and updates.",
  },
};

const THEME_KEY = "llm-dash-theme";
const SERVERS_KEY = "llm-dash-servers";
const SELECTED_KEY = "llm-dash-selected-server";
const LOG_SETTINGS_KEY = "llm-dash-log-settings";
const TELEMETRY_GPU_KEY = "llm-dash-telemetry-gpu";
const LIBRARY_PAGE_SIZE = 5;
const THEMES = new Set(["copper", "steel", "emerald", "high-contrast"]);

const STANDBY_OPTIONS = [
  { value: "", label: "Select a standby .gguf…" },
];

const TIPS = {
  model: "The .gguf file this server will load when you start it.",
  port: "The network port this server listens on for API requests.",
  context: "How much conversation or prompt the model can keep in memory at once.",
  layers: "How many model layers run on the GPU; 99 (All) offloads the entire model.",
  temperature: "How random the model's replies are, from focused (0) to more varied (2).",
  power: "Caps the graphics card's power draw, in watts, to reduce heat and electricity use.",
  flags: "Optional extra llama-server command-line flags passed through when the process starts.",
  gpu: "Which GPU this server instance should run on. Auto uses GPU 0 unless a later scheduler decides otherwise.",
  mmproj: "The vision projector (mmproj .gguf) passed with --mmproj so the model can read images. Auto pairs a matching file in the model's folder.",
};

/* v1.5.1: built-in one-click presets (Free & Pro). Context is clamped to the slider and model. */
const MODEL_PRESETS = {
  coding: { label: "Coding", hint: "Focused, deterministic code (temp 0.2, larger context)", temperature: 0.2, context: 16384 },
  creative: { label: "Creative", hint: "Looser, more varied writing (temp 0.85)", temperature: 0.85, context: 8192 },
  "low-vram": { label: "Low VRAM / Fast", hint: "Modest 4K context, conservative settings for speed", temperature: 0.7, context: 4096 },
};

const STANDBY_LOGS = [
  { time: "02:54:01", level: "INFO", source: "system", instance: "all", msg: "dashboard online" },
  { time: "02:54:02", level: "INFO", source: "telemetry", instance: "all", msg: "live telemetry ready" },
];

const logState = {
  lines: [...STANDBY_LOGS],
  level: "all",
  instance: "all",
  query: "",
  paused: false,
};

let servers = [];
let selectedServerId = null;
let settingsOpenServerId = null;
let syncThinkingSupport = () => {};
/* v1.5.5: unsaved server being created; edited through the shared settings component. */
let newServerDraft = null;
let tipAnchor = null;
let libraryModels = [];
let modelFolders = [];
let browsePath = "/";
let browseMode = "library";
let browseWritable = false;
let lastBrowseData = null;
let customUploadFolder = null;
let pendingBrowseDelete = null;
const CHOOSE_CUSTOM_PATH = "__choose_custom__";
let libraryFilter = "";
let libraryVisible = LIBRARY_PAGE_SIZE;
let selectedModelIds = new Set();
let pendingDeleteIds = [];
let serverRuntimes = {};
let runtimePollTimer = null;
let seenBackendLogIds = new Set();
let hostGpus = {
  gpus: [],
  count: 0,
  source: "none",
};
let selectedTelemetryGpu = "all";
let latestTelemetry = null;
let telemetryHistory = [];
let telemetrySocket = null;
let telemetryReconnectTimer = 0;
let telemetryBackoff = 1000;
let telemetryManualClose = false;
let telemetryPollTimer = 0;
let appSettings = {
  web_protocol: "https",
  web_port: 443,
  gpu_backend: "auto",
  primary_gpu_index: 0,
  detected_backend: "cpu",
  detected_label: "CPU",
};
let busyCount = 0;
let license = {
  loaded: false,
  tier: "free",
  features: { multi_server: false, standby_models: false, multi_gpu: false, failover: false },
  mode: "licence",
  licence: null,
  badge: "FREE",
};

function isPro() {
  return license.tier === "pro";
}

/* The one frontend feature gate. The answers come from the backend (GET /api/license `features`,
   computed by backend/licensing/gate.py), so Free/Pro rules live in a single list. */
function featureAllowed(name) {
  if (name in license.features) return Boolean(license.features[name]);
  return isPro();
}

function showBusy(message) {
  busyCount += 1;
  const overlay = document.getElementById("busy-overlay");
  const text = document.getElementById("busy-message");
  if (text && message) text.textContent = message;
  if (overlay) overlay.hidden = false;
}

function hideBusy() {
  busyCount = Math.max(0, busyCount - 1);
  if (busyCount > 0) return;
  const overlay = document.getElementById("busy-overlay");
  if (overlay) overlay.hidden = true;
}

async function withBusy(message, work) {
  showBusy(message);
  try {
    return await work();
  } finally {
    hideBusy();
  }
}

function primaryGpuIndex() {
  return Number(appSettings.primary_gpu_index ?? 0) || 0;
}

function gpuDisplayLabel(index) {
  const gpu = (hostGpus.gpus || []).find((item) => Number(item.index) === Number(index));
  return gpu?.label || `GPU ${index}`;
}

function primaryServer() {
  const chosen = String(appSettings.primary_server_id || "");
  if (chosen) {
    const match = servers.find((server) => server.id === chosen);
    if (match) return match;
  }
  return servers[0] || null;
}

function pinPrimaryBeforeReorder() {
  if (String(appSettings.primary_server_id || "").trim()) return;
  const current = servers[0];
  if (!current) return;
  appSettings.primary_server_id = current.id;
  api("/api/settings", { method: "POST", body: JSON.stringify({ primary_server_id: current.id }) }).catch(() => {});
}

async function saveServerOrder() {
  persistServers();
  try {
    const result = await api("/api/servers/config/order", {
      method: "PUT",
      body: JSON.stringify({ ids: servers.map((server) => server.id) }),
    });
    if (result?.revision !== undefined) serverSyncRevision = result.revision;
  } catch (error) {
    showToast(error.message || "Could not save the server order.", "error");
  }
  renderInstances();
}

function moveServer(serverId, delta) {
  if (settingsOpenServerId) return;
  const index = servers.findIndex((server) => server.id === serverId);
  const next = index + delta;
  if (index < 0 || next < 0 || next >= servers.length) return;
  pinPrimaryBeforeReorder();
  const [item] = servers.splice(index, 1);
  servers.splice(next, 0, item);
  saveServerOrder();
}

function isPrimaryServer(server) {
  return Boolean(server && primaryServer() && server.id === primaryServer().id);
}

function isServerLocked(server) {
  if (!license.loaded) return false;
  return !featureAllowed("multi_server") && !isPrimaryServer(server);
}

function applyLicense(payload) {
  if (!payload?.tier) return;
  license = {
    loaded: true,
    tier: payload.tier === "pro" ? "pro" : "free",
    features: Object.fromEntries(Object.entries(payload.features || {}).map(([k, v]) => [k, Boolean(v)])),
    mode: payload.mode || "licence",
    licence: payload.licence || null,
    badge: payload.badge || (payload.tier === "pro" ? "PRO" : "FREE"),
    notice: payload.notice || null,
    ever_licensed: Boolean(payload.ever_licensed),
  };
  document.documentElement.dataset.tier = license.tier;
  const badge = document.getElementById("tier-badge");
  if (badge) {
    badge.textContent = license.badge;
    badge.title = license.licence?.message || "";
    badge.classList.toggle("tier-pro", isPro());
    badge.classList.toggle("tier-free", !isPro());
  }
  renderLicencePanel();
  renderLicenceBanner();
  const addBadge = document.getElementById("add-server-pro-badge");
  if (addBadge) addBadge.hidden = featureAllowed("multi_server");
  const nudge = document.getElementById("pro-nudge");
  if (nudge && featureAllowed("multi_server")) nudge.hidden = true;
  applyStandbyGate();
  applyGpuGates();
  applyClusterGate();
  if (latestTelemetry) applyTelemetrySnapshot(latestTelemetry, { record: false });
  if (!featureAllowed("multi_server") && selectedServer() && isServerLocked(selectedServer()) && primaryServer()) {
    selectedServerId = primaryServer().id;
    persistServers();
  }
  renderInstances();
  renderLibraryTable();
}

function canInspectMultipleGpus() {
  return featureAllowed("multi_gpu") || (hostGpus.count || 0) <= 1;
}

function normalizeGpuAssignment(value) {
  const raw = String(value ?? "auto");
  if (raw === "auto" || raw === "split") return raw;
  if (/^\d+$/.test(raw)) return raw;
  return "auto";
}

function gpuAssignmentOptions() {
  const items = [{ value: "auto", label: "Auto / GPU 0" }];
  (hostGpus.gpus || []).forEach((gpu) => {
    items.push({
      value: String(gpu.index),
      label: gpu.label || `GPU ${gpu.index}`,
    });
  });
  items.push({ value: "split", label: "Split across GPUs" });
  return items;
}

function fillSelectOptions(select, options, current) {
  if (!select) return;
  const previous = current ?? select.value;
  select.replaceChildren();
  options.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.value;
    option.textContent = item.label;
    select.append(option);
  });
  const valid = options.some((item) => item.value === previous);
  select.value = valid ? previous : options[0]?.value || "";
}

function fillGpuAssignmentSelect(select, current) {
  fillSelectOptions(select, gpuAssignmentOptions(), current);
}

function fillTelemetryGpuSelect() {
  const select = document.getElementById("telemetry-gpu");
  const options = [{ value: "all", label: "All GPUs" }];
  (hostGpus.gpus || []).forEach((gpu) => {
    options.push({
      value: String(gpu.index),
      label: gpu.label || `GPU ${gpu.index}`,
    });
  });
  const stored = localStorage.getItem(TELEMETRY_GPU_KEY) || selectedTelemetryGpu || "all";
  fillSelectOptions(select, options, stored);
  selectedTelemetryGpu = select?.value || "all";
}

function applyGpuGates() {
  fillTelemetryGpuSelect();
  fillPrimaryGpuSelect();
  const inspect = document.getElementById("telemetry-gpu");
  const inspectField = document.getElementById("telemetry-gpu-field");
  if (inspectField) inspectField.hidden = !featureAllowed("multi_gpu");
  if (inspect) inspect.disabled = !featureAllowed("multi_gpu");
  const add = document.getElementById("new-server-gpu");
  const addBadge = document.getElementById("new-gpu-pro-badge");
  const addField = document.getElementById("new-gpu-field");
  if (addField) addField.hidden = !featureAllowed("multi_gpu");
  if (add) {
    fillGpuAssignmentSelect(add, featureAllowed("multi_gpu") ? add.value : String(primaryGpuIndex()));
    add.disabled = !featureAllowed("multi_gpu");
    if (!featureAllowed("multi_gpu")) add.value = String(primaryGpuIndex());
  }
  if (addBadge) addBadge.hidden = true;
  const inst = document.getElementById("instance-gpu");
  const instField = document.getElementById("instance-gpu-field");
  /* v1.5.10j: GPU Assignment stays visible on Free, greyed out with a PRO badge, like Main GPU / Tensor split. */
  if (instField) instField.hidden = false;
  if (inst) {
    const server = inst.closest("#add-server-drawer") ? newServerDraft : selectedServer();
    fillGpuAssignmentSelect(inst, featureAllowed("multi_gpu") ? server?.gpuAssignment || "auto" : String(primaryGpuIndex()));
    inst.disabled = !featureAllowed("multi_gpu");
    if (!featureAllowed("multi_gpu")) inst.value = String(primaryGpuIndex());
  }
  const instBadge = document.getElementById("instance-gpu-pro-badge");
  if (instBadge) instBadge.hidden = featureAllowed("multi_gpu");
}

function fillPrimaryGpuSelect() {
  const select = document.getElementById("primary-gpu");
  const detected = hostGpus.detected_backend || appSettings.detected_backend || "cpu";
  const gpus = (hostGpus.gpus || []).filter((gpu) => gpu && gpu.name !== "Detected GPU (standby)");
  const cpuOnly = detected === "cpu" || hostGpus.source === "none" || !gpus.length;
  const options = cpuOnly
    ? [{ value: "0", label: "None (CPU)" }]
    : gpus.map((gpu) => ({ value: String(gpu.index), label: gpu.label || `GPU ${gpu.index}` }));
  fillSelectOptions(select, options, cpuOnly ? "0" : String(primaryGpuIndex()));
}

function formatCheckedAt(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const hh = String(date.getHours()).padStart(2, "0");
  const mm = String(date.getMinutes()).padStart(2, "0");
  return `${date.getDate()} ${months[date.getMonth()]}, ${hh}:${mm}`;
}

function applySettings(payload) {
  if (!payload) return;
  appSettings = {
    ...appSettings,
    ...payload,
    web_protocol: payload.web_protocol === "http" ? "http" : "https",
    web_port: Number(payload.web_port) || (payload.web_protocol === "http" ? 80 : 443),
    gpu_backend: payload.gpu_backend || "auto",
    primary_gpu_index: Number(payload.primary_gpu_index ?? 0) || 0,
  };
  document.querySelectorAll("[data-protocol]").forEach((btn) => {
    const active = btn.dataset.protocol === appSettings.web_protocol;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });
  const port = document.getElementById("web-port");
  if (port) port.value = String(appSettings.web_port);
  const detected = document.getElementById("backend-detected");
  if (detected) {
    detected.textContent = `Auto-detected: ${appSettings.detected_label || appSettings.detected_backend?.toUpperCase() || "CPU"}`;
  }
  document.querySelectorAll("[data-backend]").forEach((btn) => {
    const active = btn.dataset.backend === appSettings.gpu_backend;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });
  fillPrimaryGpuSelect();
  refreshUnifiedRouterUi();
  refreshSupervisionUi();
  refreshChatTimeUi();
}

function browserTimeZone() {
  try {
    return String(Intl.DateTimeFormat().resolvedOptions().timeZone || "").trim();
  } catch {
    return "";
  }
}

function refreshChatTimeUi() {
  setSwitch("toggle-chat-time", appSettings.chat_time_context_enabled !== false);
  const input = document.getElementById("chat-timezone");
  const hint = document.getElementById("chat-timezone-hint");
  const list = document.getElementById("chat-timezone-suggestions");
  const detected = String(appSettings.chat_timezone_detected || "UTC");
  const saved = String(appSettings.chat_timezone || detected);
  const browser = browserTimeZone();
  if (input && document.activeElement !== input) input.value = saved;
  if (list) {
    list.replaceChildren();
    const zones = [...new Set([browser, detected, saved].filter(Boolean))];
    zones.forEach((zone) => {
      const option = document.createElement("option");
      option.value = zone;
      list.append(option);
    });
  }
  if (hint) {
    const browserNote = browser ? ` This browser's zone is ${browser}.` : "";
    hint.textContent = `Server zone: ${detected}. Use an IANA name.${browserNote}`;
  }
}

let kvCacheEnabled = false;
let kvCacheByServer = {};

async function refreshKvCacheUi() {
  try {
    const st = await api("/api/kv-cache");
    kvCacheEnabled = Boolean(st.enabled);
    kvCacheByServer = st.servers && typeof st.servers === "object" ? st.servers : {};
    setSwitch("toggle-kv-cache", Boolean(st.enabled));
    const dir = document.getElementById("kv-cache-dir");
    if (dir && document.activeElement !== dir) dir.value = st.dir || "";
    const files = document.getElementById("kv-cache-max-files");
    if (files && document.activeElement !== files) files.value = String(st.max_files || 32);
    const mb = document.getElementById("kv-cache-max-mb");
    if (mb && document.activeElement !== mb) mb.value = String(st.max_mb || 2048);
    const idle = document.getElementById("kv-cache-idle");
    if (idle && document.activeElement !== idle) idle.value = String(st.idle_seconds || 8);
    const slotWait = document.getElementById("kv-cache-slot-wait");
    if (slotWait && document.activeElement !== slotWait) slotWait.value = String(st.slot_wait_seconds || 120);
    const space = document.getElementById("kv-cache-space");
    if (space) space.textContent = `${Math.round((st.bytes || 0) / 1024)} KiB used. ${st.skipped || ""}`;
  } catch {
    /* settings card may load before sign-in */
  }
}

function refreshSupervisionUi() {
  refreshKvCacheUi();
  setSwitch("toggle-auto-restore", appSettings.auto_restore_enabled !== false);
  setSwitch("toggle-auto-restart", appSettings.auto_restart_enabled !== false);
  setSwitch("toggle-radar-predownload", appSettings.radar_predownload_enabled !== false);
  const max = document.getElementById("max-auto-restarts");
  if (max && document.activeElement !== max) max.value = String(appSettings.max_auto_restarts ?? 3);
  if (max) max.disabled = appSettings.auto_restart_enabled === false;
  const nonstream = document.getElementById("nonstream-timeout");
  if (nonstream && document.activeElement !== nonstream) nonstream.value = String(Number(appSettings.nonstream_timeout_seconds) || 600);
  const presetTimeout = document.getElementById("preset-start-timeout");
  if (presetTimeout && document.activeElement !== presetTimeout) presetTimeout.value = String(Number(appSettings.preset_start_timeout_seconds) || 600);
  const beforeChatTimeout = document.getElementById("before-chat-timeout");
  if (beforeChatTimeout && document.activeElement !== beforeChatTimeout) beforeChatTimeout.value = String(Number(appSettings.before_chat_timeout_seconds) || 45);
  const strataGpuWait = document.getElementById("strata-gpu-release-wait");
  if (strataGpuWait && document.activeElement !== strataGpuWait) strataGpuWait.value = String(Number(appSettings.strata_gpu_release_wait_seconds) || 30);
  const conns = document.getElementById("market-connections");
  if (conns && document.activeElement !== conns) {
    const value = String(Math.max(1, Math.min(16, Number(appSettings.download_connections) || 8)));
    if (![...conns.options].some((opt) => opt.value === value)) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      conns.append(option);
    }
    conns.value = value;
  }
}

function setSwitch(id, on) {
  const btn = document.getElementById(id);
  if (!btn) return;
  btn.classList.toggle("is-on", Boolean(on));
  btn.setAttribute("aria-checked", on ? "true" : "false");
}

function refreshUnifiedRouterUi() {
  const enabled = Boolean(appSettings.unified_router_enabled);
  setSwitch("toggle-unified-router", enabled);
  const input = document.getElementById("unified-router-url");
  if (input) input.value = `${window.location.origin}/v1`;
  const hint = document.getElementById("unified-router-hint");
  if (hint) {
    hint.textContent = enabled
      ? "The unified router is on. Point OpenAI-compatible clients at this /v1 endpoint."
      : "The router is off. Enable it to use /v1/models and /v1/chat/completions.";
  }
}

async function loadSettings() {
  const data = await api("/api/settings");
  applySettings(data);
  applyGpuGates();
  return data;
}

async function saveSettings(patch, toastMessage) {
  const data = await api("/api/settings", {
    method: "POST",
    body: JSON.stringify(patch),
  });
  applySettings(data);
  applyGpuGates();
  if (toastMessage) showToast(toastMessage);
  return data;
}

async function setPrimaryGpu(index) {
  const next = Number(index);
  const previous = primaryGpuIndex();
  const data = await saveSettings({ primary_gpu_index: next });
  const running = servers.filter((server) => server.status === "running");
  if (!featureAllowed("multi_gpu") && running.length && previous !== next) {
    running.forEach((server) => {
      appendLog("INFO", server.name, server.id, `restarted on ${gpuDisplayLabel(next)}`);
    });
    showToast(`Restarted ${running.length} running server${running.length === 1 ? "" : "s"} on ${gpuDisplayLabel(next)}.`);
    renderInstances();
  } else if (previous !== next) {
    showToast(`Primary GPU set to ${gpuDisplayLabel(next)}.`);
  }
  return data;
}

async function loadGpus() {
  try {
    const data = await api("/api/system/gpus");
    if (data?.gpus?.length) hostGpus = data;
  } catch {
    /* keep fallback inventory */
  }
  applyGpuGates();
  return hostGpus;
}

function closeTabMenu() {
  const nav = document.getElementById("tab-nav");
  const toggle = document.getElementById("tab-menu-toggle");
  if (nav) nav.classList.remove("is-open");
  if (toggle) toggle.setAttribute("aria-expanded", "false");
}

function toggleTabMenu() {
  const nav = document.getElementById("tab-nav");
  const toggle = document.getElementById("tab-menu-toggle");
  if (!nav || !toggle) return;
  const open = !nav.classList.contains("is-open");
  nav.classList.toggle("is-open", open);
  toggle.setAttribute("aria-expanded", open ? "true" : "false");
}

function isMobileNav() {
  return window.matchMedia("(max-width: 768px)").matches;
}

function applyStandbyGate() {
  const locked = !featureAllowed("standby_models");
  const lock = document.getElementById("standby-pro-lock");
  const wrap = document.getElementById("standby-table-wrap");
  const badge = document.getElementById("standby-pro-badge");
  if (lock) lock.hidden = !locked;
  if (wrap) wrap.hidden = locked;
  if (badge) badge.hidden = !locked;
  const checkbox = document.getElementById("new-server-standby");
  const label = document.getElementById("new-standby-label");
  const wrapSelect = document.getElementById("new-standby-wrap");
  if (checkbox) {
    checkbox.disabled = locked;
    if (locked) {
      checkbox.checked = false;
      if (wrapSelect) wrapSelect.hidden = true;
    }
  }
  if (label) label.classList.toggle("is-locked", locked);
}

function fmtDate(epoch) {
  return epoch ? new Date(epoch * 1000).toLocaleString() : "";
}

function renderLicencePanel() {
  const lic = license.licence;
  if (!lic) return;
  const pill = document.getElementById("licence-pill");
  if (pill) {
    pill.textContent = license.badge;
    pill.classList.toggle("tier-pro", isPro());
    pill.classList.toggle("tier-free", !isPro());
  }
  const status = document.getElementById("licence-status");
  if (status) {
    status.textContent = lic.message || "";
    status.dataset.state = lic.state || "";
  }
  const hwid = document.getElementById("licence-hwid");
  if (hwid) hwid.textContent = lic.machine_code || "unavailable";
  const transfers = document.getElementById("licence-transfers");
  if (transfers) {
    const label = lic.trial ? "" : (lic.transfers_label || "");
    transfers.hidden = !label;
    transfers.textContent = label;
  }
  const buy = document.getElementById("licence-buy");
  const fullPro = isPro() && !lic.trial && lic.state === "active";
  if (buy) {
    const code = encodeURIComponent(lic.machine_code || "");
    buy.href = `https://anvil-llm.com/#buy&hwid=${code}`;
    buy.hidden = fullPro;
  }
  const trial = document.getElementById("licence-trial");
  const trialCode = encodeURIComponent(lic.machine_code || "");
  if (trial) {
    trial.href = `https://anvil-llm.com/#trial&hwid=${trialCode}`;
    trial.hidden = Boolean(license.ever_licensed);
  }
  document.querySelectorAll(".pro-trial-link").forEach((link) => {
    link.href = `https://anvil-llm.com/#trial&hwid=${trialCode}`;
    link.hidden = Boolean(license.ever_licensed);
  });
  document.querySelectorAll(".pro-trial-sep").forEach((sep) => {
    sep.hidden = Boolean(license.ever_licensed);
  });
  document.querySelectorAll(".pro-buy-link").forEach((link) => {
    const code = encodeURIComponent(lic.machine_code || "");
    link.href = `https://anvil-llm.com/#buy&hwid=${code}`;
  });
  document.getElementById("licence-remove")?.toggleAttribute("hidden", !lic.has_key);
  document.getElementById("licence-deregister")?.toggleAttribute("hidden", !lic.has_key);
  const dereg = document.getElementById("licence-dereg");
  const code = lic.deregistered?.code || "";
  if (dereg) dereg.hidden = !code || lic.has_key;
  const codeBox = document.getElementById("licence-dereg-code");
  if (codeBox) codeBox.value = code;
}

// v1.6.0: banner before / after the licence ends (text comes from the backend licence watcher).
function renderLicenceBanner() {
  const banner = document.getElementById("licence-banner");
  if (!banner) return;
  const notice = license.notice;
  const text = notice?.text || "";
  let hiddenFor = "";
  try { hiddenFor = sessionStorage.getItem("anvil.licenceBannerHidden") || ""; } catch { /* ignore */ }
  banner.hidden = !text || hiddenFor === text;
  banner.dataset.level = notice?.level || "warning";
  const textEl = document.getElementById("licence-banner-text");
  if (textEl) textEl.textContent = text;
}

function bindLicenceBanner() {
  document.getElementById("licence-banner-close")?.addEventListener("click", () => {
    try { sessionStorage.setItem("anvil.licenceBannerHidden", license.notice?.text || ""); } catch { /* ignore */ }
    const banner = document.getElementById("licence-banner");
    if (banner) banner.hidden = true;
  });
  document.getElementById("licence-banner-open")?.addEventListener("click", () => {
    window.dispatchEvent(new CustomEvent("anvil:open-settings-card", { detail: { card: "license-card" } }));
  });
}

function bindLicencePanel() {
  document.getElementById("licence-copy-hwid")?.addEventListener("click", () => {
    const text = license.licence?.machine_code || "";
    if (!text) return;
    copyText(text).then(() => showToast("Machine code copied."), () => showToast("Could not copy. Select the code and copy it by hand."));
  });
  document.getElementById("licence-copy-dereg")?.addEventListener("click", () => {
    const text = document.getElementById("licence-dereg-code")?.value || "";
    if (!text) return;
    copyText(text).then(() => showToast("Deregistration code copied."), () => showToast("Could not copy. Select the code and copy it by hand."));
  });
  document.getElementById("licence-activate")?.addEventListener("click", async () => {
    const input = document.getElementById("licence-key-input");
    const key = (input?.value || "").trim();
    if (!key) {
      showToast("Paste your licence key first.");
      return;
    }
    try {
      const data = await api("/api/license/key", { method: "POST", body: JSON.stringify({ key }) });
      applyLicense(data);
      if (input) input.value = "";
      showToast(data.licence?.message || "Licence activated.");
    } catch (error) {
      showToast(error.message || "That licence key was not accepted.");
    }
  });
  document.getElementById("licence-remove")?.addEventListener("click", async () => {
    if (!window.confirm("Remove the licence key from this machine? You'll be on Free. Use 'Deregister this machine' instead if you are moving the licence to another machine.")) return;
    try {
      applyLicense(await api("/api/license/key", { method: "DELETE" }));
      showToast("Licence key removed. You're on Free.");
    } catch (error) {
      showToast(error.message || "Could not remove the key.");
    }
  });
  bindNewsletter();
  document.getElementById("licence-deregister")?.addEventListener("click", async () => {
    if (!window.confirm("Deregister this machine?\n\nThis removes your licence from this machine and drops it to Free (nothing is deleted). Paste the code on the transfer page. You can't use this key here again afterwards.")) return;
    try {
      const data = await api("/api/license/deregister", { method: "POST", body: JSON.stringify({ confirm: true }) });
      applyLicense(data);
      showToast("Machine deregistered. Paste the code on the transfer page.");
    } catch (error) {
      showToast(error.message || "Could not deregister.");
    }
  });
}

function newsletterBox() {
  return document.getElementById("newsletter-box");
}

function setNewsletterStatus(text, kind) {
  const el = document.getElementById("newsletter-status");
  if (!el) return;
  el.hidden = !text;
  el.textContent = text || "";
  el.dataset.kind = kind || "";
}

async function maybeShowNewsletter() {
  try {
    const data = await api("/api/newsletter");
    const box = newsletterBox();
    if (box) box.hidden = !data.show;
  } catch {
    /* offline dashboard: ignore */
  }
}

function bindNewsletter() {
  maybeShowNewsletter();
  document.getElementById("newsletter-dismiss")?.addEventListener("click", async () => {
    try {
      await api("/api/newsletter/dismiss", { method: "POST", body: "{}" });
    } catch { /* ignore */ }
    const box = newsletterBox();
    if (box) box.hidden = true;
  });
  document.getElementById("newsletter-reopen")?.addEventListener("click", async () => {
    try {
      await api("/api/newsletter/reopen", { method: "POST", body: "{}" });
    } catch { /* ignore */ }
    const box = newsletterBox();
    if (box) box.hidden = false;
    setNewsletterStatus("", "");
  });
  document.getElementById("newsletter-signup")?.addEventListener("click", async () => {
    const email = (document.getElementById("newsletter-email")?.value || "").trim();
    if (!email) {
      setNewsletterStatus("That didn't go through. Please try again.", "error");
      return;
    }
    try {
      const data = await api("/api/newsletter/subscribe", { method: "POST", body: JSON.stringify({ email }) });
      setNewsletterStatus(data.message || "Check your inbox and click the link to confirm.", "ok");
    } catch {
      setNewsletterStatus("That didn't go through. Please try again.", "error");
    }
  });
}

async function loadLicense() {
  const data = await api("/api/license");
  applyLicense(data);
  return data;
}

function goToLicenseSettings() {
  document.getElementById("pro-nudge")?.setAttribute("hidden", "");
  switchTab("settings");
  openSettingsCard("license-card");
}

const inflightGets = new Map();
const DEDUPED_GETS = new Set(["/api/settings", "/api/servers/defaults", "/api/updates/status", "/api/updates/overview"]);

async function api(url, options = {}) {
  const method = String(options.method || "GET").toUpperCase();
  if (method === "GET" && DEDUPED_GETS.has(url)) {
    const pending = inflightGets.get(url);
    if (pending) return pending;
    const request = apiRequest(url, options).finally(() => inflightGets.delete(url));
    inflightGets.set(url, request);
    return request;
  }
  return apiRequest(url, options);
}

async function apiRequest(url, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.body && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(url, { ...options, headers });
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!response.ok) {
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg || JSON.stringify(item)).join("; ")
      : (detail && typeof detail === "object" ? detail.message : detail) || data?.message || response.statusText;
    const error = new Error(message);
    error.status = response.status;
    error.data = data;
    if (response.status === 401 && !String(url).startsWith("/api/auth/")) {
      handleUnauthorized();
    }
    throw error;
  }
  return data;
}

function modelById(id) {
  return libraryModels.find((model) => model.id === id);
}

function isRemoteModel(model) {
  if (!model) return false;
  if (model.can_copy_to_local === true || model.is_remote === true) return true;
  if (String(model.storage || "").toLowerCase() === "remote") return true;
  if (canCopyToLocal(model)) return true;
  const where = modelLocation(model);
  return where === "NAS" || where === "REMOTE";
}

function modelStorageLabel(model) {
  return isRemoteModel(model) ? "Remote" : "Local";
}

function ensureModelSelectLocationWrap(select) {
  let wrap = select.closest(".select-with-location");
  if (!wrap) {
    wrap = document.createElement("div");
    wrap.className = "select-with-location";
    if (select.parentNode) select.replaceWith(wrap);
    wrap.append(select);
  }
  let pill = wrap.querySelector(":scope > .model-storage-pill");
  if (!pill) {
    pill = document.createElement("span");
    pill.className = "location-pill model-storage-pill";
    pill.hidden = true;
    wrap.append(pill);
  }
  if (!select.dataset.storagePillBound) {
    select.dataset.storagePillBound = "1";
    select.addEventListener("change", () => updateModelSelectStoragePill(select));
  }
  return pill;
}

function updateModelSelectStoragePill(select) {
  if (!select) return;
  const pill = ensureModelSelectLocationWrap(select);
  const value = select.value;
  const model = value ? (modelById(value) || modelRecordFor({ model: value })) : null;
  if (!model) {
    pill.hidden = true;
    pill.textContent = "";
    pill.className = "location-pill model-storage-pill";
    pill.removeAttribute("title");
    pill.removeAttribute("aria-label");
    return;
  }
  const label = modelStorageLabel(model);
  const remote = label === "Remote";
  pill.hidden = false;
  pill.textContent = label;
  pill.className = `location-pill model-storage-pill is-${label.toLowerCase()}`;
  const title = `${remote ? "Remote / NAS storage" : "Local disk"}: ${model.path || model.folder || ""}`;
  pill.title = title;
  pill.setAttribute("aria-label", `${label} model. ${title}`);
}

function resolveLibraryModel(value) {
  // v1.5.5a: saved cards may store a model id, a path, a filename or a name.
  const key = String(value || "");
  if (!key) return null;
  return libraryModels.find((item) => item.id === key || item.path === key || item.filename === key || item.name === key) || null;
}

function currentModelLabel(value, server) {
  const model = resolveLibraryModel(value);
  if (model) return model.name;
  const runtime = server?.id ? runtimeFor(server.id) : null;
  if (runtime?.model_name) return runtime.model_name;
  const text = String(value || "");
  if (text.includes("/") || text.toLowerCase().endsWith(".gguf")) return text.split("/").pop();
  return text;
}

function looksLikeModelId(value) {
  const text = String(value || "").trim().replace(/\.gguf$/i, "");
  return /^[0-9a-f]{12,}$/i.test(text);
}

function friendlyModelLabel(server, runtime) {
  const record = resolveLibraryModel(server?.model) || resolveLibraryModel(server?.modelName) || resolveLibraryModel(runtime?.model);
  const candidates = [
    record?.name,
    record?.filename,
    record?.path,
    server?.modelName,
    runtime?.model_name,
    server?.model,
    runtime?.model,
  ];
  for (const raw of candidates) {
    let text = String(raw || "").trim();
    if (!text) continue;
    if (text.includes("/") || text.includes("\\")) text = text.split(/[\\/]/).pop() || "";
    if (!text || looksLikeModelId(text)) continue;
    return text;
  }
  return "";
}

function fillModelSelect(select, current, emptyLabel = "Select a .gguf model…", { kind = "llama" } = {}) {
  if (!select) return;
  const owner = { kind };
  if (kind === "diffusion" && emptyLabel === "Select a .gguf model…") emptyLabel = "Select a diffusion model…";
  const previous = current ?? select.value;
  const resolved = resolveLibraryModel(previous);
  const previousId = resolved?.id || previous;
  select.replaceChildren();
  const empty = document.createElement("option");
  empty.value = "";
  empty.textContent = emptyLabel;
  select.append(empty);
  // v1.5.5: favourites first (★), then capability markers such as [T][#][V] on every option.
  favouritesFirst(libraryModels).forEach((model) => {
    // v1.5.1: mmproj projector files are paired automatically, never loaded on their own.
    if (model.is_projector) return;
    // v1.5.5: diffusion models only for diffusion servers, LLMs only for llama servers.
    if (!modelFitsServer(model, owner)) return;
    const option = document.createElement("option");
    option.value = model.id;
    const storage = modelStorageLabel(model);
    option.dataset.storage = storage.toLowerCase();
    if (model.favourite) option.dataset.favourite = "1";
    option.textContent = modelOptionLabel(model);
    if (model.draft || model.role === "draft") {
      option.disabled = true;
      option.textContent = `Draft · ${model.name || model.filename}`;
    }
    if (kind === "diffusion" && model.video_model) {
      // v1.5.9: Wan 2.x / LTX-Video … are video-only in stable-diffusion.cpp.
      option.disabled = true;
      option.dataset.video = "1";
      option.textContent = `${model.name || model.filename} — Video model, not supported for images`;
    }
    select.append(option);
  });
  if (previousId && ![...select.options].some((option) => option.value === previousId)) {
    const orphan = document.createElement("option");
    orphan.value = previousId;
    orphan.textContent = `${currentModelLabel(previous, owner)} (unavailable)`;
    select.append(orphan);
  }
  select.value = previousId || "";
  select.disabled = false;
  updateModelSelectStoragePill(select);
}

async function loadVersion() {
  try {
    const data = await api("/api/health");
    if (data?.version) setLoadedVersion(data.version);
    const label = data?.version ? `v${data.version}` : "v2.0.1n";
    const pill = document.getElementById("version-pill");
    const meta = document.getElementById("dashboard-version");
    const footer = document.getElementById("footer-version");
    if (pill) pill.textContent = label;
    if (meta) meta.textContent = label;
    if (footer) footer.textContent = `Anvil-LLM ${label}`;
  } catch {
    /* keep baked-in version */
  }
}

async function refreshLibrary({ scan = false } = {}) {
  // v1.5.5a: load configured folders even if the model scan is slow or fails, so the
  // Library folder table and the server model picker are not left blank together.
  let data;
  let folderPayload;
  if (scan) {
    data = await api("/api/models/scan", { method: "POST" });
    folderPayload = data;
  } else {
    let folderError = null;
    const foldersPromise = api("/api/models/folders").catch((error) => {
      folderError = error;
      return { folders: modelFolders, upload_folders: uploadFolders, readonly_folders: readonlyFolders };
    });
    try {
      data = await api("/api/models");
    } catch (error) {
      folderPayload = await foldersPromise;
      applyLibraryPayload({ models: libraryModels, folders: folderPayload });
      throw error;
    }
    folderPayload = await foldersPromise;
    if (folderError) {
      applyLibraryPayload({ models: data?.models, folders: folderPayload });
      throw folderError;
    }
  }
  applyLibraryPayload({ models: data?.models, folders: folderPayload });
  refreshPreparedModels().catch(() => {});
  return data;
}

let preparedModels = [];

async function refreshPreparedModels() {
  try {
    const data = await api("/api/engines/strata/prepared");
    preparedModels = Array.isArray(data?.models) ? data.models : [];
  } catch {
    preparedModels = [];
  }
  renderLibraryTable();
}

async function deletePreparedModel(item) {
  if (!window.confirm(`Delete the Strata prepared files for ${item.name}? This does not delete the original model.`)) return;
  try {
    await api(`/api/engines/strata/prepared/${encodeURIComponent(item.key)}`, { method: "DELETE" });
    showToast(`Deleted prepared files for ${item.name}.`, "success");
    await refreshPreparedModels();
  } catch (error) {
    showToast(error.message || "Could not delete the prepared model.", "error");
  }
}

function applyLibraryPayload({ models, folders }) {
  if (Array.isArray(models)) libraryModels = models;
  const folderPayload = folders || {};
  if (Array.isArray(folderPayload.folders)) modelFolders = folderPayload.folders;
  fillUploadDestinations(folderPayload);
  resetLibraryPager();
  renderFolderTable();
  try {
    renderLibraryTable();
  } catch (error) {
    console.error(error);
  }
  refreshModelSelects();
  renderStandbyTable();
  renderInstances();
}

function renderFolderTable() {
  const body = document.getElementById("folder-table-body");
  if (!body) return;
  body.replaceChildren();
  if (!modelFolders.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "empty-cell";
    td.textContent = "No folders configured yet. Use Add Folder… to browse and add one.";
    tr.append(td);
    body.append(tr);
    return;
  }
  modelFolders.forEach((folder) => {
    const tr = document.createElement("tr");
    const path = document.createElement("td");
    path.dataset.label = "Path";
    path.textContent = folder.path;
    const count = document.createElement("td");
    count.dataset.label = "Models";
    count.textContent = String(folder.model_count);
    const status = document.createElement("td");
    status.dataset.label = "Status";
    const badge = document.createElement("span");
    const ready = folder.exists && folder.readable;
    const writable = Boolean(folder.writable);
    let statusLabel = "Missing";
    let statusClass = "is-missing";
    if (ready && writable) {
      statusLabel = "Ready";
      statusClass = "is-ready";
    } else if (ready) {
      statusLabel = "Read-only";
      statusClass = "is-readonly";
    }
    badge.className = `status-badge ${statusClass}`;
    badge.textContent = statusLabel;
    status.append(badge);
    const sub = document.createElement("td");
    sub.dataset.label = "Subfolders";
    const label = document.createElement("label");
    label.className = "check-field";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = Boolean(folder.recursive);
    box.dataset.toggleRecursive = folder.path;
    box.setAttribute("aria-label", `Scan subfolders in ${folder.path}`);
    const text = document.createElement("span");
    text.textContent = "Scan subfolders";
    label.append(box, text);
    sub.append(label);
    const actions = document.createElement("td");
    actions.className = "row-actions";
    actions.dataset.label = "Actions";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-ghost btn-compact";
    remove.dataset.removeFolder = folder.path;
    remove.textContent = "Remove";
    actions.append(remove);
    tr.append(path, count, status, sub, actions);
    body.append(tr);
  });
}

function modelMtime(model) {
  const raw = Number(model?.mtime);
  if (Number.isFinite(raw)) return raw;
  const parsed = Date.parse(model?.modified_at || "");
  return Number.isFinite(parsed) ? parsed / 1000 : 0;
}

function filteredLibraryModels() {
  const query = libraryFilter.trim().toLowerCase();
  const sorted = [...libraryModels].sort((a, b) => {
    const fav = (b?.favourite ? 1 : 0) - (a?.favourite ? 1 : 0);
    if (fav) return fav;
    const delta = modelMtime(b) - modelMtime(a);
    if (delta) return delta;
    return String(a.name || "").localeCompare(String(b.name || ""), undefined, { sensitivity: "base" });
  });
  if (!query) return sorted;
  return sorted.filter((model) => {
    const haystack = [model.name, model.filename, model.quantisation, model.folder, model.path]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return haystack.includes(query);
  });
}

function resetLibraryPager() {
  libraryVisible = LIBRARY_PAGE_SIZE;
}


function visibleLibraryModels() {
  return filteredLibraryModels().slice(0, libraryVisible);
}

function pruneLibrarySelection() {
  const allowed = new Set(
    filteredLibraryModels().filter((model) => model.writable).map((model) => model.id),
  );
  for (const id of [...selectedModelIds]) {
    if (!allowed.has(id)) selectedModelIds.delete(id);
  }
}

function renderLibraryBulkBar() {
  const bar = document.getElementById("library-bulk-bar");
  const count = document.getElementById("library-bulk-count");
  const total = selectedModelIds.size;
  if (count) count.textContent = `${total} selected`;
  if (bar) bar.hidden = total === 0;
  const box = document.getElementById("library-select-all");
  if (!box) return;
  const visibleWritable = visibleLibraryModels().filter((model) => model.writable);
  const selectedVisible = visibleWritable.filter((model) => selectedModelIds.has(model.id));
  box.disabled = visibleWritable.length === 0;
  box.indeterminate = selectedVisible.length > 0 && selectedVisible.length < visibleWritable.length;
  box.checked = visibleWritable.length > 0 && selectedVisible.length === visibleWritable.length;
}

function toggleVisibleWritableSelection(checked) {
  visibleLibraryModels().forEach((model) => {
    if (!model.writable) return;
    if (checked) selectedModelIds.add(model.id);
    else selectedModelIds.delete(model.id);
  });
  renderLibraryBulkBar();
}

function clearLibrarySelection() {
  selectedModelIds.clear();
  renderLibraryTable();
}

function closeDeleteModal() {
  const modal = document.getElementById("delete-models-modal");
  if (modal) modal.hidden = true;
  pendingDeleteIds = [];
}

function openDeleteModal(ids) {
  const models = ids
    .map((id) => modelById(id))
    .filter((model) => model && model.writable);
  if (!models.length) {
    showToast("No writable models are selected.");
    return;
  }
  pendingDeleteIds = models.map((model) => model.id);
  const modal = document.getElementById("delete-models-modal");
  const summary = document.getElementById("delete-models-summary");
  const list = document.getElementById("delete-models-list");
  const title = document.getElementById("delete-models-title");
  const confirmBtn = document.getElementById("delete-models-confirm");
  if (list) {
    list.replaceChildren();
    models.forEach((model) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.className = "delete-model-name";
      const partsLabel = model.is_split && model.part_count ? ` (${model.part_count} parts)` : "";
      name.textContent = `${model.filename || model.name}${partsLabel}`;
      const size = document.createElement("span");
      size.className = "delete-model-size";
      size.textContent = model.size_human || formatDataSize(model.size_bytes);
      item.append(name, size);
      list.append(item);
    });
  }
  const totalBytes = models.reduce((sum, model) => sum + (Number(model.size_bytes) || 0), 0);
  const countLabel = models.length === 1 ? "1 model" : `${models.length} models`;
  if (title) title.textContent = models.length === 1 ? "Delete model" : "Delete models";
  if (summary) summary.textContent = `${countLabel} · ${formatDataSize(totalBytes)} will be freed`;
  if (confirmBtn) confirmBtn.textContent = models.length === 1 ? "Delete" : `Delete ${models.length} models`;
  if (modal) {
    modal.hidden = false;
    confirmBtn?.focus();
  }
}

async function confirmDeleteModels() {
  const ids = [...pendingDeleteIds];
  if (!ids.length) {
    closeDeleteModal();
    return;
  }
  const confirmBtn = document.getElementById("delete-models-confirm");
  if (confirmBtn) confirmBtn.disabled = true;
  try {
    let deleted = [];
    let failed = [];
    if (ids.length === 1) {
      await api(`/api/models/${encodeURIComponent(ids[0])}`, { method: "DELETE" });
      deleted = ids;
    } else {
      const result = await api("/api/models/delete-batch", {
        method: "POST",
        body: JSON.stringify({ ids }),
      });
      deleted = result.deleted || [];
      failed = result.failed || [];
      if (result.models) libraryModels = result.models;
      if (result.folders || result.upload_folders) {
        fillUploadDestinations(result);
        if (result.folders) {
          modelFolders = result.folders;
          renderFolderTable();
        }
      }
    }
    selectedModelIds.clear();
    closeDeleteModal();
    await refreshLibrary();
    if (deleted.length && !failed.length) {
      showToast(deleted.length === 1 ? "Deleted 1 model" : `Deleted ${deleted.length} models`);
    } else if (deleted.length) {
      showToast(`Deleted ${deleted.length} model${deleted.length === 1 ? "" : "s"}; ${failed.length} could not be deleted.`);
    } else {
      showToast(failed[0]?.reason || "Could not delete the selected models.");
    }
    if (deleted.length) {
      appendLog("WARN", "models", "all", `deleted ${deleted.length} model${deleted.length === 1 ? "" : "s"}`);
    }
  } catch (error) {
    showToast(error.message || "Could not delete the selected models.");
  } finally {
    if (confirmBtn) confirmBtn.disabled = false;
  }
}


const CAPABILITY_ICONS = {
  Chat: { label: "Chat", path: "M3 3.5h10a1 1 0 0 1 1 1V10a1 1 0 0 1-1 1H8l-3.5 2.5V11H3a1 1 0 0 1-1-1V4.5a1 1 0 0 1 1-1z" },
  Vision: { label: "Vision / Images", path: "M1.5 8s2.8-4.5 6.5-4.5S14.5 8 14.5 8s-2.8 4.5-6.5 4.5S1.5 8 1.5 8z M8 6.2A1.8 1.8 0 1 1 8 9.8 1.8 1.8 0 0 1 8 6.2z" },
  Tools: { label: "Tools / function calling", path: "M10.5 2.8l2.7 2.7-2 1-3.7 3.7-1.7-1.7 3.7-3.7z M4 12.5l2-2" },
  Thinking: { label: "Thinking / reasoning", path: "M8 2.5a4 4 0 0 1 3.2 6.4V11H4.8V8.9A4 4 0 0 1 8 2.5z M6 13h4" },
  Code: { label: "Code", path: "M5.5 4.5 L2.5 8 L5.5 11.5 M10.5 4.5 L13.5 8 L10.5 11.5" },
  Embedding: { label: "Embedding", path: "M2.5 5.5 L8 3 L13.5 5.5 L8 8z M2.5 8 L8 10.5 L13.5 8 M2.5 10.5 L8 13 L13.5 10.5" },
  MoE: { label: "Mixture of Experts", path: "M3 4h3v3H3z M10 4h3v3h-3z M6.5 9.5h3v3h-3z M4.5 7 L8 9.5 M11.5 7 L8 9.5" },
  Uncensored: { label: "Uncensored / abliterated", path: "M8 2.5 L13 4.5V8c0 3-2.2 5-5 5.5C5.2 13 3 11 3 8V4.5z M5.5 10.5 L10.5 5.5" },
  Projector: { label: "Vision projector (mmproj)", path: "M2.5 5h7v6h-7z M9.5 7 L13.5 5v6L9.5 9" },
};
/* v1.5.1: older builds called these Coding / Reasoning. */
const CAPABILITY_ALIASES = { Coding: "Code", Reasoning: "Thinking" };
const CAPABILITY_ORDER = ["Chat", "Vision", "Tools", "Thinking", "Code", "Embedding", "MoE", "Uncensored", "Projector"];
/* Server-card icon slots stay in this order. A missing capability stays in the slot, dimmed. */
const SERVER_CARD_CAP_SLOTS = ["Chat", "Vision", "Code", "Thinking", "Tools", "Uncensored", "Embedding", "MoE", "Projector"];
/* Badges that are facts about the weights, not features you can switch off per server. */
const INFO_ONLY_CAPABILITIES = new Set(["MoE", "Uncensored", "Projector"]);

function canonicalCapability(name) {
  const text = String(name || "").trim();
  return CAPABILITY_ALIASES[text] || text;
}

/* v1.5.5: compact capability markers for <option> labels (approved set). */
const CAPABILITY_MARKERS = [
  ["Thinking", "[T]"],
  ["Code", "[#]"],
  ["Vision", "[V]"],
  ["Uncensored", "[#%$]"],
  ["Chat", "[C]"],
  ["Tools", "[⚙]"],
  ["Embedding", "[E]"],
  ["MoE", "[M]"],
  ["Projector", "[P]"],
  ["Diffusion", "[D]"],
];
const FAVOURITE_MARKER = "[★]";

function capabilityMarkers(model) {
  const caps = new Set(capabilityList(model));
  if (model?.mmproj && !model?.is_projector) caps.add("Projector");
  if (isDiffusionModel(model)) caps.add("Diffusion");
  return CAPABILITY_MARKERS.filter(([cap]) => caps.has(cap)).map(([, marker]) => marker).join("");
}

function modelOptionLabel(model) {
  const storage = modelStorageLabel(model);
  const markers = capabilityMarkers(model);
  const star = model?.favourite ? `${FAVOURITE_MARKER} ` : "";
  if (isDiffusionModel(model)) {
    // v1.5.5: architecture first for image models, plus what is still missing.
    const arch = model.diffusion_arch && model.diffusion_arch !== "Unknown" ? model.diffusion_arch : model.quantisation;
    const missing = Array.isArray(model.diffusion_missing) && model.diffusion_missing.length ? ` · needs ${model.diffusion_missing.join(", ")}` : "";
    return `${star}${model.name} (${arch} · ${model.size_human}) [${storage}]${markers ? ` ${markers}` : ""}${missing}`;
  }
  const split = model.is_split && model.part_count ? ` · ${model.part_count} parts` : "";
  const splitMissing = model.split_warning ? ` · ${model.split_warning}` : "";
  return `${star}${model.name} (${model.quantisation} · ${model.size_human}${split}) [${storage}]${markers ? ` ${markers}` : ""}${splitMissing}`;
}

function favouritesFirst(models) {
  return [...models].sort((a, b) => (b?.favourite ? 1 : 0) - (a?.favourite ? 1 : 0));
}

async function toggleModelCode(model, enabled) {
  if (!model?.id) return;
  try {
    await api(`/api/models/${encodeURIComponent(model.id)}/capabilities`, {
      method: "PUT",
      body: JSON.stringify({ capability: "Code", enabled: Boolean(enabled) }),
    });
    await refreshLibrary();
    renderInstances();
  } catch (error) {
    showToast(error.message || "Could not update the Code capability.", "error");
  }
}

async function toggleFavourite(model) {
  if (!model?.id) return;
  const want = !model.favourite;
  model.favourite = want;
  renderLibraryTable();
  refreshModelSelects();
  try {
    await api(`/api/models/${encodeURIComponent(model.id)}/favourite`, {
      method: "PUT",
      body: JSON.stringify({ favourite: want }),
    });
  } catch (error) {
    model.favourite = !want;
    renderLibraryTable();
    refreshModelSelects();
    showToast(error.message || "Could not update favourites.", "error");
  }
}

function refreshModelSelects() {
  document.querySelectorAll("#instance-model, #instance-standby-model").forEach((select) => {
    const owner = select.closest("#add-server-drawer") ? newServerDraft : selectedServer();
    const kind = serverKind(owner);
    if (select.id === "instance-model") fillModelSelect(select, owner?.model, undefined, { kind });
    else fillModelSelect(select, owner?.standbyModel, "Select a standby .gguf…", { kind });
  });
  document.querySelectorAll("[data-sd-companion]").forEach((select) => {
    const owner = select.closest("#add-server-drawer") ? newServerDraft : selectedServer();
    if (owner) fillCompanionSelect(select, owner);
  });
}

function capabilityList(model) {
  const caps = Array.isArray(model?.capabilities) ? model.capabilities : [];
  const seen = new Set();
  caps.forEach((item) => {
    if (typeof item === "string" && item.trim()) seen.add(canonicalCapability(item));
  });
  return [...seen].sort((a, b) => {
    const ia = CAPABILITY_ORDER.indexOf(a);
    const ib = CAPABILITY_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
}

function modelRecordFor(server) {
  return resolveLibraryModel(server?.model);
}

function capabilitiesForServer(server) {
  // The Thinking icon only appears for models whose metadata advertises Thinking; its state
  // follows the drawer's Thinking / Reasoning checkbox (see enabledCapabilitiesFor).
  const model = modelRecordFor(server);
  if (model) return capabilityList(model);
  const runtime = server?.id ? runtimeFor(server.id) : null;
  return capabilityList({ capabilities: runtime?.detected_capabilities || server?.detectedCapabilities || [] });
}

function modelSupportsThinking(server) {
  return capabilityList(modelRecordFor(server)).includes("Thinking");
}

function makeCapabilityPills(caps) {
  const wrap = document.createElement("div");
  wrap.className = "cap-pills";
  caps.forEach((name) => {
    const pill = document.createElement("span");
    const slug = String(name).toLowerCase().replace(/[^a-z0-9]+/g, "-");
    pill.className = `cap-pill cap-pill--${slug}`;
    pill.dataset.cap = name;
    pill.textContent = name === "Projector" ? "Projector · mmproj" : name;
    pill.title = CAPABILITY_ICONS[name]?.label || name;
    wrap.append(pill);
  });
  return wrap;
}

function normalizeEnabledCapabilities(stored, caps) {
  const flags = {};
  const raw = stored && typeof stored === "object" ? stored : {};
  const source = {};
  Object.keys(raw).forEach((key) => {
    if (typeof raw[key] === "boolean") source[canonicalCapability(key)] = raw[key];
  });
  (caps || []).forEach((name) => {
    if (INFO_ONLY_CAPABILITIES.has(name)) return;
    flags[name] = source[name] !== false;
  });
  Object.keys(source).forEach((name) => {
    if (!(name in flags) && !INFO_ONLY_CAPABILITIES.has(name)) flags[name] = source[name];
  });
  return flags;
}

function enabledCapabilitiesFor(server) {
  const flags = normalizeEnabledCapabilities(server?.enabledCapabilities, capabilitiesForServer(server));
  // Keep the Thinking icon in sync with the Thinking / Reasoning checkbox.
  if ("Thinking" in flags && server && typeof server.thinking === "boolean") flags.Thinking = server.thinking;
  return flags;
}

function isCapabilityEnabled(server, name) {
  const flags = enabledCapabilitiesFor(server);
  return flags[name] !== false;
}

function makeCapabilityIcons(caps, server = null) {
  const wrap = document.createElement("span");
  wrap.className = "cap-icons";
  const ns = "http://www.w3.org/2000/svg";
  const flags = server ? enabledCapabilitiesFor(server) : null;
  const present = new Set(caps);
  const embeddingOnly = Boolean(server) && present.has("Embedding") && !present.has("Chat");
  const names = !server
    ? caps
    : embeddingOnly
      ? SERVER_CARD_CAP_SLOTS.filter((name) => present.has(name))
      : SERVER_CARD_CAP_SLOTS;
  names.forEach((name) => {
    const spec = CAPABILITY_ICONS[name] || { label: name, path: "M4 8h8" };
    const available = !server || present.has(name);
    const toggleable = Boolean(server) && available && !INFO_ONLY_CAPABILITIES.has(name);
    const enabled = available && (flags && toggleable ? flags[name] !== false : true);
    const icon = document.createElement(toggleable ? "button" : "span");
    if (toggleable) icon.type = "button";
    icon.className = `cap-icon cap-icon--${String(name).toLowerCase()}${enabled ? " is-enabled" : " is-disabled"}${toggleable ? "" : " is-info"}`;
    icon.dataset.capability = name;
    const tip = !available
      ? `${name}: not available`
      : toggleable
        ? `${name}: ${enabled ? "Enabled (click to disable)" : "Disabled (click to enable)"}`
        : spec.label;
    icon.title = tip;
    icon.setAttribute("aria-label", tip);
    if (toggleable) icon.setAttribute("aria-pressed", enabled ? "true" : "false");
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", spec.path);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.4");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.append(path);
    icon.append(svg);
    if (toggleable) {
      icon.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        toggleServerCapability(server, name);
      });
    }
    wrap.append(icon);
  });
  return wrap;
}

function kvCacheTitle(kv) {
  const state = String(kv?.state || "ready");
  if (state === "skipped") {
    const reason = String(kv?.reason || "");
    if (/vision|mmproj|projector/i.test(reason)) return "KV cache files not supported with a vision projector";
    return reason ? `KV cache: ${reason}` : "KV cache: skipped";
  }
  if (state === "off") return "KV cache: off";
  return `KV cache: ${state}`;
}

function makeKvCacheIcon(server) {
  if (serverKind(server) !== "llama") return null;
  const engine = server.engine || "llama.cpp";
  if (engine !== "llama.cpp") {
    const icon = document.createElement("span");
    icon.className = "cap-icon cap-icon--kv is-info is-disabled";
    icon.dataset.kvCache = "unsupported";
    const tip = engine === "strata" ? "KV cache: not supported for Strata" : `KV cache: not supported for ${engine}`;
    icon.title = tip;
    icon.setAttribute("aria-label", tip);
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M3 4.2c0-1 2.2-1.7 5-1.7s5 .7 5 1.7-2.2 1.7-5 1.7-5-.7-5-1.7zm0 3.2c0 1 2.2 1.7 5 1.7s5-.7 5-1.7M3 7.4v4.4c0 1 2.2 1.7 5 1.7s5-.7 5-1.7V7.4");
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.4");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.append(path);
    icon.append(svg);
    return icon;
  }
  const kv = kvCacheEnabled ? (kvCacheByServer[server.id] || { state: "ready" }) : { state: "off" };
  const state = String(kv.state || "ready");
  const icon = document.createElement("span");
  const busy = state === "saving" || state === "loading";
  const dim = state === "skipped" || state === "off";
  icon.className = `cap-icon cap-icon--kv is-info${dim ? " is-disabled" : " is-enabled"}${busy ? " is-busy" : ""}`;
  icon.dataset.kvCache = state;
  const tip = kvCacheTitle(kv);
  icon.title = tip;
  icon.setAttribute("aria-label", tip);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M3 4.2c0-1 2.2-1.7 5-1.7s5 .7 5 1.7-2.2 1.7-5 1.7-5-.7-5-1.7zm0 3.2c0 1 2.2 1.7 5 1.7s5-.7 5-1.7M3 7.4v4.4c0 1 2.2 1.7 5 1.7s5-.7 5-1.7V7.4");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.4");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.append(path);
  icon.append(svg);
  return icon;
}

async function toggleServerCapability(server, name) {
  const next = !isCapabilityEnabled(server, name);
  server.enabledCapabilities = { ...enabledCapabilitiesFor(server), [name]: next };
  if (name === "Thinking") {
    server.thinking = next;
    const box = settingsOpenServerId === server.id ? document.querySelector("#instance-thinking") : null;
    if (box) {
      box.checked = next;
      box.dispatchEvent(new CustomEvent("anvil:thinking-sync", { bubbles: true }));
    }
    document.querySelector("#instance-chat-template-thinking")?.dispatchEvent(new Event("refresh-note"));
  }
  persistServers();
  refreshServerRowCapabilities(server.id);
  showToast(`${name} ${next ? "enabled" : "disabled"}`, "success");
  const runtime = runtimeFor(server.id);
  const known = Boolean(runtime && (runtime.status || runtime.id));
  // PATCH when the backend already has this server; otherwise local state rides along on Start.
  if (known && serverRuntimes[server.id]) {
    try {
      const patched = await api(`/api/servers/${encodeURIComponent(server.id)}/capabilities`, {
        method: "PATCH",
        body: JSON.stringify({ capability: name, enabled: next }),
      });
      if (patched?.enabled_capabilities) {
        server.enabledCapabilities = {
          ...enabledCapabilitiesFor(server),
          ...patched.enabled_capabilities,
        };
        persistServers();
      }
      if (patched?.server) serverRuntimes[server.id] = patched.server;
      pullBackendLogs();
    } catch (error) {
      server.enabledCapabilities = { ...enabledCapabilitiesFor(server), [name]: !next };
      persistServers();
      refreshServerRowCapabilities(server.id);
      showToast(error.message || "Could not update that capability.", "error");
    }
  }
}

function runtimeFor(serverId) {
  return serverRuntimes[serverId] || { status: "stopped", progress: 0, status_text: "" };
}

function fallbackInfoUrl(model) {
  const query = encodeURIComponent(model?.name || model?.filename || "gguf");
  return `https://huggingface.co/models?search=${query}`;
}


/* === v1.5.0: GGUF-RADAR (MIT-credited to Root0ne/gguf-radar) === */
const RADAR_LABELS = { CLEAN: "CLEAN", WARNING: "WARNING", MALICIOUS: "MALICIOUS", ERROR: "ERROR" };

function radarApplies(model) {
  const format = String(model?.format || "").toLowerCase();
  if (format) return format === "gguf";
  const name = String(model?.filename || model?.path || model?.name || "").toLowerCase();
  return name.endsWith(".gguf");
}

function serverRadarBadge(server) {
  const radarRecord = modelRecordFor(server)?.radar;
  if (radarRecord?.verdict) return radarBadge(radarRecord, { compact: true });
  const badge = document.createElement("span");
  badge.className = "radar-badge is-unscanned is-compact";
  badge.textContent = "NOT SCANNED";
  badge.title = "GGUF-Radar has not scanned this file yet";
  return badge;
}

function radarBadge(radar, { compact = false } = {}) {
  const badge = document.createElement("span");
  const verdict = radar?.verdict && RADAR_LABELS[radar.verdict] ? radar.verdict : "";
  badge.className = `radar-badge is-${verdict ? verdict.toLowerCase() : "unscanned"}${compact ? " is-compact" : ""}`;
  badge.textContent = verdict ? RADAR_LABELS[verdict] : "Not scanned";
  const count = (radar?.findings || []).length;
  badge.title = verdict
    ? `GGUF-Radar: ${verdict}${count ? ` · ${count} finding${count === 1 ? "" : "s"}` : ""}${radar?.error ? ` · ${radar.error}` : ""}`
    : "GGUF-Radar has not scanned this file yet";
  return badge;
}

function radarFindingsList(findings) {
  const list = document.createElement("ul");
  list.className = "radar-findings";
  (findings || []).forEach((item) => {
    const li = document.createElement("li");
    const sev = document.createElement("span");
    sev.className = `radar-sev is-${String(item.severity || "info").toLowerCase()}`;
    sev.textContent = item.severity || "INFO";
    const text = document.createElement("span");
    text.className = "radar-finding-text";
    text.textContent = item.description || item.category || "Finding";
    li.append(sev, text);
    if (item.key) {
      const key = document.createElement("code");
      key.textContent = item.key;
      li.append(key);
    }
    if (item.snippet) {
      const snip = document.createElement("code");
      snip.className = "radar-snippet";
      snip.textContent = item.snippet;
      li.append(snip);
    }
    list.append(li);
  });
  return list;
}

function modelLocation(model) {
  const raw = String(model?.location || "").toUpperCase();
  if (raw === "NAS" || raw === "REMOTE" || raw === "LOCAL") return raw;
  const path = String(model?.folder || model?.path || "");
  return path.startsWith("/mnt/") || path.startsWith("/media/") ? "NAS" : "LOCAL";
}

function makeLocationPill(model) {
  const where = modelLocation(model);
  const pill = document.createElement("span");
  pill.className = `location-pill is-${where.toLowerCase()}`;
  pill.textContent = where;
  pill.title = `${where === "LOCAL" ? "Local disk" : "Network share"}: ${model?.path || model?.folder || ""}`;
  pill.setAttribute("aria-label", pill.title);
  return pill;
}

function radarDetails(radar, { badge = true } = {}) {
  const wrap = document.createElement("div");
  wrap.className = "radar-row";
  if (badge) wrap.append(radarBadge(radar));
  const findings = radar?.findings || [];
  if (findings.length) {
    const details = document.createElement("details");
    details.className = "radar-details";
    const summary = document.createElement("summary");
    summary.textContent = `${findings.length} finding${findings.length === 1 ? "" : "s"}`;
    details.append(summary, radarFindingsList(findings));
    wrap.append(details);
  } else if (radar?.error) {
    const err = document.createElement("span");
    err.className = "hint";
    err.textContent = radar.error;
    wrap.append(err);
  }
  return wrap;
}

function applyRadarResults(results) {
  Object.entries(results || {}).forEach(([id, radar]) => {
    const model = libraryModels.find((item) => item.id === id);
    if (model) model.radar = radar;
  });
}

function radarTotalsText(totals, count, skipped = 0) {
  const t = totals || {};
  const skippedNote = skipped ? ` · ${skipped} skipped (not GGUF)` : "";
  return `${count} model${count === 1 ? "" : "s"} scanned · ${t.CLEAN || 0} clean · ${t.WARNING || 0} warning · ${t.MALICIOUS || 0} malicious${t.ERROR ? ` · ${t.ERROR} error` : ""}${skippedNote}`;
}

async function radarScanLibrary({ force = false } = {}) {
  try {
    const data = await withBusy("Scanning library with GGUF-Radar…", () => api("/api/radar/scan-library", {
      method: "POST",
      body: JSON.stringify({ force }),
    }));
    applyRadarResults(data?.results);
    renderLibraryTable();
    renderInstances();
    const text = radarTotalsText(data?.totals, data?.count || 0, data?.skipped_not_gguf || 0);
    const summary = document.getElementById("radar-settings-summary");
    if (summary) summary.textContent = `Last scan: ${text}.`;
    const kind = data?.totals?.MALICIOUS ? "error" : data?.totals?.WARNING ? "warning" : "success";
    showToast(`GGUF-Radar: ${text}.`, kind);
  } catch (error) {
    showToast(error.message || "GGUF-Radar scan failed.", "error");
  }
}

async function radarScanModel(model) {
  try {
    const data = await withBusy(`Scanning ${model.name}…`, () => api("/api/radar/scan", {
      method: "POST",
      body: JSON.stringify({ model_id: model.id, force: true }),
    }));
    model.radar = data?.radar || null;
    renderLibraryTable();
    renderInstances();
    const verdict = model.radar?.verdict || "ERROR";
    showToast(`GGUF-Radar: ${model.name} is ${verdict}.`, verdict === "CLEAN" ? "success" : verdict === "MALICIOUS" ? "error" : "warning");
  } catch (error) {
    showToast(error.message || "GGUF-Radar scan failed.", "error");
  }
}

async function radarSanitizeModel(model) {
  const radar = model.radar || {};
  if (!radar.can_sanitize) {
    showToast(radar.sanitize_block_reason || "This file cannot be sanitized.", "error");
    return;
  }
  const ok = window.confirm(
    `Sanitize ${model.name}?\n\nGGUF-Radar will rebuild the file without the flagged chat template / metadata and any hidden trailing bytes. ` +
    "Model weights are copied byte-for-byte. The original is kept next to it as a .radar-bak backup.",
  );
  if (!ok) return;
  try {
    const data = await withBusy(`Sanitizing ${model.name}…`, () => api("/api/radar/sanitize", {
      method: "POST",
      body: JSON.stringify({ model_id: model.id, keep_backup: true }),
    }));
    await refreshLibrary();
    const updated = libraryModels.find((item) => item.id === (data?.id || model.id));
    if (updated && data?.radar) updated.radar = data.radar;
    renderLibraryTable();
    renderInstances();
    const verdict = data?.after?.verdict || data?.radar?.verdict || "unknown";
    showToast(`Sanitized ${model.name} — re-scan: ${verdict}.`, verdict === "CLEAN" ? "success" : "warning", data?.backup_path ? `Backup: ${data.backup_path}` : "");
  } catch (error) {
    showToast(error.message || "Sanitize failed.", "error");
  }
}

/* v1.5.5 (item 15): architecture + required components (present / missing) in the Library. */
function libraryDiffusionDetails(model) {
  const wrap = document.createElement("div");
  wrap.className = "library-diffusion";
  const arch = document.createElement("span");
  arch.className = "sd-arch";
  if (model.diffusion_role === "model") {
    arch.textContent = model.diffusion_arch && model.diffusion_arch !== "Unknown" ? model.diffusion_arch : "Unknown architecture";
    wrap.append(arch);
    const items = diffusionRequirementItems(model);
    if (items.length) {
      const list = document.createElement("span");
      list.className = "sd-components-inline";
      items.forEach((item) => {
        const chip = document.createElement("span");
        chip.className = `sd-component-chip is-${item.state}`;
        chip.dataset.component = item.id;
        chip.textContent = `${item.state === "missing" ? "✗" : item.state === "optional" ? "○" : "✓"} ${item.label}`;
        chip.title = item.state === "missing" ? `Missing — put a ${item.label} file in your models folder` : (item.matches?.[0] || item.label);
        list.append(chip);
      });
      wrap.append(list);
    } else {
      const note = document.createElement("span");
      note.className = "sd-components-inline";
      note.textContent = "single file — nothing else needed";
      wrap.append(note);
    }
  } else {
    arch.textContent = model.diffusion_arch || model.diffusion_label || "Diffusion component";
    wrap.append(arch);
  }
  if (model.legacy_image_dir) {
    const move = document.createElement("button");
    move.type = "button";
    move.className = "btn btn-ghost btn-compact";
    move.dataset.migrateDiffusion = "1";
    move.textContent = "Move to main models folder";
    move.title = "This file is in the old Image Generation folder. Move every file from there into the main models folder.";
    move.addEventListener("click", (event) => {
      event.preventDefault();
      migrateLegacyDiffusion();
    });
    wrap.append(move);
  }
  return wrap;
}

async function migrateLegacyDiffusion() {
  let status;
  try {
    status = await api("/api/models/diffusion/legacy");
  } catch (error) {
    showToast(error.message || "Could not read the old image-model folder.", "error");
    return;
  }
  if (!status?.count) {
    showToast("The old image-model folder is already empty.");
    return;
  }
  const ok = window.confirm(`Move ${status.count} file(s) from ${status.legacy_dir} to ${status.target_dir}? Diffusion servers and the Image Generation setting are updated to the new paths.`);
  if (!ok) return;
  try {
    const result = await api("/api/models/diffusion/migrate", { method: "POST" });
    const mapping = Object.fromEntries((result?.moved || []).map((item) => [item.from, item.to]));
    servers.forEach((server) => {
      SD_COMPANIONS.forEach(([key]) => {
        if (mapping[server[key]]) server[key] = mapping[server[key]];
      });
      if (mapping[server.model]) server.model = mapping[server.model];
    });
    persistServers();
    if (Array.isArray(result?.models)) libraryModels = result.models;
    renderLibraryTable();
    refreshModelSelects();
    const skipped = (result?.skipped || []).length;
    const failed = (result?.failed || []).length;
    showToast(`Moved ${(result?.moved || []).length} file(s) to ${result?.target_dir}.${skipped ? ` ${skipped} skipped (already there).` : ""}${failed ? ` ${failed} failed.` : ""}`, failed ? "error" : "success");
  } catch (error) {
    showToast(error.message || "Could not move the files.", "error");
  }
}

function renderLibraryTable() {
  const body = document.getElementById("library-table-body");
  const pill = document.getElementById("library-count-pill");
  const pager = document.getElementById("library-pager");
  const moreBtn = document.getElementById("library-show-more");
  const allBtn = document.getElementById("library-show-all");
  const lessBtn = document.getElementById("library-show-less");
  const filtered = filteredLibraryModels();
  pruneLibrarySelection();
  if (pill) {
    const total = libraryModels.length;
    if (libraryFilter.trim() && total) {
      pill.textContent = `${filtered.length} of ${total} model${total === 1 ? "" : "s"}`;
    } else {
      pill.textContent = `${total} model${total === 1 ? "" : "s"}`;
    }
  }
  if (libraryVisible < LIBRARY_PAGE_SIZE) libraryVisible = LIBRARY_PAGE_SIZE;
  if (libraryVisible > filtered.length) libraryVisible = Math.max(LIBRARY_PAGE_SIZE, filtered.length);
  const visible = filtered.slice(0, libraryVisible);
  const remaining = Math.max(0, filtered.length - visible.length);
  if (pager) pager.hidden = filtered.length <= LIBRARY_PAGE_SIZE;
  if (moreBtn) {
    moreBtn.hidden = remaining <= 0;
    const next = Math.min(LIBRARY_PAGE_SIZE, remaining);
    moreBtn.textContent = remaining > 0
      ? `Show ${next} more (${remaining} remaining)`
      : "Show more";
  }
  if (allBtn) allBtn.hidden = remaining <= 0;
  if (lessBtn) lessBtn.hidden = libraryVisible <= LIBRARY_PAGE_SIZE || filtered.length <= LIBRARY_PAGE_SIZE;
  if (!body) return;
  body.replaceChildren();
  if (!filtered.length && !preparedModels.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "empty-cell";
    td.textContent = libraryModels.length
      ? "No models match this filter."
      : "No .gguf files found in your configured folders yet.";
    tr.append(td);
    body.append(tr);
    renderLibraryBulkBar();
    return;
  }
  visible.forEach((model) => {
    const writable = Boolean(model.writable);
    const tr = document.createElement("tr");
    if (!writable) tr.classList.add("is-readonly");
    const checkCell = document.createElement("td");
    checkCell.className = "col-check";
    const checkLabel = document.createElement("label");
    checkLabel.className = "check-field library-row-check";
    const check = document.createElement("input");
    check.type = "checkbox";
    check.dataset.selectModel = model.id;
    check.checked = selectedModelIds.has(model.id);
    check.disabled = !writable;
    check.setAttribute("aria-label", writable ? `Select ${model.name}` : `${model.name} is read-only`);
    if (!writable) check.title = "Read-only";
    checkLabel.append(check);
    checkCell.append(checkLabel);
    const name = document.createElement("td");
    const strong = document.createElement("strong");
    strong.textContent = model.name;
    // v1.5.5: ★ favourite toggle (saved on the host, listed first everywhere).
    const star = document.createElement("button");
    star.type = "button";
    star.className = `favourite-star${model.favourite ? " is-favourite" : ""}`;
    star.dataset.favouriteModel = model.id;
    star.textContent = model.favourite ? "★" : "☆";
    star.setAttribute("aria-pressed", model.favourite ? "true" : "false");
    star.setAttribute("aria-label", model.favourite ? `Remove ${model.name} from favourites` : `Add ${model.name} to favourites`);
    star.title = model.favourite ? "Favourite — listed first" : "Mark as favourite";
    star.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      toggleFavourite(model);
    });
    const nameLine = document.createElement("span");
    nameLine.className = "library-name-line";
    nameLine.append(star, strong);
    name.append(nameLine);
    const caps = capabilityList(model);
    // v1.5.2: one pill row — capabilities, then the GGUF-Radar verdict, then LOCAL / NAS.
    const pills = makeCapabilityPills(caps);
    pills.classList.add("library-pills");
    if (!model.is_projector && !isDiffusionModel(model)) {
      const codeOn = caps.includes("Code");
      const codeToggle = document.createElement("button");
      codeToggle.type = "button";
      codeToggle.className = `cap-pill cap-pill--code${codeOn ? "" : " is-off"}`;
      codeToggle.textContent = codeOn ? "Code" : "Code off";
      codeToggle.title = codeOn ? "Code is on for this model. Click to turn it off." : "Code is off for this model. Click to turn it on.";
      codeToggle.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        toggleModelCode(model, !codeOn);
      });
      pills.append(codeToggle);
    }
    if (radarApplies(model)) pills.append(radarBadge(model.radar, { compact: true }));
    pills.append(makeLocationPill(model));
    (model.engines || []).forEach((engineName) => {
      const tag = document.createElement("span");
      tag.className = "pill";
      tag.textContent = engineName;
      pills.append(tag);
    });
    (model.engines_uncertain || []).forEach((engineName) => {
      const tag = document.createElement("span");
      tag.className = "pill";
      tag.textContent = `${engineName}?`;
      tag.title = (model.engine_notes || []).join(" ");
      pills.append(tag);
    });
    if (isDiffusionModel(model)) {
      const diffusionPill = document.createElement("span");
      diffusionPill.className = "pill diffusion-pill";
      diffusionPill.textContent = "DIFFUSION";
      diffusionPill.title = model.diffusion_label || "Image generation (stable-diffusion.cpp)";
      pills.prepend(diffusionPill);
    }
    name.append(pills);
    if (isDiffusionModel(model)) name.append(libraryDiffusionDetails(model));
    if (model.is_split) {
      const splitNote = document.createElement("span");
      splitNote.className = model.split_complete === false ? "library-split-note is-missing" : "library-split-note";
      splitNote.textContent = model.split_warning || `${model.parts_label || `${model.part_count} parts`} — llama.cpp loads part 1 and finds the rest in the same folder.`;
      name.append(splitNote);
    }
    if (!model.is_projector && model.mmproj) {
      const paired = document.createElement("span");
      paired.className = "mmproj-note";
      paired.textContent = `Vision projector: ${String(model.mmproj).split("/").pop()}`;
      paired.title = model.mmproj;
      name.append(paired);
    }
    if (radarApplies(model)) {
      const radarExtra = radarDetails(model.radar, { badge: false });
      if (radarExtra.childElementCount) name.append(radarExtra);
    }
    const quant = document.createElement("td");
    const pillEl = document.createElement("span");
    pillEl.className = "quant-pill";
    pillEl.textContent = model.quantisation;
    quant.append(pillEl);
    const size = document.createElement("td");
    size.textContent = model.is_split && model.parts_label
      ? `${model.size_human} · ${model.parts_label}`
      : model.size_human;
    // v1.5.1: the <td> stays a normal table cell (one continuous row divider); the flex
    // layout lives on an inner wrapper so the buttons centre vertically.
    const actionsCell = document.createElement("td");
    actionsCell.className = "actions-cell";
    const actions = document.createElement("div");
    actions.className = "row-actions actions-wrap";
    actionsCell.append(actions);
    const load = document.createElement("button");
    load.type = "button";
    load.className = "btn btn-ghost btn-compact load-into-btn";
    load.dataset.openLoadMenu = "1";
    load.dataset.modelId = model.id;
    load.setAttribute("aria-haspopup", "menu");
    load.setAttribute("aria-expanded", "false");
    const caret = document.createElement("span");
    caret.setAttribute("aria-hidden", "true");
    caret.textContent = "▾";
    load.append("Load into ", caret);
    if (model.is_projector) {
      load.disabled = true;
      load.title = "Vision projector — paired automatically with its model (Server Settings → Vision Projector)";
    } else if (model.is_split && model.split_complete === false) {
      load.disabled = true;
      load.title = model.split_warning
        ? `${model.split_warning}. Put the missing file(s) in the same folder before starting a server.`
        : "This split model is missing one or more parts.";
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-danger btn-compact";
    remove.dataset.removeModel = model.id;
    if (writable) {
      remove.textContent = "Delete";
    } else {
      remove.textContent = "Read-only";
      remove.disabled = true;
      remove.title = "Read-only — this model is on a read-only mount";
    }
    const info = document.createElement("a");
    info.className = "btn btn-ghost btn-compact btn-info-link";
    info.href = model.info_url || fallbackInfoUrl(model);
    info.target = "_blank";
    info.rel = "noopener noreferrer";
    info.textContent = "Info ↗";
    info.setAttribute("aria-label", `Model info for ${model.name}`);
    actions.append(load, info);
    if (radarApplies(model)) {
      const scan = document.createElement("button");
      scan.type = "button";
      scan.className = "btn btn-ghost btn-compact radar-scan-btn";
      scan.textContent = "Scan";
      scan.title = "Scan this file with GGUF-Radar";
      scan.addEventListener("click", (event) => {
        event.preventDefault();
        radarScanModel(model);
      });
      actions.append(scan);
    }
    if (canCopyToLocal(model)) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "btn btn-accent-outline btn-compact copy-local-btn";
      copyBtn.textContent = "Copy to Local";
      copyBtn.title = "Copy this model from remote / NAS storage to a local disk folder. The original is left untouched.";
      copyBtn.setAttribute("aria-label", `Copy ${model.name} to local disk`);
      copyBtn.addEventListener("click", (event) => {
        event.preventDefault();
        openCopyLocalModal(model);
      });
      actions.append(copyBtn);
    }
    const verdict = radarApplies(model) ? model.radar?.verdict : "";
    if (verdict === "WARNING" || verdict === "MALICIOUS") {
      const sanitize = document.createElement("button");
      sanitize.type = "button";
      sanitize.className = "btn btn-accent-outline btn-compact radar-sanitize-btn";
      sanitize.textContent = "Sanitize";
      if (!model.radar.can_sanitize) {
        sanitize.disabled = true;
        sanitize.title = model.radar.sanitize_block_reason || "Read-only — Sanitize only works on writable local folders";
        sanitize.setAttribute("aria-label", `Sanitize unavailable: ${sanitize.title}`);
      } else {
        sanitize.title = "Rebuild a clean copy without the flagged template/metadata (backup kept)";
        sanitize.addEventListener("click", (event) => {
          event.preventDefault();
          radarSanitizeModel(model);
        });
      }
      actions.append(sanitize);
    }
    actions.append(remove);
    tr.append(checkCell, name, quant, size, actionsCell);
    body.append(tr);
  });
  preparedModels.forEach((item) => {
    const tr = document.createElement("tr");
    const checkCell = document.createElement("td");
    const name = document.createElement("td");
    const strong = document.createElement("strong");
    strong.textContent = item.name;
    const pill = document.createElement("span");
    pill.className = "pill";
    pill.textContent = "STRATA PREPARED";
    name.append(strong, " ", pill);
    const quant = document.createElement("td");
    quant.textContent = "prepared";
    const size = document.createElement("td");
    size.textContent = item.size_human || "";
    const actionsCell = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-danger btn-compact";
    remove.textContent = "Delete";
    remove.addEventListener("click", (event) => {
      event.preventDefault();
      deletePreparedModel(item);
    });
    actionsCell.append(remove);
    tr.append(checkCell, name, quant, size, actionsCell);
    body.append(tr);
  });
  renderLibraryBulkBar();
}

function scanToast(data, prefix) {
  const folders = data?.folder_count ?? 0;
  const models = data?.count ?? 0;
  return `${prefix} Scanned ${folders} folder${folders === 1 ? "" : "s"} · ${models} model${models === 1 ? "" : "s"} found.`;
}

async function addOrRescanFolder(path, { recursive = true } = {}) {
  return withBusy("Scanning models…", async () => {
    let already = false;
    try {
      await api("/api/models/folders", {
        method: "POST",
        body: JSON.stringify({ path, create_if_missing: false, recursive }),
      });
    } catch (error) {
      if (error.status === 409 || /already configured/i.test(error.message || "")) {
        already = true;
      } else {
        throw error;
      }
    }
    const data = await refreshLibrary({ scan: true });
    resetLibraryPager();
    renderLibraryTable();
    if (already) {
      showToast(`That folder is already in the list. ${scanToast(data, "").trim()}`);
      appendLog("INFO", "models", "all", `folder already added, scanned ${path}`);
    } else {
      showToast(scanToast(data, "Added folder."));
      appendLog("INFO", "models", "all", `added folder ${path}`);
    }
    return data;
  });
}

async function scanNow() {
  try {
    const data = await withBusy("Scanning models…", () => refreshLibrary({ scan: true }));
    showToast(`Scanned ${data.folder_count} folder${data.folder_count === 1 ? "" : "s"} · ${data.count} model${data.count === 1 ? "" : "s"} found.`);
    appendLog("INFO", "models", "all", `scanned ${data.folder_count} folders, ${data.count} models`);
  } catch (error) {
    showToast(error.message || "Scan failed.");
  }
}

async function toggleFolderRecursive(path, recursive) {
  try {
    await api("/api/models/folders", {
      method: "PATCH",
      body: JSON.stringify({ path, recursive }),
    });
    const data = await refreshLibrary({ scan: true });
    showToast(`Subfolder scanning ${recursive ? "on" : "off"} for ${path}. Scanned ${data.count} model${data.count === 1 ? "" : "s"}.`);
  } catch (error) {
    showToast(error.message || "Could not update that folder.");
    await refreshLibrary();
  }
}

async function removeFolder(path) {
  if (!window.confirm(`Remove ${path} from the configured folders? Files on disk will not be deleted.`)) return;
  try {
    await api(`/api/models/folders?path=${encodeURIComponent(path)}`, { method: "DELETE" });
    await refreshLibrary();
    showToast("Folder removed from the configuration.");
  } catch (error) {
    showToast(error.message || "Could not remove that folder.");
  }
}

function removeModel(modelId) {
  openDeleteModal([modelId]);
}

function assignModelToServer(modelId, serverId) {
  const model = modelById(modelId);
  const server = servers.find((item) => item.id === serverId);
  if (!model || !server) {
    showToast("That model or server is no longer available.");
    return;
  }
  if (model.is_split && model.split_complete === false) {
    showToast(model.split_warning
      ? `${model.name}: ${model.split_warning}. Put the missing file(s) in the same folder first.`
      : `${model.name} is missing one or more split parts.`, "error");
    return;
  }
  if (!modelFitsServer(model, server)) {
    showToast(isDiffusionModel(model)
      ? `${model.name} is a diffusion model — add an Image · Stable Diffusion server to load it.`
      : `${serverLabel(server)} is an image server — it only takes diffusion models.`, "error");
    return;
  }
  server.model = model.id;
  if (serverKind(server) === "diffusion") {
    noteClearedCompanions(server, model, resetIncompatibleCompanions(server, model));
    autoFillCompanions(server, model);
  }
  selectedServerId = server.id;
  persistServers();
  renderInstances();
  showToast(`Assigned ${model.name} to ${serverLabel(server)}.`);
  appendLog("INFO", server.name, server.id, `assigned ${model.name}`);
}

function hideBrowseForms() {
  const mkdir = document.getElementById("browse-mkdir-form");
  const confirm = document.getElementById("browse-delete-confirm");
  if (mkdir) mkdir.hidden = true;
  if (confirm) confirm.hidden = true;
  const name = document.getElementById("browse-mkdir-name");
  if (name) name.value = "";
  pendingBrowseDelete = null;
}

function setBrowseMode(mode) {
  browseMode = mode === "upload" ? "upload" : "library";
  const title = document.getElementById("browse-folder-title");
  const selectBtn = document.getElementById("browse-select-btn");
  if (title) {
    title.textContent = browseMode === "upload" ? "Select Upload Destination" : "Browse folders";
  }
  if (selectBtn) {
    selectBtn.textContent = browseMode === "upload" ? "Use This Folder" : "Select This Folder";
  }
}

async function openBrowseModal({ mode = "library", path } = {}) {
  const modal = document.getElementById("browse-folder-modal");
  if (!modal) return;
  setBrowseMode(mode);
  hideBrowseForms();
  modal.hidden = false;
  let start = path || browsePath || "/";
  if (mode === "upload") {
    start = path || document.getElementById("upload-folder")?.value || customUploadFolder?.path || browsePath || "/";
    if (start === CHOOSE_CUSTOM_PATH) start = customUploadFolder?.path || browsePath || "/";
  }
  await loadBrowse(start);
}

function closeBrowseModal() {
  const modal = document.getElementById("browse-folder-modal");
  if (modal) modal.hidden = true;
  hideBrowseForms();
  const focusId = browseMode === "upload" ? "upload-browse-btn" : "browse-folder-btn";
  document.getElementById(focusId)?.focus();
}

function updateBrowseWritableState(data) {
  browseWritable = Boolean(data?.writable);
  const note = document.getElementById("browse-readonly-note");
  const mkdirBtn = document.getElementById("browse-mkdir-btn");
  const selectBtn = document.getElementById("browse-select-btn");
  if (note) {
    if (browseWritable) {
      note.textContent = "";
      note.hidden = true;
    } else {
      note.textContent = "This directory is read-only. You can browse it, but you cannot upload here, create a folder, or delete folders.";
      note.hidden = false;
    }
  }
  if (mkdirBtn) mkdirBtn.disabled = !browseWritable;
  if (selectBtn && browseMode === "upload") selectBtn.disabled = !browseWritable;
  else if (selectBtn) selectBtn.disabled = false;
}

async function loadBrowse(path) {
  try {
    hideBrowseForms();
    const query = path ? `?path=${encodeURIComponent(path)}` : "";
    const data = await withBusy("Loading folder…", () => api(`/api/models/browse${query}`));
    lastBrowseData = data;
    browsePath = data.current;
    const current = document.getElementById("browse-current");
    if (current) current.textContent = data.current;
    const up = document.getElementById("browse-up-btn");
    if (up) up.disabled = !data.parent;
    up && (up.dataset.parent = data.parent || "");
    updateBrowseWritableState(data);
    const list = document.getElementById("browse-list");
    if (!list) return;
    list.replaceChildren();
    if (!data.entries?.length) {
      const empty = document.createElement("div");
      empty.className = "browse-empty";
      empty.textContent = "No subfolders in this directory.";
      list.append(empty);
      return;
    }
    data.entries.forEach((entry) => {
      const row = document.createElement("div");
      row.className = "browse-row";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "browse-item";
      btn.dataset.browsePath = entry.path;
      btn.textContent = entry.name;
      row.append(btn);
      if (entry.deletable) {
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "btn btn-ghost btn-compact browse-delete";
        remove.dataset.deleteBrowse = entry.path;
        remove.dataset.deleteBrowseName = entry.name;
        remove.setAttribute("aria-label", `Delete folder ${entry.name}`);
        remove.title = "Delete folder";
        remove.textContent = "Delete";
        row.append(remove);
      }
      list.append(row);
    });
  } catch (error) {
    showToast(error.message || "Could not browse that folder.");
  }
}

async function selectBrowsedFolder() {
  const path = browsePath;
  if (!path) {
    showToast("Choose a folder first.");
    return;
  }
  if (browseMode === "upload") {
    if (!browseWritable) {
      showToast("Choose a writable folder for uploads.");
      return;
    }
    customUploadFolder = {
      path,
      writable: true,
      free_bytes: lastBrowseData?.free_bytes || 0,
      free_human: lastBrowseData?.free_human || "",
    };
    fillUploadDestinations({ upload_folders: uploadFolders, readonly_folders: readonlyFolders });
    const select = document.getElementById("upload-folder");
    if (select) select.value = path;
    closeBrowseModal();
    showToast(`Upload destination set to ${path}.`);
    return;
  }
  const recursive = document.getElementById("folder-recursive")?.checked ?? true;
  closeBrowseModal();
  try {
    await addOrRescanFolder(path, { recursive });
  } catch (error) {
    showToast(error.message || "Could not add that folder.");
  }
}

function showBrowseMkdirForm() {
  if (!browseWritable) return;
  document.getElementById("browse-delete-confirm") && (document.getElementById("browse-delete-confirm").hidden = true);
  const form = document.getElementById("browse-mkdir-form");
  if (!form) return;
  form.hidden = false;
  document.getElementById("browse-mkdir-name")?.focus();
}

function hideBrowseMkdirForm() {
  const form = document.getElementById("browse-mkdir-form");
  if (form) form.hidden = true;
  const name = document.getElementById("browse-mkdir-name");
  if (name) name.value = "";
}

async function createBrowsedFolder() {
  const input = document.getElementById("browse-mkdir-name");
  const name = (input?.value || "").trim();
  if (!name) {
    showToast("Enter a folder name first.");
    input?.focus();
    return;
  }
  try {
    const created = await api("/api/models/browse/mkdir", {
      method: "POST",
      body: JSON.stringify({ parent_path: browsePath, name }),
    });
    hideBrowseMkdirForm();
    showToast(`Created ${created.name || name}.`);
    await loadBrowse(browsePath);
  } catch (error) {
    showToast(error.message || "Could not create that folder.");
  }
}

function requestBrowseDelete(path, name) {
  pendingBrowseDelete = { path, name };
  hideBrowseMkdirForm();
  const box = document.getElementById("browse-delete-confirm");
  const summary = document.getElementById("browse-delete-summary");
  if (summary) summary.textContent = `Delete folder “${name}”? It must be empty.`;
  if (box) box.hidden = false;
}

async function confirmBrowseDelete() {
  if (!pendingBrowseDelete) return;
  const { path, name } = pendingBrowseDelete;
  try {
    await api("/api/models/browse/rmdir", {
      method: "DELETE",
      body: JSON.stringify({ path }),
    });
    pendingBrowseDelete = null;
    const box = document.getElementById("browse-delete-confirm");
    if (box) box.hidden = true;
    showToast(`Deleted ${name}.`);
    await loadBrowse(browsePath);
  } catch (error) {
    showToast(error.message || "Could not delete that folder.");
  }
}

function handleUploadFolderChange(select) {
  if (!select) return;
  if (select.value === CHOOSE_CUSTOM_PATH) {
    const fallback = customUploadFolder?.path || uploadFolders.find((folder) => folder.default_upload)?.path || uploadFolders[0]?.path || "";
    select.value = fallback;
    openBrowseModal({ mode: "upload", path: fallback || browsePath || "/" });
  }
}

function inferToastKind(message, kind) {
  if (kind) return kind;
  const text = String(message || "").toLowerCase();
  if (/(fail|error|invalid|could not|not allowed|already (in use|used|exists)|please enter|choose a writable|only \.gguf|too small|does not match)/.test(text)) {
    return "error";
  }
  if (/(cleared|added|deleted|finished|uploaded|saved|removed|cancelled)/.test(text)) {
    return "success";
  }
  return "info";
}

function hideToast() {
  const toast = document.getElementById("toast");
  if (toast) toast.hidden = true;
  window.clearTimeout(showToast._timer);
}

/* Notifications bell allow-list: errors/warnings always; everything else only when
   the caller opts in (downloads, uploads, server lifecycle, updates). */
function shouldNotify(kind, options) {
  if (options?.notify === false) return false;
  if (options?.notify === true) return true;
  return kind === "error" || kind === "warning";
}

function notifyOnly(title, kind = "info", detail = "") {
  pushNotification({ title, detail, kind });
}

function showToast(message, kind, detail, options) {
  const toast = document.getElementById("toast");
  const card = document.getElementById("toast-card");
  const icon = document.getElementById("toast-icon");
  const titleEl = document.getElementById("toast-title");
  const detailEl = document.getElementById("toast-detail");
  if (!toast || !card || !titleEl) return;
  let title = String(message || "");
  let extra = detail ? String(detail) : "";
  if (!extra && title.includes("\n")) {
    const parts = title.split("\n");
    title = parts[0];
    extra = parts.slice(1).join("\n");
  }
  const resolved = inferToastKind(title, kind);
  const icons = { success: "✓", error: "!", warning: "!", info: "i" };
  card.className = `popout-card is-${resolved}`;
  if (icon) icon.textContent = icons[resolved] || "i";
  titleEl.textContent = title;
  if (detailEl) {
    detailEl.textContent = extra;
    detailEl.hidden = !extra;
  }
  toast.hidden = false;
  card.focus({ preventScroll: true });
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(hideToast, resolved === "error" ? 3000 : 1800);
  if (shouldNotify(resolved, options)) {
    pushNotification({ title, detail: extra, kind: resolved });
  }
}

function nowStamp() {
  return new Date().toLocaleTimeString("en-GB", { hour12: false });
}

function appendLog(level, source, instance, msg) {
  logState.lines.push({
    time: nowStamp(),
    level,
    source,
    instance: instance || "all",
    msg,
  });
  renderLogs();
}

const serverDefaults = { context: 2048, layers: 0, threads: 0, has_gpu: false, llama_test_builds: [] };

function normalizeReserveByGpu(value) {
  const out = {};
  if (!value || typeof value !== "object" || Array.isArray(value)) return out;
  Object.entries(value).forEach(([key, raw]) => {
    const idx = Number(key);
    const mib = Number(raw);
    if (Number.isInteger(idx) && idx >= 0 && Number.isFinite(mib)) out[String(idx)] = Math.max(0, Math.min(65536, Math.round(mib)));
  });
  return out;
}

function strataGeometryIsQ4(status) {
  // Use this server's geometry. A host can have both default and q4_lite builds.
  if (!status) return true;
  const geometry = String(status.geometry || status.engine_geometry || "");
  if (geometry) return geometry.includes("q4");
  if (status.q4_lite === true) return true;
  if (status.q4_lite === false) return false;
  return true;
}

function applyStrataReserveLock(panel, q4, note) {
  const reserveCards = panel.querySelector("#instance-strata-vram-cards");
  if (!reserveCards) return;
  let reserveNote = reserveCards.querySelector(".strata-reserve-note");
  const text = note || "q4-lite takes one VRAM reserve. Per-card values are not passed to this engine.";
  if (q4) {
    if (!reserveNote) {
      reserveNote = document.createElement("small");
      reserveNote.className = "hint field-full strata-reserve-note";
      reserveCards.append(reserveNote);
    }
    const values = [...reserveCards.querySelectorAll("input")].map((input) => Number(input.value) || 0);
    const applied = values.length ? Math.max(...values) : 700;
    reserveNote.textContent = `${text} Applied reserve: ${applied} MiB.`;
  } else if (reserveNote) {
    reserveNote.remove();
  }
  reserveCards.querySelectorAll("input").forEach((input) => {
    input.disabled = Boolean(q4);
    input.title = q4 ? text : "";
  });
}

function fillStrataReserveCards(panel, server, gpus) {
  const box = panel.querySelector("#instance-strata-vram-cards");
  if (!box) return;
  const list = Array.isArray(gpus) && gpus.length ? gpus : (Array.isArray(hostGpus.gpus) ? hostGpus.gpus : []);
  const note = box.querySelector(".strata-reserve-note");
  box.replaceChildren();
  if (list.length < 2) {
    if (note) box.append(note);
    return;
  }
  const saved = normalizeReserveByGpu(server.strataVramReserveByGpu);
  list.forEach((gpu, index) => {
    const id = String(gpu.index ?? index);
    const label = document.createElement("label");
    label.className = "field";
    const fallback = index === 0 ? (server.strataVramReserve ?? 700) : (server.strataVramReserveLater ?? 700);
    label.innerHTML = `<span>VRAM reserve GPU ${id} (MiB)</span>`;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.max = "65536";
    input.value = String(saved[id] ?? fallback);
    input.addEventListener("change", () => {
      server.strataVramReserveByGpu = { ...(server.strataVramReserveByGpu || {}), [id]: Math.max(0, Math.min(65536, Math.round(Number(input.value) || 0))) };
      persistServers();
    });
    label.append(input);
    box.append(label);
  });
  if (note) box.append(note);
}

const ENGINE_OPTIONS = {
  layers: ["llama.cpp"],
  threads: ["llama.cpp"],
  ubatch: ["llama.cpp"],
  mmproj: ["llama.cpp"],
  flash_attn: ["llama.cpp"],
  llama_device: ["llama.cpp"],
  autotune: ["llama.cpp"],
  moe: ["llama.cpp"],
  rope: ["llama.cpp"],
  second_slot: ["llama.cpp"],
  cache_quant: ["llama.cpp"],
  spec_llama: ["llama.cpp"],
  chat_template: ["llama.cpp"],
  extra_flags: ["llama.cpp", "basalt"],
  kv_cache: ["llama.cpp"],
  strata: ["strata"],
  qengine: ["qengine"],
  gpu_layers_estimate: ["llama.cpp"],
};

function applyEngineOptionVisibility(panel, engine) {
  if (!panel) return;
  const chosen = ["basalt", "strata", "qengine"].includes(engine) ? engine : "llama.cpp";
  const show = (selector, engines) => {
    panel.querySelectorAll(selector).forEach((node) => {
      // Hide the field itself. closest() must not walk up to a .ss-section fieldset:
      // #instance-strata-fields and #instance-qengine-fields sit directly in the Model
      // fieldset, and hiding that fieldset removes the engine and model pickers.
      let host = node;
      if (!node.matches("label, details, .field, .check-field, .field-full, .second-slot-block, .btn-row")) {
        host = node.closest("label, details.ss-sub, .field, .check-field, .second-slot-block, .btn-row") || node;
      }
      if (host.matches("fieldset, .ss-section")) host = node;
      host.hidden = !engines.includes(chosen);
    });
  };
  show("#gpu-layers", ENGINE_OPTIONS.layers);
  show("#instance-threads", ENGINE_OPTIONS.threads);
  show("#instance-ubatch", ENGINE_OPTIONS.ubatch);
  show("#instance-mmproj-field", ENGINE_OPTIONS.mmproj);
  show("#instance-flash-attn-field", ENGINE_OPTIONS.flash_attn);
  show("#instance-llama-device", ENGINE_OPTIONS.llama_device);
  show("#instance-autotune", ENGINE_OPTIONS.autotune);
  show(".ss-sub-rope", ENGINE_OPTIONS.rope);
  show("#instance-second-slot-block", ENGINE_OPTIONS.second_slot);
  show("#instance-ctk", ENGINE_OPTIONS.cache_quant);
  show(".ss-sub-template", ENGINE_OPTIONS.chat_template);
  show("#instance-flags", ENGINE_OPTIONS.extra_flags);
  show("#instance-strata-fields", ENGINE_OPTIONS.strata);
  show("#instance-qengine-fields", ENGINE_OPTIONS.qengine);
  show("#ctx-kv-estimate", ENGINE_OPTIONS.gpu_layers_estimate);
  panel.querySelectorAll("details.ss-sub, fieldset.ss-section").forEach((section) => {
    const visible = [...section.querySelectorAll("label, button, input, select")].some((node) => !node.closest("[hidden]"));
    if (section.id === "instance-strata-fields" || section.id === "instance-qengine-fields") return;
    if (!visible && section.matches("details.ss-sub")) section.hidden = true;
  });
}

function normalizeLlamaDevice(value) {
  const text = String(value || "auto").trim().toLowerCase();
  if (["auto", "cpu", "gpu", "cuda"].includes(text)) return text;
  if (/^test-[a-z0-9._-]{1,75}$/.test(text)) return text;
  return "auto";
}

function fillLlamaDeviceSelect(select, chosen) {
  if (!select) return;
  const current = normalizeLlamaDevice(chosen);
  select.replaceChildren(
    new Option("Auto", "auto"),
    new Option("GPU build", "gpu"),
    new Option("CPU build", "cpu"),
  );
  (serverDefaults.llama_test_builds || []).forEach((item) => {
    if (item?.id) select.append(new Option(item.label || item.id, item.id));
  });
  if (current.startsWith("test-") && ![...select.options].some((opt) => opt.value === current)) {
    select.append(new Option(`Test llama (${current})`, current));
  }
  select.value = [...select.options].some((opt) => opt.value === current) ? current : "auto";
}

async function loadServerDefaults() {
  const data = await api("/api/servers/defaults");
  if (!data) return;
  serverDefaults.context = Number(data.context) || serverDefaults.context;
  serverDefaults.layers = Number.isFinite(Number(data.layers)) ? Number(data.layers) : serverDefaults.layers;
  serverDefaults.threads = Number(data.threads) || 0;
  serverDefaults.has_gpu = Boolean(data.has_gpu);
  serverDefaults.llama_test_builds = Array.isArray(data.llama_test_builds) ? data.llama_test_builds : [];
  document.querySelectorAll("#instance-llama-device").forEach((select) => fillLlamaDeviceSelect(select, select.value));
}

function numberOr(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) && value !== "" && value !== null && value !== undefined ? n : fallback;
}

function defaultServer() {
  return {
    id: "srv-primary",
    name: "Primary 24/7",
    port: 1234,
    status: "stopped",
    context: serverDefaults.context,
    layers: serverDefaults.layers,
    threads: 0,
    ubatchSize: 0,
    temperature: 0.7,
    powerLimitEnabled: false,
    powerLimit: 100,
    extraFlags: "",
    model: "",
    standbyEnabled: false,
    standbyModel: "",
    gpuAssignment: "auto",
    enabledCapabilities: {},
    lanBind: false,
    mmproj: "auto",
    thinking: true,
    thinkingBudget: -1,
    preset: "",
    mainGpu: -1,
    tensorSplit: "",
    failover: false,
    fallbackServerId: "",
    parallelSlots: 0,
    ropeScaling: "",
    ropeScale: 0,
    yarnOrigCtx: 0,
    ropeFreqBase: 0,
    moeCpu: false,
    moeNCpu: 0,
    moeCacheMib: 0,
    moeCacheCpuShare: -1,
    flashAttn: "auto",
    opOffload: "auto",
    overrideTensor: "",
    ngramLookup: false,
    ngramCacheDir: "",
    engine: "llama.cpp",
    secondSlot: false,
    secondSlotSize: 2048,
    strataVision: "off",
    strataVramReserveByGpu: {},
    strataKv: "int8",
    strataLayerSplit: "",
    strataVramReserve: 700,
    strataVramReserveLater: 700,
    strataSpec: "mtp",
    strataTp: "1",
    qengineMaxSeqs: 4,
    qengineKvBits: 8,
    qengineSmallVram: "auto",
    chatTemplate: "builtin",
    chatTemplateThinking: "auto",
    cacheTypeK: false,
    cacheTypeV: false,
    specType: "none",
    specDraft: "",
    specN: 3,
    specLayers: 0,
    cacheReuse: 0,
    llamaDevice: "auto",
    idleMinutes: 0,
    followAutotune: true,
    rpcWorkers: [],
    rpcPolicy: "skip",
    rpcAutoRejoin: false,
    rpcWorkerOnly: false,
    ...DIFFUSION_DEFAULTS,
    kind: "llama",
  };
}

/* v1.5.5: diffusion (stable-diffusion.cpp) servers share the Servers list with llama-server. */
const SERVER_KINDS = { llama: "LLM · llama-server", diffusion: "Image · Stable Diffusion" };
const SD_SAMPLERS = ["euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm", "ddim_trailing", "tcd"];
const SD_COMPANIONS = [
  ["sdVae", "sd_vae", "VAE", "--vae", ["vae_sd", "vae_ae", "vae_qwen", "vae_wan"]],
  ["sdClipL", "sd_clip_l", "CLIP-L", "--clip_l", ["clip_l"]],
  ["sdClipG", "sd_clip_g", "CLIP-G", "--clip_g", ["clip_g"]],
  ["sdT5xxl", "sd_t5xxl", "T5-XXL / UMT5", "--t5xxl", ["t5xxl", "umt5"]],
  ["sdLlm", "sd_llm", "LLM text encoder", "--llm", ["qwen25vl", "llama31", "qwen3_4b"]],
];
const DIFFUSION_DEFAULTS = {
  sdSteps: 20,
  sdCfgScale: 7,
  sdWidth: 512,
  sdHeight: 512,
  sdSampler: "",
  sdNegativePrompt: "",
  sdSeed: -1,
  sdModelMode: "auto",
  sdVae: "",
  sdClipL: "",
  sdClipG: "",
  sdT5xxl: "",
  sdLlm: "",
  sdLoraDir: "",
  sdClipSkip: 0,
};

function serverKind(server) {
  return server?.kind === "diffusion" ? "diffusion" : "llama";
}

function isDiffusionModel(model) {
  return model?.kind === "diffusion";
}

function modelFitsServer(model, server) {
  if (!model) return false;
  if (serverKind(server) === "diffusion") return isDiffusionModel(model) && model.diffusion_role === "model";
  return !isDiffusionModel(model);
}

function normalizeDiffusionFields(raw) {
  const size = (value) => Math.max(64, Math.floor(clampNumber(value, 64, 3840, 512, true) / 64) * 64);
  const path = (value) => (typeof value === "string" && value.length <= 4096 ? value : "");
  return {
    sdSteps: clampNumber(raw?.sdSteps ?? raw?.sd_steps, 1, 150, 20, true),
    sdCfgScale: clampNumber(raw?.sdCfgScale ?? raw?.sd_cfg_scale, 0, 30, 7),
    sdWidth: size(raw?.sdWidth ?? raw?.sd_width),
    sdHeight: size(raw?.sdHeight ?? raw?.sd_height),
    sdSampler: SD_SAMPLERS.includes(String(raw?.sdSampler ?? raw?.sd_sampler ?? "")) ? String(raw?.sdSampler ?? raw?.sd_sampler) : "",
    sdNegativePrompt: String(raw?.sdNegativePrompt ?? raw?.sd_negative_prompt ?? "").slice(0, 2000),
    sdSeed: clampNumber(raw?.sdSeed ?? raw?.sd_seed, -1, 4294967296, -1, true),
    sdModelMode: ["auto", "full", "diffusion"].includes(String(raw?.sdModelMode ?? raw?.sd_model_mode ?? "")) ? String(raw?.sdModelMode ?? raw?.sd_model_mode) : "auto",
    sdVae: path(raw?.sdVae ?? raw?.sd_vae),
    sdClipL: path(raw?.sdClipL ?? raw?.sd_clip_l),
    sdClipG: path(raw?.sdClipG ?? raw?.sd_clip_g),
    sdT5xxl: path(raw?.sdT5xxl ?? raw?.sd_t5xxl),
    sdLlm: path(raw?.sdLlm ?? raw?.sd_llm),
    sdLoraDir: path(raw?.sdLoraDir ?? raw?.sd_lora_dir),
    sdClipSkip: clampNumber(raw?.sdClipSkip ?? raw?.sd_clip_skip, 0, 12, 0, true),
  };
}

function stockPowerWatts() {
  const snapshot = latestTelemetry || {};
  const gpu = selectedTelemetryGpuView(snapshot) || {};
  const limit = Number(gpu.power_limit_w);
  if (Number.isFinite(limit) && limit > 0) return Math.round(limit);
  if (snapshot.gpu_available) return 170;
  if (hostGpus.source && hostGpus.source !== "fallback") return 170;
  return 100;
}

function syncPowerLimitControls(enabledEl, wrap, input, hint, server) {
  const enabled = Boolean(enabledEl?.checked);
  if (wrap) wrap.hidden = !enabled;
  if (hint) {
    hint.textContent = "Using card stock default";
    hint.hidden = enabled;
  }
  if (input) {
    input.disabled = !enabled;
    const current = Number(input.value);
    if (enabled && (!Number.isFinite(current) || current <= 0)) {
      const stored = Number(server?.powerLimit);
      input.value = String(server?.powerLimitEnabled && stored > 0 ? stored : stockPowerWatts());
    }
  }
}

function normalizeServer(raw, index = 0) {
  const fallback = defaultServer();
  const port = Number(raw?.port);
  const powerEnabled = Boolean(raw?.powerLimitEnabled ?? raw?.power_limit_enabled);
  const storedPower = Number(raw?.powerLimit ?? raw?.power_limit);
  return {
    ...fallback,
    ...raw,
    id: String(raw?.id || `srv-${index + 1}`),
    name: String(raw?.name || `Server ${index + 1}`).slice(0, 80),
    port: Number.isFinite(port) && port >= 1 && port <= 65535 ? port : 1234 + index,
    context: Number(raw?.context) || serverDefaults.context,
    layers: numberOr(raw?.layers, serverDefaults.layers),
    threads: Math.max(0, Math.min(256, Math.round(numberOr(raw?.threads, 0)))),
    ubatchSize: Math.max(0, Math.min(65536, Math.round(numberOr(raw?.ubatchSize ?? raw?.ubatch_size, 0)))),
    temperature: Number.isFinite(Number(raw?.temperature)) ? Number(raw.temperature) : 0.7,
    powerLimitEnabled: powerEnabled,
    powerLimit: Number.isFinite(storedPower) && storedPower > 0 ? storedPower : fallback.powerLimit,
    extraFlags: String(raw?.extraFlags || ""),
    standbyEnabled: Boolean(raw?.standbyEnabled),
    standbyModel: String(raw?.standbyModel || ""),
    gpuAssignment: normalizeGpuAssignment(raw?.gpuAssignment ?? raw?.gpu_id ?? raw?.gpu_index),
    enabledCapabilities: normalizeEnabledCapabilities(raw?.enabledCapabilities ?? raw?.enabled_capabilities, []),
    lanBind: Boolean(raw?.lanBind ?? raw?.lan_bind),
    mmproj: normalizeMmprojChoice(raw?.mmproj),
    thinking: (raw?.thinking ?? raw?.thinking_enabled) !== false,
    thinkingBudget: normalizeThinkingBudget(raw?.thinkingBudget ?? raw?.thinking_budget),
    preset: MODEL_PRESETS[raw?.preset] || /^custom:\d+$/.test(String(raw?.preset || "")) ? String(raw.preset) : "",
    mainGpu: Number.isInteger(Number(raw?.mainGpu ?? raw?.main_gpu)) ? Math.max(-1, Math.min(63, Number(raw?.mainGpu ?? raw?.main_gpu))) : -1,
    tensorSplit: normalizeTensorSplit(raw?.tensorSplit ?? raw?.tensor_split),
    failover: Boolean(raw?.failover),
    fallbackServerId: /^[A-Za-z0-9_.-]{1,80}$/.test(String(raw?.fallbackServerId ?? raw?.fallback_server_id ?? "")) ? String(raw?.fallbackServerId ?? raw?.fallback_server_id) : "",
    parallelSlots: clampNumber(raw?.parallelSlots ?? raw?.parallel, 0, 64, 0, true),
    ropeScaling: ["none", "linear", "yarn"].includes(String(raw?.ropeScaling ?? raw?.rope_scaling ?? "")) ? String(raw?.ropeScaling ?? raw?.rope_scaling) : "",
    ropeScale: clampNumber(raw?.ropeScale ?? raw?.rope_scale, 0, 64, 0),
    yarnOrigCtx: clampNumber(raw?.yarnOrigCtx ?? raw?.yarn_orig_ctx, 0, 1048576, 0, true),
    ropeFreqBase: clampNumber(raw?.ropeFreqBase ?? raw?.rope_freq_base, 0, 1e10, 0),
    moeCpu: Boolean(raw?.moeCpu ?? raw?.cpu_moe),
    moeNCpu: clampNumber(raw?.moeNCpu ?? raw?.n_cpu_moe, 0, 4096, 0, true),
    moeCacheMib: clampNumber(raw?.moeCacheMib ?? raw?.moe_cache_mib, 0, 1048576, 0, true),
    moeCacheCpuShare: clampNumber(raw?.moeCacheCpuShare ?? raw?.moe_cache_cpu_share, -1, 1, -1),
    flashAttn: normalizeFlashAttn(raw?.flashAttn ?? raw?.flash_attn),
    opOffload: ["auto", "on", "off"].includes(String(raw?.opOffload ?? raw?.op_offload ?? "")) ? String(raw?.opOffload ?? raw?.op_offload) : "auto",
    overrideTensor: normalizeOverrideTensor(raw?.overrideTensor ?? raw?.override_tensor),
    ngramLookup: Boolean(raw?.ngramLookup ?? raw?.ngram_lookup),
    ngramCacheDir: String(raw?.ngramCacheDir ?? raw?.ngram_cache_dir ?? "").slice(0, 4096),
    engine: ["basalt", "strata", "qengine"].includes(String(raw?.engine ?? "")) ? String(raw.engine) : "llama.cpp",
    strataVision: ["off", "cpu", "gpu"].includes(String(raw?.strataVision ?? raw?.strata_vision ?? "")) ? String(raw?.strataVision ?? raw?.strata_vision) : "off",
    strataVramReserveByGpu: normalizeReserveByGpu(raw?.strataVramReserveByGpu ?? raw?.strata_vram_reserve_by_gpu),
    strataKv: String(raw?.strataKv ?? raw?.strata_kv ?? "int8"),
    strataLayerSplit: String(raw?.strataLayerSplit ?? raw?.strata_layer_split ?? ""),
    strataVramReserve: clampNumber(raw?.strataVramReserve ?? raw?.strata_vram_reserve_mib, 0, 65536, 700, true),
    strataVramReserveLater: clampNumber(raw?.strataVramReserveLater ?? raw?.strata_vram_reserve_later_mib, 0, 65536, 700, true),
    strataSpec: String(raw?.strataSpec ?? raw?.strata_spec ?? "mtp"),
    strataTp: ["1", "2", "auto", "off"].includes(String(raw?.strataTp ?? raw?.strata_tp ?? "1")) ? String(raw?.strataTp ?? raw?.strata_tp ?? "1").replace("off", "1") : "1",
    qengineMaxSeqs: clampNumber(raw?.qengineMaxSeqs ?? raw?.qengine_max_seqs, 1, 64, 4, true),
    qengineKvBits: clampNumber(raw?.qengineKvBits ?? raw?.qengine_kv_bits, 4, 8, 8, true),
    qengineSmallVram: ["auto", "on", "off"].includes(String(raw?.qengineSmallVram ?? raw?.qengine_small_vram ?? "")) ? String(raw?.qengineSmallVram ?? raw?.qengine_small_vram) : "auto",
    chatTemplate: normalizeChatTemplate(raw?.chatTemplate ?? raw?.chat_template),
    cacheTypeK: Boolean(raw?.cacheTypeK ?? raw?.cache_type_k_q8),
    cacheTypeV: Boolean(raw?.cacheTypeV ?? raw?.cache_type_v_q8),
    specType: String(raw?.specType ?? raw?.spec_type ?? "none"),
    specDraft: String(raw?.specDraft ?? raw?.spec_draft_model ?? ""),
    specN: clampNumber(raw?.specN ?? raw?.spec_draft_n_max, 0, 16, 3, true),
    specLayers: clampNumber(raw?.specLayers ?? raw?.spec_draft_gpu_layers, 0, 999, 0, true),
    cacheReuse: clampNumber(raw?.cacheReuse ?? raw?.cache_reuse, 0, 1048576, 0, true),
    llamaDevice: normalizeLlamaDevice(raw?.llamaDevice ?? raw?.llama_device ?? "auto"),
    idleMinutes: clampNumber(raw?.idleMinutes ?? raw?.idle_minutes, 0, 10080, 0, true),
    followAutotune: (raw?.followAutotune ?? raw?.follow_autotune) !== false,
    secondSlot: Boolean(raw?.secondSlot ?? raw?.second_slot),
    secondSlotSize: clampSecondSlotSize(raw?.secondSlotSize ?? raw?.second_slot_size),
    chatTemplateThinking: normalizeTemplateThinking(raw?.chatTemplateThinking ?? raw?.chat_template_thinking),
    rpcWorkers: (Array.isArray(raw?.rpcWorkers ?? raw?.rpc_workers) ? (raw?.rpcWorkers ?? raw?.rpc_workers) : []).map(String).filter((id) => /^[A-Za-z0-9_.-]{1,40}$/.test(id)).slice(0, 32),
    rpcPolicy: (raw?.rpcPolicy ?? raw?.rpc_policy) === "fail" ? "fail" : "skip",
    rpcAutoRejoin: Boolean(raw?.rpcAutoRejoin ?? raw?.rpc_auto_rejoin),
    rpcWorkerOnly: Boolean(raw?.rpcWorkerOnly ?? raw?.rpc_worker_only),
    kind: serverKind(raw),
    ...normalizeDiffusionFields(raw),
  };
}

const THINKING_BUDGET_MAX = 131072;
const THINKING_BUDGET_SLIDER_MIN = 256;
const THINKING_BUDGET_SLIDER_MAX = 16384;
const THINKING_BUDGET_SLIDER_STEP = 256;
const THINKING_BUDGET_SLIDER_DEFAULT = 4096;

function normalizeThinkingBudget(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n) || n < 1) return -1;
  return Math.min(THINKING_BUDGET_MAX, n);
}

function snapThinkingBudgetSlider(value) {
  const n = Math.round(Number(value));
  const clamped = Math.max(
    THINKING_BUDGET_SLIDER_MIN,
    Math.min(THINKING_BUDGET_SLIDER_MAX, Number.isFinite(n) ? n : THINKING_BUDGET_SLIDER_DEFAULT),
  );
  const snapped = Math.round(clamped / THINKING_BUDGET_SLIDER_STEP) * THINKING_BUDGET_SLIDER_STEP;
  return Math.max(THINKING_BUDGET_SLIDER_MIN, Math.min(THINKING_BUDGET_SLIDER_MAX, snapped));
}

function clampNumber(value, min, max, fallback, integer = false) {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  const clamped = Math.max(min, Math.min(max, num));
  return integer ? Math.round(clamped) : clamped;
}

function normalizeFlashAttn(value) {
  const text = String(value ?? "auto").trim().toLowerCase();
  if (["on", "1", "true", "yes"].includes(text)) return "on";
  if (["off", "0", "false", "no"].includes(text)) return "off";
  return "auto";
}

/* ---- v1.5.10i: per-server chat template ---- */
const CHAT_TEMPLATE_FILE_PREFIX = "file:";
const CHAT_TEMPLATE_BUILTIN_NAMES = [
  "chatml", "llama2", "llama2-sys", "llama2-sys-bos", "llama2-sys-strip",
  "llama3", "llama4", "mistral-v1", "mistral-v3", "mistral-v3-tekken", "mistral-v7",
  "mistral-v7-tekken", "gemma", "phi3", "phi4", "deepseek", "deepseek2", "deepseek3",
  "deepseek-ocr", "command-r", "granite", "granite-4.0", "granite-4.1", "falcon3", "zephyr",
  "monarch", "orion", "openchat", "vicuna", "vicuna-orca", "chatglm3", "chatglm4", "glmedge",
  "minicpm", "exaone3", "exaone4", "exaone-moe", "rwkv-world", "gigachat", "megrez", "yandex",
  "bailing", "bailing-think", "bailing2", "smolvlm", "hunyuan-moe", "hunyuan-dense",
  "hunyuan-vl", "gpt-oss", "kimi-k2", "seed_oss", "grok-2", "pangu-embedded", "solar-open",
];
let chatTemplateFiles = null; // [{name,size,modified}] from /api/chat-templates
let chatTemplateFilesPromise = null;

function normalizeChatTemplate(value) {
  const text = String(value ?? "").trim();
  const lowered = text.toLowerCase();
  if (!lowered || ["builtin", "default", "model", "auto", "built-in"].includes(lowered)) return "builtin";
  if (lowered.startsWith(CHAT_TEMPLATE_FILE_PREFIX)) {
    const name = text.slice(CHAT_TEMPLATE_FILE_PREFIX.length).trim();
    return /^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/.test(name) && /\.(jinja2?|txt)$/i.test(name) ? `${CHAT_TEMPLATE_FILE_PREFIX}${name}` : "builtin";
  }
  return CHAT_TEMPLATE_BUILTIN_NAMES.includes(lowered) ? lowered : "builtin";
}

function normalizeTemplateThinking(value) {
  const text = String(value ?? "auto").trim().toLowerCase();
  if (["on", "1", "true", "yes", "enabled"].includes(text)) return "on";
  if (["off", "0", "false", "no", "disabled"].includes(text)) return "off";
  return "auto";
}

function chatTemplateLabel(value) {
  const choice = normalizeChatTemplate(value);
  if (choice === "builtin") return "Built-in (from model)";
  if (choice.startsWith(CHAT_TEMPLATE_FILE_PREFIX)) return choice.slice(CHAT_TEMPLATE_FILE_PREFIX.length);
  return choice;
}

function loadChatTemplateFiles({ refresh = false } = {}) {
  if (!chatTemplateFilesPromise || refresh) {
    chatTemplateFilesPromise = api("/api/chat-templates")
      .then((data) => {
        chatTemplateFiles = Array.isArray(data?.files) ? data.files : [];
        return chatTemplateFiles;
      })
      .catch(() => {
        chatTemplateFiles = chatTemplateFiles || [];
        return chatTemplateFiles;
      });
  }
  return chatTemplateFilesPromise;
}

function extraFlagNames(extra) {
  const names = new Set();
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let match;
  while ((match = re.exec(String(extra || ""))) !== null) {
    const token = match[1] ?? match[2] ?? match[3] ?? "";
    if (token.startsWith("-")) names.add(token.split("=", 1)[0]);
  }
  return names;
}

function extraFlagsChatTemplateOverride(extra) {
  const names = extraFlagNames(extra);
  return {
    template: names.has("--chat-template") || names.has("--chat-template-file"),
    thinking: names.has("--chat-template-kwargs") || names.has("--reasoning") || names.has("-rea"),
  };
}

const CHAT_TEMPLATE_CUSTOM = "__custom__";
const CHAT_TEMPLATE_MAX_BYTES = 1024 * 1024;

function bindChatTemplateFields(panel, server, creating = false) {
  const select = panel.querySelector("#instance-chat-template");
  if (!select) return;
  const fileWrap = panel.querySelector("#instance-chat-template-file");
  const fileSelect = panel.querySelector("#instance-chat-template-file-select");
  const upload = panel.querySelector("#instance-chat-template-upload");
  const del = panel.querySelector("#instance-chat-template-delete");
  const fileHint = panel.querySelector("#instance-chat-template-file-hint");
  const overrideNote = panel.querySelector("#instance-chat-template-override");
  const thinking = panel.querySelector("#instance-chat-template-thinking");
  const flags = panel.querySelector("#instance-flags");

  const restartNote = (what) => {
    if (creating) return;
    const status = runtimeFor(server.id).status;
    if (status === "running" || status === "loading") {
      showToast(`Restart ${server.name} to apply ${what}.`, "info", "", { notify: false });
    }
  };

  const fillTemplateOptions = () => {
    const choice = normalizeChatTemplate(server.chatTemplate);
    select.replaceChildren();
    const builtin = document.createElement("option");
    builtin.value = "builtin";
    builtin.textContent = "Built-in (from model)";
    select.append(builtin);
    const group = document.createElement("optgroup");
    group.label = "llama.cpp built-in templates";
    CHAT_TEMPLATE_BUILTIN_NAMES.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      group.append(opt);
    });
    select.append(group);
    const custom = document.createElement("option");
    custom.value = CHAT_TEMPLATE_CUSTOM;
    custom.textContent = "Custom file…";
    select.append(custom);
    select.value = choice.startsWith(CHAT_TEMPLATE_FILE_PREFIX) ? CHAT_TEMPLATE_CUSTOM : choice;
  };

  const fillFileOptions = () => {
    if (!fileSelect) return;
    const choice = normalizeChatTemplate(server.chatTemplate);
    const selected = choice.startsWith(CHAT_TEMPLATE_FILE_PREFIX) ? choice.slice(CHAT_TEMPLATE_FILE_PREFIX.length) : "";
    const files = Array.isArray(chatTemplateFiles) ? chatTemplateFiles : [];
    fileSelect.replaceChildren();
    const none = document.createElement("option");
    none.value = "";
    none.textContent = files.length ? "Choose an uploaded file…" : "No uploaded templates yet";
    fileSelect.append(none);
    let found = false;
    files.forEach((file) => {
      const opt = document.createElement("option");
      opt.value = file.name;
      opt.textContent = file.size ? `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)` : file.name;
      if (file.name === selected) found = true;
      fileSelect.append(opt);
    });
    if (selected && !found && chatTemplateFiles !== null) {
      const missing = document.createElement("option");
      missing.value = selected;
      missing.textContent = `${selected} (missing)`;
      fileSelect.append(missing);
    }
    fileSelect.value = selected;
    if (del) del.disabled = !fileSelect.value;
    if (fileHint) {
      fileHint.classList.toggle("chat-template-override", Boolean(selected && !found && chatTemplateFiles !== null));
      if (selected && !found && chatTemplateFiles !== null) {
        fileHint.textContent = `${selected} is no longer on this host. Upload it again or pick another template, otherwise the server will not start.`;
      } else {
        fileHint.innerHTML = "Custom files are saved on this host in its data folder (chat-templates).";
      }
    }
  };

  const syncCustomVisibility = () => {
    if (fileWrap) fileWrap.hidden = select.value !== CHAT_TEMPLATE_CUSTOM;
  };

  const syncOverrideNote = () => {
    if (!overrideNote) return;
    const over = extraFlagsChatTemplateOverride(flags ? flags.value : server.extraFlags);
    const notes = [];
    if (over.template) notes.push("Extra flags set --chat-template / --chat-template-file, so the Template choice here is not passed.");
    if (over.thinking) notes.push("Extra flags set --chat-template-kwargs / --reasoning, so Template thinking here is not passed.");
    overrideNote.hidden = notes.length === 0;
    const mode = normalizeTemplateThinking(server.chatTemplateThinking);
    const reasoningOff = server.thinking === false || enabledCapabilitiesFor(server).Thinking === false;
    if (mode === "on" && reasoningOff && !over.thinking) {
      notes.push("Thinking / Reasoning above is off, so --reasoning-budget 0 is also passed and thinking stays limited. Turn it on there to force thinking on.");
    }
    overrideNote.hidden = notes.length === 0;
    overrideNote.textContent = notes.length ? `${notes.join(" ")}${over.template || over.thinking ? " Extra flags win." : ""}` : "";
    select.disabled = over.template;
    if (fileSelect) fileSelect.disabled = over.template;
    if (thinking) thinking.disabled = over.thinking;
  };

  fillTemplateOptions();
  fillFileOptions();
  syncCustomVisibility();
  syncOverrideNote();
  if (thinking) thinking.value = normalizeTemplateThinking(server.chatTemplateThinking);

  loadChatTemplateFiles().then(() => {
    if (select.isConnected) {
      fillFileOptions();
      syncOverrideNote();
    }
  });

  select.addEventListener("change", () => {
    if (select.value === CHAT_TEMPLATE_CUSTOM) {
      syncCustomVisibility();
      fillFileOptions();
      const files = Array.isArray(chatTemplateFiles) ? chatTemplateFiles : [];
      if (files.length === 1 && fileSelect && !fileSelect.value) {
        fileSelect.value = files[0].name;
        fileSelect.dispatchEvent(new Event("change"));
      }
      return; // otherwise saved when a file is chosen
    }
    server.chatTemplate = normalizeChatTemplate(select.value);
    syncCustomVisibility();
    persistServers();
    restartNote(`chat template ${chatTemplateLabel(server.chatTemplate)}`);
  });

  fileSelect?.addEventListener("change", () => {
    const name = fileSelect.value;
    if (!name) {
      if (del) del.disabled = true;
      return;
    }
    server.chatTemplate = normalizeChatTemplate(`${CHAT_TEMPLATE_FILE_PREFIX}${name}`);
    fillFileOptions();
    persistServers();
    restartNote(`chat template ${name}`);
  });

  upload?.addEventListener("change", async () => {
    const file = upload.files && upload.files[0];
    upload.value = "";
    if (!file) return;
    if (!/\.(jinja2?|txt)$/i.test(file.name)) {
      showToast("Choose a .jinja, .jinja2 or .txt chat template.", "error");
      return;
    }
    if (file.size > CHAT_TEMPLATE_MAX_BYTES) {
      showToast("The template file is too large (1 MB max).", "error");
      return;
    }
    const send = (overwrite) => fetch(`/api/chat-templates/upload?filename=${encodeURIComponent(file.name)}${overwrite ? "&overwrite=true" : ""}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    try {
      let response = await send(false);
      if (response.status === 409 && window.confirm(`${file.name} is already uploaded. Replace it?`)) {
        response = await send(true);
      }
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = data?.detail;
        throw new Error((detail && typeof detail === "object" ? detail.message : detail) || `Upload failed (${response.status})`);
      }
      await loadChatTemplateFiles({ refresh: true });
      server.chatTemplate = normalizeChatTemplate(data.value || `${CHAT_TEMPLATE_FILE_PREFIX}${data.file?.name || file.name}`);
      select.value = CHAT_TEMPLATE_CUSTOM;
      syncCustomVisibility();
      fillFileOptions();
      persistServers();
      showToast(`Uploaded ${data.file?.name || file.name} and selected it for ${server.name || "this server"}.`, "success");
      restartNote(`chat template ${chatTemplateLabel(server.chatTemplate)}`);
    } catch (error) {
      showToast(error.message || "Upload failed.", "error");
    }
  });

  del?.addEventListener("click", async () => {
    const name = fileSelect?.value;
    if (!name) return;
    if (!window.confirm(`Delete the uploaded chat template ${name}?`)) return;
    const run = (force) => api(`/api/chat-templates/${encodeURIComponent(name)}${force ? "?force=true" : ""}`, { method: "DELETE" });
    try {
      try {
        await run(false);
      } catch (error) {
        if (error.status === 409 && window.confirm(`${error.message}\n\nDelete it anyway?`)) await run(true);
        else throw error;
      }
      await loadChatTemplateFiles({ refresh: true });
      if (normalizeChatTemplate(server.chatTemplate) === `${CHAT_TEMPLATE_FILE_PREFIX}${name}`) {
        server.chatTemplate = "builtin";
        select.value = "builtin";
        syncCustomVisibility();
        persistServers();
      }
      fillFileOptions();
      showToast(`Deleted ${name}.`, "success");
    } catch (error) {
      if (error.status !== 409) showToast(error.message || "Could not delete the template.", "error");
    }
  });

  thinking?.addEventListener("change", () => {
    server.chatTemplateThinking = normalizeTemplateThinking(thinking.value);
    thinking.value = server.chatTemplateThinking;
    persistServers();
    syncOverrideNote();
    restartNote(`template thinking ${server.chatTemplateThinking}`);
  });

  flags?.addEventListener("input", syncOverrideNote);
  thinking?.addEventListener("refresh-note", syncOverrideNote);
}

function normalizeTensorSplit(value) {
  const text = String(value ?? "").replace(/\s+/g, "");
  return /^\d{1,4}(\.\d{1,4})?(,\d{1,4}(\.\d{1,4})?){0,15}$/.test(text) ? text : "";
}

/* v1.5.3a: custom presets saved in SQLite (/api/presets), shown beside the built-ins. */
let customPresets = [];

async function loadCustomPresets() {
  try {
    const data = await api("/api/presets");
    customPresets = Array.isArray(data?.presets) ? data.presets : [];
  } catch {
    customPresets = [];
  }
  return customPresets;
}

const PRESET_FIELD_MAP = {
  context: "context", layers: "layers", threads: "threads", temperature: "temperature",
  main_gpu: "mainGpu", gpu_assignment: "gpuAssignment", tensor_split: "tensorSplit",
  extra_flags: "extraFlags", thinking: "thinking", thinking_budget: "thinkingBudget", lan_bind: "lanBind", mmproj: "mmproj",
  model: "model", model_name: "modelName", ubatch_size: "ubatchSize", parallel: "parallelSlots",
  rope_scaling: "ropeScaling", rope_scale: "ropeScale", yarn_orig_ctx: "yarnOrigCtx",
  rope_freq_base: "ropeFreqBase", cpu_moe: "moeCpu", n_cpu_moe: "moeNCpu",
  moe_cache_mib: "moeCacheMib", flash_attn: "flashAttn", op_offload: "opOffload",
  override_tensor: "overrideTensor", ngram_lookup: "ngramLookup", chat_template: "chatTemplate",
  chat_template_thinking: "chatTemplateThinking", engine: "engine", cache_type_k_q8: "cacheTypeK",
  cache_type_v_q8: "cacheTypeV", spec_type: "specType", spec_draft_model: "specDraft",
  spec_draft_n_max: "specN", spec_draft_gpu_layers: "specLayers", cache_reuse: "cacheReuse",
  llama_device: "llamaDevice", idle_minutes: "idleMinutes", follow_autotune: "followAutotune",
  kind: "kind",
  strata_vision: "strataVision", strata_kv: "strataKv", strata_layer_split: "strataLayerSplit",
  strata_vram_reserve_mib: "strataVramReserve", strata_vram_reserve_later_mib: "strataVramReserveLater",
  strata_vram_reserve_by_gpu: "strataVramReserveByGpu",
  strata_spec: "strataSpec", strata_tp: "strataTp", qengine_max_seqs: "qengineMaxSeqs", qengine_kv_bits: "qengineKvBits",
  qengine_small_vram: "qengineSmallVram",
  second_slot: "secondSlot", second_slot_size: "secondSlotSize",
};

function presetFromServer(server) {
  const model = modelRecordFor(server);
  return {
    context: Number(server.context) || serverDefaults.context,
    layers: numberOr(server.layers, serverDefaults.layers),
    threads: Number(server.threads) || 0,
    ubatch_size: Number(server.ubatchSize) || 0,
    temperature: Number(server.temperature) || 0.7,
    gpu_assignment: server.gpuAssignment || "auto",
    extra_flags: server.extraFlags || "",
    thinking: server.thinking !== false,
    thinking_budget: normalizeThinkingBudget(server.thinkingBudget),
    lan_bind: Boolean(server.lanBind),
    mmproj: server.mmproj || "auto",
    model: model?.path || server.model || "",
    model_name: model?.name || "",
    main_gpu: Number.isInteger(server.mainGpu) ? server.mainGpu : -1,
    tensor_split: server.tensorSplit || "",
    parallel: Number(server.parallelSlots) || 0,
    rope_scaling: server.ropeScaling || "",
    rope_scale: Number(server.ropeScale) || 0,
    yarn_orig_ctx: Number(server.yarnOrigCtx) || 0,
    rope_freq_base: Number(server.ropeFreqBase) || 0,
    cpu_moe: Boolean(server.moeCpu),
    n_cpu_moe: Number(server.moeNCpu) || 0,
    moe_cache_mib: Number(server.moeCacheMib) || 0,
    flash_attn: server.flashAttn || "auto",
    op_offload: server.opOffload || "auto",
    override_tensor: server.overrideTensor || "",
    ngram_lookup: Boolean(server.ngramLookup),
    chat_template: server.chatTemplate || "builtin",
    chat_template_thinking: server.chatTemplateThinking || "auto",
    engine: server.engine || "llama.cpp",
    strata_vision: server.strataVision || "off",
    strata_kv: server.strataKv || "int8",
    strata_layer_split: server.strataLayerSplit || "",
    strata_vram_reserve_mib: Number.isFinite(Number(server.strataVramReserve)) ? Number(server.strataVramReserve) : 700,
    strata_vram_reserve_later_mib: Number.isFinite(Number(server.strataVramReserveLater)) ? Number(server.strataVramReserveLater) : 700,
    strata_spec: server.strataSpec || "mtp",
    strata_tp: server.strataTp || "1",
    qengine_max_seqs: Number(server.qengineMaxSeqs) || 4,
    qengine_kv_bits: Number(server.qengineKvBits) || 8,
    qengine_small_vram: server.qengineSmallVram || "auto",
    cache_type_k_q8: Boolean(server.cacheTypeK),
    cache_type_v_q8: Boolean(server.cacheTypeV),
    spec_type: server.specType || "none",
    spec_draft_model: server.specDraft || "",
    spec_draft_n_max: Number(server.specN) || 3,
    spec_draft_gpu_layers: Number(server.specLayers) || 0,
    cache_reuse: Number(server.cacheReuse) || 0,
    llama_device: server.llamaDevice || "auto",
    idle_minutes: Number(server.idleMinutes) || 0,
    follow_autotune: server.followAutotune !== false,
    second_slot: Boolean(server.secondSlot),
    second_slot_size: clampSecondSlotSize(server.secondSlotSize),
    kind: serverKind(server),
  };
}

function applyCustomPreset(server, preset, panel) {
  if (!server || !preset) return false;
  Object.entries(preset.values || {}).forEach(([key, value]) => {
    const field = PRESET_FIELD_MAP[key];
    if (!field) return;
    if (key === "model" && value) {
      const match = libraryModels.find((model) => model.path === value || model.id === value || model.name === value);
      if (match) server.model = match.id;
      return;
    }
    if (key === "model_name" && value && !preset.values?.model) {
      const match = libraryModels.find((model) => model.name === value || model.id === value || model.path === value);
      if (match) server.model = match.id;
      return;
    }
    server[field] = value;
  });
  server.preset = `custom:${preset.id}`;
  persistServers();
  const root = panel || document;
  const sliders = { "#context-length": server.context, "#temperature": server.temperature, "#gpu-layers": server.layers };
  Object.entries(sliders).forEach(([selector, value]) => {
    const input = root.querySelector(selector);
    if (input) {
      input.value = String(value);
      updateSlider(input);
    }
  });
  const fields = { "#instance-main-gpu": server.mainGpu, "#instance-tensor-split": server.tensorSplit || "", "#instance-threads": server.threads, "#instance-flags": server.extraFlags || "" };
  Object.entries(fields).forEach(([selector, value]) => {
    const input = root.querySelector(selector);
    if (input && value !== undefined) input.value = String(value);
  });
  const thinkingBox = root.querySelector("#instance-thinking");
  if (thinkingBox && !thinkingBox.disabled) thinkingBox.checked = server.thinking !== false;
  thinkingBox?.dispatchEvent(new CustomEvent("anvil:thinking-sync", { bubbles: true }));
  const modelSelect = root.querySelector("#instance-model");
  if (modelSelect) fillModelSelect(modelSelect, server.model, undefined, { kind: serverKind(server) });
  root.querySelectorAll("[data-preset], [data-custom-preset]").forEach((chip) => {
    const active = chip.dataset.customPreset ? server.preset === `custom:${chip.dataset.customPreset}` : false;
    chip.classList.toggle("is-active", active);
    chip.setAttribute("aria-pressed", active ? "true" : "false");
  });
  return true;
}

function renderCustomPresetChips(panel, server) {
  const wrap = panel.querySelector("#custom-preset-chips");
  if (!wrap) return;
  wrap.replaceChildren();
  customPresets.forEach((preset) => {
    const presetEngine = String(preset.values?.engine || "llama.cpp");
    const serverEngine = server.engine || "llama.cpp";
    if (presetEngine !== serverEngine) return;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip preset-chip preset-chip--custom";
    chip.dataset.customPreset = String(preset.id);
    const active = server.preset === `custom:${preset.id}`;
    chip.classList.toggle("is-active", active);
    chip.setAttribute("aria-pressed", active ? "true" : "false");
    chip.textContent = preset.name;
    chip.title = preset.description || Object.entries(preset.values || {}).map(([k, v]) => `${k}=${v}`).join(" · ");
    chip.addEventListener("click", (event) => {
      event.preventDefault();
      if (applyCustomPreset(server, preset, panel)) showToast(`${preset.name} preset applied`, "success", "", { notify: false });
    });
    const del = document.createElement("span");
    del.className = "preset-chip-del";
    del.setAttribute("role", "button");
    del.setAttribute("aria-label", `Delete preset ${preset.name}`);
    del.tabIndex = 0;
    del.textContent = "×";
    const remove = async (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (!window.confirm(`Delete the custom preset “${preset.name}”?`)) return;
      try {
        await api(`/api/presets/${encodeURIComponent(preset.id)}`, { method: "DELETE" });
        await loadCustomPresets();
        renderCustomPresetChips(panel, server);
      } catch (error) {
        showToast(error.message || "Could not delete the preset.", "error");
      }
    };
    del.addEventListener("click", remove);
    del.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") remove(event);
    });
    chip.append(del);
    wrap.append(chip);
  });
}

async function saveServerAsPreset(server, panel) {
  const name = window.prompt("Save these settings as a preset named:", `${server.name} preset`.slice(0, 40));
  if (!name) return;
  try {
    await api("/api/presets", { method: "POST", body: JSON.stringify({ name: name.trim().slice(0, 40), values: presetFromServer(server) }) });
    await loadCustomPresets();
    renderCustomPresetChips(panel, server);
    showToast(`Preset “${name.trim()}” saved`, "success", "", { notify: false });
  } catch (error) {
    showToast(error.message || "Could not save the preset.", "error");
  }
}

function normalizeMmprojChoice(value) {
  const text = String(value ?? "auto").trim();
  const lower = text.toLowerCase();
  if (!text || lower === "auto") return "auto";
  if (["none", "off", "false"].includes(lower)) return "none";
  return text.startsWith("/") && lower.endsWith(".gguf") ? text : "auto";
}



function presetValues(key, server) {
  const preset = MODEL_PRESETS[key];
  if (!preset) return null;
  const model = modelRecordFor(server);
  const trained = Number(model?.context_length) || 0;
  let context = preset.context;
  if (trained > 0) context = Math.min(context, trained);
  context = Math.max(512, Math.min(contextLimitFor(model, server).max, Math.round(context / 512) * 512));
  const values = { temperature: preset.temperature, context };
  if (key === "low-vram") {
    values.layers = serverDefaults.has_gpu ? Math.min(numberOr(server?.layers, serverDefaults.layers), 33) : 0;
  }
  return values;
}

function applyModelPreset(server, key, panel = null) {
  const values = presetValues(key, server);
  if (!server || !values) return false;
  server.temperature = values.temperature;
  server.context = values.context;
  if (values.layers !== undefined) server.layers = values.layers;
  server.preset = key;
  persistServers();
  const root = panel || document;
  const sliders = { "#context-length": server.context, "#temperature": server.temperature, "#gpu-layers": server.layers };
  Object.entries(sliders).forEach(([selector, value]) => {
    const input = root.querySelector(selector);
    if (input) {
      input.value = String(value);
      updateSlider(input);
    }
  });
  root.querySelectorAll("[data-preset]").forEach((chip) => {
    const active = chip.dataset.preset === key;
    chip.classList.toggle("is-active", active);
    chip.setAttribute("aria-pressed", active ? "true" : "false");
  });
  return true;
}

async function stopAllJobs() {
  if (!window.confirm("Stop all running image and chat jobs? Loaded models stay running.")) return;
  const btn = document.getElementById("stop-all-jobs-btn");
  if (btn) btn.disabled = true;
  try {
    const data = await api("/api/jobs/stop-all", { method: "POST", body: "{}" });
    const parts = [];
    const images = Number(data?.image_jobs || 0);
    const orphans = Number(data?.orphan_sd_cli || 0);
    const chats = Number(data?.chat_requests || 0);
    if (images) parts.push(`${images} image job${images === 1 ? "" : "s"}`);
    if (orphans) parts.push(`${orphans} leftover sd-cli process${orphans === 1 ? "" : "es"}`);
    if (chats) parts.push(`${chats} chat request${chats === 1 ? "" : "s"}`);
    showToast(parts.length ? `Stopped ${parts.join(", ")}.` : "No running jobs.", "success");
  } catch (error) {
    showToast(error.message || "Could not stop jobs.", "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function loadServers() {
  try {
    const parsed = JSON.parse(localStorage.getItem(SERVERS_KEY) || "null");
    if (Array.isArray(parsed) && parsed.length) {
      return parsed.map((item, index) => normalizeServer(item, index));
    }
  } catch {
    /* use seed */
  }
  return [defaultServer()];
}

function persistServers() {
  // Local copy is only an offline cache; the backend SQLite list is canonical (v1.5.0).
  localStorage.setItem(SERVERS_KEY, JSON.stringify(servers));
  if (selectedServerId) localStorage.setItem(SELECTED_KEY, selectedServerId);
  scheduleServerSync();
}

/* === v1.5.0: SERVER CARD SYNC (SQLite on the host, shared by every device) === */
let serverSyncReady = false;
let serverSyncTimer = 0;
let serverSyncRevision = null;
let serverSyncInFlight = null;
const syncedServerJson = new Map();

function serverCardJson(server) {
  const { status, ...card } = server || {};
  return JSON.stringify(card);
}

function scheduleServerSync() {
  if (!serverSyncReady) return;
  window.clearTimeout(serverSyncTimer);
  serverSyncTimer = window.setTimeout(() => {
    syncServersToBackend().catch(() => {});
  }, 350);
}

function hasUnsyncedServers() {
  if (!serverSyncReady) return false;
  if (servers.some((server) => syncedServerJson.get(server.id) !== serverCardJson(server))) return true;
  return [...syncedServerJson.keys()].some((id) => !servers.some((server) => server.id === id));
}

async function syncServersToBackend() {
  if (!serverSyncReady) return;
  if (serverSyncInFlight) {
    await serverSyncInFlight;
  }
  serverSyncInFlight = (async () => {
    for (const [index, server] of servers.entries()) {
      const json = serverCardJson(server);
      if (syncedServerJson.get(server.id) === json) continue;
      const result = await api(`/api/servers/config/${encodeURIComponent(server.id)}`, {
        method: "PUT",
        body: JSON.stringify({ card: JSON.parse(json), position: index }),
      });
      syncedServerJson.set(server.id, json);
      if (result?.revision !== undefined) serverSyncRevision = result.revision;
    }
    for (const id of [...syncedServerJson.keys()]) {
      if (servers.some((server) => server.id === id)) continue;
      const result = await api(`/api/servers/config/${encodeURIComponent(id)}`, { method: "DELETE" });
      syncedServerJson.delete(id);
      if (result?.revision !== undefined) serverSyncRevision = result.revision;
    }
  })();
  try {
    await serverSyncInFlight;
  } catch (error) {
    showToast(error.message || "Could not save server settings on the host.", "error", "", { notify: false });
  } finally {
    serverSyncInFlight = null;
  }
}

function localServerCards() {
  try {
    const parsed = JSON.parse(localStorage.getItem(SERVERS_KEY) || "null");
    return Array.isArray(parsed) ? parsed.filter((item) => item && item.id) : [];
  } catch {
    return [];
  }
}

function adoptBackendServers(payload) {
  const list = (payload?.servers || []).map((item, index) => normalizeServer({ ...(item.card || {}), id: item.id, name: item.name || item.card?.name, port: item.port, lanBind: item.lan_bind }, index));
  if (!list.length) return false;
  servers = list;
  syncedServerJson.clear();
  servers.forEach((server) => syncedServerJson.set(server.id, serverCardJson(server)));
  serverSyncRevision = payload?.revision ?? null;
  if (!servers.some((server) => server.id === selectedServerId)) selectedServerId = servers[0]?.id || null;
  localStorage.setItem(SERVERS_KEY, JSON.stringify(servers));
  return true;
}

async function loadServersFromBackend() {
  let payload = await api("/api/servers/config");
  const local = localServerCards();
  if (!payload?.migrated) {
    // One-time import of this browser's cards; the host keeps any ids it already has.
    const cards = local.length ? local : (payload?.servers?.length ? [] : [defaultServer()]);
    payload = await api("/api/servers/config/migrate", { method: "POST", body: JSON.stringify({ cards }) });
  } else if (!payload?.servers?.length) {
    payload = await api("/api/servers/config/migrate", { method: "POST", body: JSON.stringify({ cards: [] }) });
  }
  if (!adoptBackendServers(payload)) {
    servers = [defaultServer()];
    syncedServerJson.clear();
  }
  serverSyncReady = true;
  scheduleServerSync();
  renderInstances();
}

function serverEditingInProgress() {
  const active = document.activeElement;
  return Boolean(active && active.closest && active.closest(".instance-panel, .instance-name-edit, #add-server-form"));
}

async function refreshServersFromBackend() {
  if (!serverSyncReady || hasUnsyncedServers() || serverEditingInProgress()) return;
  try {
    const payload = await api("/api/servers/config");
    if (payload?.revision === serverSyncRevision) return;
    if (hasUnsyncedServers() || serverEditingInProgress()) return;
    if (adoptBackendServers(payload)) renderInstances();
  } catch {
    /* offline: keep the cached list */
  }
}

function selectedServer() {
  return servers.find((server) => server.id === selectedServerId) || servers[0];
}

function nextPort() {
  const used = new Set(servers.map((server) => Number(server.port)));
  let port = 1234;
  while (used.has(port)) port += 1;
  return port;
}

function serverLabel(server) {
  return `${server.name} (Port ${server.port})`;
}

function standbyLabel(value) {
  if (!value) return "—";
  const model = modelById(value);
  if (model) return `${model.name} (${model.quantisation})`;
  return STANDBY_OPTIONS.find((option) => option.value === value)?.label || value;
}

function modelDisplayName(value) {
  if (!value) return "";
  const model = modelById(value) || modelRecordFor({ model: value });
  return model?.name || value;
}

function modelPathFor(value) {
  if (!value) return "";
  const model = modelById(value) || modelRecordFor({ model: value });
  return model?.path || value;
}

function pluginTabMeta(name) {
  if (!String(name || "").startsWith("plugin:")) return null;
  const view = [...document.querySelectorAll(".view")].find((item) => item.dataset.view === name);
  if (!view) return null;
  return { title: view.dataset.title || "Plugin", subtitle: view.dataset.subtitle || "" };
}

function switchTab(name, { updateHash = true } = {}) {
  const meta = VIEWS[name] || pluginTabMeta(name);
  if (!meta) name = "dashboard";

  const current = document.querySelector("[data-tab][aria-selected='true']")?.dataset.tab;
  if (current === "settings" && name !== "settings") collapseAllSettingsCards();
  if (current === "models" && name !== "models") collapseUploadCardIfIdle();

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    const selected = btn.dataset.tab === name;
    btn.setAttribute("aria-selected", selected ? "true" : "false");
  });

  document.querySelectorAll(".view").forEach((view) => {
    view.hidden = view.dataset.view !== name;
  });

  document.body.classList.toggle("is-chat-view", name === "chat");

  const shown = VIEWS[name] || pluginTabMeta(name) || VIEWS.dashboard;
  const title = document.getElementById("page-title");
  const subtitle = document.getElementById("page-subtitle");
  if (title) title.textContent = shown.title;
  if (subtitle) subtitle.textContent = shown.subtitle;
  const menuLabel = document.getElementById("tab-menu-current");
  if (menuLabel) menuLabel.textContent = "Menu";
  closeTabMenu();
  document.title = `${shown.title} · Anvil-LLM`;

  if (updateHash) {
    const next = `#${name}`;
    if (window.location.hash !== next) {
      history.replaceState(null, "", next);
    }
  }

  setClusterVisible(name === "cluster");
  if (name === "settings") loadMediaLibrary().catch(() => {});
  setServerStatsVisible(name === "dashboard");
  if (name === "dashboard") paintIdleCharts();
  if (name === "settings") ensureEngineInstallButtons();
  if (name === "marketplace") {
    refreshMarketplace().catch((error) => {
      showToast(error.message || "Could not load the marketplace.", "error");
    });
  }
  if (name === "chat") {
    refreshChatModels().catch(() => {});
  }
}

function applyTheme(theme) {
  const next = THEMES.has(theme) ? theme : "copper";
  document.documentElement.dataset.theme = next;
  localStorage.setItem(THEME_KEY, next);

  document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
    const active = btn.dataset.themeChoice === next;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });

  paintIdleCharts();
}


function telemetryGpuSelection() {
  if (!featureAllowed("multi_gpu")) return String(primaryGpuIndex());
  return selectedTelemetryGpu || "all";
}

function aggregateTelemetryGpus(gpus) {
  if (!gpus.length) {
    return {
      available: false,
      name: "No GPU detected",
      util_percent: 0,
      memory: { used_mb: 0, total_mb: 0, percent: 0 },
      temperature_c: null,
      power_w: null,
      power_limit_w: null,
    };
  }
  if (gpus.length === 1) return gpus[0];
  const used = gpus.reduce((sum, gpu) => sum + Number(gpu.memory?.used_mb || 0), 0);
  const total = gpus.reduce((sum, gpu) => sum + Number(gpu.memory?.total_mb || 0), 0);
  const temps = gpus.map((gpu) => gpu.temperature_c).filter((value) => value != null);
  const powers = gpus.map((gpu) => gpu.power_w).filter((value) => value != null);
  const limits = gpus.map((gpu) => gpu.power_limit_w).filter((value) => value != null);
  const util = gpus.reduce((sum, gpu) => sum + Number(gpu.util_percent || 0), 0) / gpus.length;
  return {
    available: true,
    name: gpus.map((gpu) => gpu.name).filter(Boolean).join(", ") || "All GPUs",
    util_percent: util,
    memory: { used_mb: used, total_mb: total, percent: total ? (used / total) * 100 : 0 },
    temperature_c: temps.length ? Math.max(...temps) : null,
    power_w: powers.length ? powers.reduce((sum, value) => sum + value, 0) : null,
    power_limit_w: limits.length ? limits.reduce((sum, value) => sum + value, 0) : null,
  };
}

const TEMP_SENSOR_COLORS = ["#d97736", "#4c9be8", "#6bbf73", "#c76ad6", "#e0c15a", "#e07a7a", "#7ad0c8", "#b0a0e8"];
let tempHistoryRangeHours = 72;
let tempHistoryCache = null;
const tempSensorColors = new Map();

function tempColorFor(label) {
  if (!tempSensorColors.has(label)) {
    tempSensorColors.set(label, TEMP_SENSOR_COLORS[tempSensorColors.size % TEMP_SENSOR_COLORS.length]);
  }
  return tempSensorColors.get(label);
}

function tempReadings(snapshot) {
  return (snapshot?.temps || []).filter((t) => t && t.label && t.temp_c != null && Number.isFinite(Number(t.temp_c)));
}

function paintTempSpans(target, temps, { units = true } = {}) {
  target.replaceChildren();
  temps.forEach((t, i) => {
    if (i) target.append(document.createTextNode(" · "));
    const value = Number(t.temp_c);
    const warn = Number.isFinite(Number(t.warn_c)) && t.warn_c != null ? Number(t.warn_c) : 70;
    const crit = Number.isFinite(Number(t.crit_c)) && t.crit_c != null ? Number(t.crit_c) : 85;
    const span = document.createElement("span");
    span.className = `temp-value ${value >= crit ? "is-hot" : value >= warn ? "is-warm" : "is-ok"}`;
    span.append(document.createTextNode(`${t.label} ${Math.round(value)}`));
    if (units) {
      const unit = document.createElement("span");
      unit.className = "temp-unit";
      unit.textContent = "°C";
      span.append(unit);
    } else {
      span.append(document.createTextNode("°C"));
    }
    target.append(span);
  });
}

function fitTopbarTemps(pill, items, temps) {
  paintTempSpans(items, temps);
  pill.hidden = temps.length === 0;
  if (pill.hidden) return;
  const center = document.getElementById("topbar-center");
  if (!center) return;
  let keep = temps.length;
  while (keep > 1 && (items.scrollWidth > items.clientWidth + 1 || pill.scrollWidth > center.clientWidth)) {
    keep -= 1;
    paintTempSpans(items, temps.slice(0, keep));
  }
  if (temps.length && pill.scrollWidth > center.clientWidth) {
    pill.hidden = true;
  }
}

// v1.6.2j: compact temperature line under the Telemetry subtitle (host GPUs, CPU sensors, plugin sensors).
function renderTelemetryTemps(snapshot) {
  const line = document.getElementById("telemetry-temps");
  const temps = tempReadings(snapshot);
  const desktop = window.matchMedia("(min-width: 769px)").matches;
  const pill = document.getElementById("topbar-temps");
  const items = document.getElementById("topbar-temps-items");
  if (pill && items) {
    fitTopbarTemps(pill, items, temps);
    const worst = temps.reduce((acc, t) => {
      const value = Number(t.temp_c);
      const warn = Number.isFinite(Number(t.warn_c)) && t.warn_c != null ? Number(t.warn_c) : 70;
      const crit = Number.isFinite(Number(t.crit_c)) && t.crit_c != null ? Number(t.crit_c) : 85;
      if (value >= crit) return "is-hot";
      if (value >= warn && acc !== "is-hot") return "is-warm";
      return acc;
    }, "is-active");
    const dot = document.getElementById("topbar-temps-dot");
    if (dot) dot.className = `telemetry-plugin-dot ${worst === "is-hot" ? "is-warn" : "is-active"}`;
  }
  if (!line) return;
  const showCard = !desktop || Boolean(pill?.hidden);
  line.replaceChildren();
  line.hidden = !showCard || temps.length === 0;
  if (!line.hidden) paintTempSpans(line, temps, { units: false });
  const fans = (snapshot?.temps || []).map((t) => Number(t.fan_percent)).filter((n) => Number.isFinite(n));
  if (!line.hidden && fans.length) {
    line.append(document.createTextNode(` · Fan ${Math.round(fans.reduce((a, b) => a + b, 0) / fans.length)}%`));
  }
  line.onclick = () => openTempHistory();
  line.onkeydown = (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openTempHistory();
    }
  };
}

function renderTopbarSpeeds(snapshot) {
  const pill = document.getElementById("topbar-speed");
  if (!pill) return;
  const tp = snapshot?.throughput || {};
  const liveTg = Number(tp.tokens_per_sec) || 0;
  const livePp = Number(tp.prompt_tokens_per_sec) || 0;
  const tg = liveTg > 0 ? liveTg : Number(tp.last_tokens_per_sec) || 0;
  const pp = livePp > 0 ? livePp : Number(tp.last_prompt_tokens_per_sec) || 0;
  const tgEl = document.getElementById("topbar-tg-val");
  const ppEl = document.getElementById("topbar-pp-val");
  if (tgEl) tgEl.textContent = formatTps(tg);
  if (ppEl) ppEl.textContent = formatTps(pp);
  const idle = liveTg <= 0 && livePp <= 0;
  pill.classList.toggle("is-idle", idle);
  const dot = document.getElementById("topbar-speed-dot");
  if (dot) dot.className = `telemetry-plugin-dot ${idle ? "" : "is-active"}`;
}

async function openTempHistory() {
  const modal = document.getElementById("temp-history-modal");
  if (!modal) return;
  modal.hidden = false;
  document.getElementById("temp-history-close")?.focus();
  try {
    const data = await api("/api/temps/history");
    showTempHistorySettings(data);
    drawTempHistory(data);
  } catch (error) {
    const note = document.getElementById("temp-history-note");
    if (note) note.textContent = error.message || "Could not load temperature history.";
  }
}

function showTempHistorySettings(data) {
  const interval = document.getElementById("temp-history-interval");
  const hours = document.getElementById("temp-history-hours");
  const title = document.getElementById("temp-history-title");
  if (interval && data.interval_s) interval.value = data.interval_s;
  if (hours && data.hours) hours.value = data.hours;
  if (title && data.hours) title.textContent = "Temperature History";
}

function drawTempHistory(data) {
  tempHistoryCache = data;
  const svg = document.getElementById("temp-history-chart");
  const toggles = document.getElementById("temp-history-toggles");
  if (!svg || !toggles) return;
  const series = data.series || {};
  const labels = Object.keys(series);
  labels.forEach((label) => tempColorFor(label));
  const sensors = labels.join("|");
  if (toggles.dataset.sensors !== sensors) {
    toggles.replaceChildren();
    labels.forEach((label) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-ghost btn-compact";
      btn.dataset.sensor = label;
      const swatch = document.createElement("span");
      swatch.className = "temp-sensor-swatch";
      swatch.style.background = tempColorFor(label);
      btn.append(swatch, document.createTextNode(label));
      btn.setAttribute("aria-pressed", "true");
      btn.addEventListener("click", () => {
        const on = btn.getAttribute("aria-pressed") === "true";
        btn.setAttribute("aria-pressed", on ? "false" : "true");
        btn.classList.toggle("is-off", on);
        drawTempHistory(tempHistoryCache || data);
      });
      toggles.append(btn);
    });
    toggles.dataset.sensors = sensors;
  }
  const enabled = new Set([...toggles.querySelectorAll("button")].filter((btn) => btn.getAttribute("aria-pressed") === "true").map((btn) => btn.dataset.sensor));
  const maxT = Date.now() / 1000;
  const cutoff = maxT - tempHistoryRangeHours * 3600;
  const width = 640;
  const height = 240;
  const pad = { l: 44, r: 12, t: 16, b: 28 };
  const w = width - pad.l - pad.r;
  const h = height - pad.t - pad.b;
  const visible = [];
  labels.forEach((label) => {
    (series[label] || []).forEach((point) => {
      if (Number(point.at) >= cutoff) visible.push(point);
    });
  });
  const minT = cutoff;
  const values = visible.map((p) => Number(p.temp_c)).filter((n) => Number.isFinite(n));
  let yMin = values.length ? Math.min(...values) : 20;
  let yMax = values.length ? Math.max(...values) : 80;
  yMin = Math.max(0, Math.floor((yMin - 4) / 5) * 5);
  yMax = Math.ceil((yMax + 4) / 5) * 5;
  if (yMax - yMin < 10) yMax = yMin + 10;
  const ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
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
    label.textContent = `${Math.round(yMax - ((yMax - yMin) * i) / 4)}°C`;
    svg.append(label);
  }
  for (let i = 0; i <= 4; i += 1) {
    const x = pad.l + (w * i) / 4;
    const tick = document.createElementNS(ns, "text");
    tick.setAttribute("x", x);
    tick.setAttribute("y", height - 8);
    tick.setAttribute("text-anchor", i === 0 ? "start" : i === 4 ? "end" : "middle");
    tick.setAttribute("class", "history-axis");
    const at = minT + ((maxT - minT) * i) / 4;
    const stamp = new Date(at * 1000);
    tick.textContent = tempHistoryRangeHours > 24
      ? stamp.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false })
      : stamp.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
    svg.append(tick);
  }
  const gap = Number(data.gap_seconds) || 180;
  const hoverPoints = [];
  labels.forEach((label) => {
    if (!enabled.has(label)) return;
    const points = (series[label] || []).filter((p) => Number(p.at) >= cutoff);
    if (!points.length) return;
    const path = document.createElementNS(ns, "path");
    let d = "";
    let prev = 0;
    points.forEach((point) => {
      const x = pad.l + ((Number(point.at) - minT) / (maxT - minT)) * w;
      const y = pad.t + h - ((Math.max(yMin, Math.min(yMax, Number(point.temp_c) || 0)) - yMin) / (yMax - yMin)) * h;
      d += `${!d || Number(point.at) - prev > gap ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)} `;
      prev = Number(point.at);
      hoverPoints.push({ x, y, label, temp: Number(point.temp_c), at: Number(point.at) });
    });
    path.setAttribute("d", d.trim());
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", tempColorFor(label));
    path.setAttribute("stroke-width", "2");
    svg.append(path);
  });
  const cursor = document.createElementNS(ns, "line");
  cursor.setAttribute("class", "history-cursor");
  cursor.setAttribute("y1", pad.t);
  cursor.setAttribute("y2", pad.t + h);
  cursor.style.display = "none";
  const readout = document.createElementNS(ns, "text");
  readout.setAttribute("class", "history-readout");
  readout.setAttribute("y", pad.t + 12);
  svg.append(cursor, readout);
  svg.onpointermove = (event) => {
    if (!hoverPoints.length) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const x = ((event.clientX - rect.left) / rect.width) * width;
    let best = hoverPoints[0];
    hoverPoints.forEach((point) => {
      if (Math.abs(point.x - x) < Math.abs(best.x - x)) best = point;
    });
    cursor.setAttribute("x1", best.x);
    cursor.setAttribute("x2", best.x);
    cursor.style.display = "";
    readout.setAttribute("x", Math.min(width - pad.r - 4, Math.max(pad.l + 4, best.x + 6)));
    readout.textContent = `${best.label} ${Math.round(best.temp)}°C · ${new Date(best.at * 1000).toLocaleTimeString()}`;
  };
  svg.onpointerleave = () => {
    cursor.style.display = "none";
    readout.textContent = "";
  };
}

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function pluginStatItem(item) {
  if (!item || typeof item !== "object") return "";
  const value = String(item.value ?? "").trim();
  const label = String(item.label ?? "").trim();
  if (!value && !label) return "";
  const valueHtml = value
    ? (item.accent === false ? esc(value) : `<span class="telemetry-plugin-val">${esc(value)}</span>`)
    : "";
  return [valueHtml, label ? esc(label) : ""].filter(Boolean).join(" ");
}

let pluginStatsMarkup = "";

function renderPluginStats(snapshot) {
  const el = document.getElementById("telemetry-plugin-stats");
  if (!el) return;
  const rows = Array.isArray(snapshot?.plugin_stats) ? snapshot.plugin_stats : [];
  if (!rows.length) {
    pluginStatsMarkup = "";
    el.hidden = true;
    el.innerHTML = "";
    return;
  }
  const html = rows.map((row) => {
    const state = row?.state === "idle" || row?.state === "warn" ? row.state : "active";
    const items = (Array.isArray(row?.items) ? row.items : []).map(pluginStatItem).filter(Boolean).join(" · ");
    const name = esc(row?.label || row?.plugin_id || "Plugin");
    return `<button type="button" class="telemetry-plugin-pill" data-plugin-id="${esc(row?.plugin_id || "")}">`
      + `<span class="telemetry-plugin-dot is-${state}" aria-hidden="true"></span>`
      + `<strong>${name}</strong>`
      + (items ? `<span class="telemetry-plugin-items">${items}</span>` : "")
      + `</button>`;
  }).join("");
  el.hidden = false;
  if (html !== pluginStatsMarkup) {
    pluginStatsMarkup = html;
    el.innerHTML = html;
  }
}

const WORKER_RINGS_KEY = "anvil-worker-gpu-rings";
let clusterRingState = null;
let clusterRingHistories = {};
let clusterRingTimer = null;

function includeWorkerGpuRings() {
  return localStorage.getItem(WORKER_RINGS_KEY) === "1";
}

function alignSeries(values, length) {
  const nums = (values || []).map((value) => Number(value) || 0);
  const n = Math.max(1, length);
  if (nums.length >= n) return nums.slice(nums.length - n);
  return new Array(n - nums.length).fill(0).concat(nums);
}

function workerRingEntries() {
  if (!includeWorkerGpuRings() || telemetryGpuSelection() !== "all") return [];
  const workers = (clusterRingState?.workers || []).filter((worker) => worker.status === "online");
  const length = Math.max(telemetryHistory.length, 1);
  const rows = [];
  workers.forEach((worker) => {
    const name = worker.name || worker.id || "worker";
    const gpus = ((worker.telemetry || {}).gpus || []).filter((gpu) => gpu && typeof gpu === "object")
      .slice().sort((a, b) => Number(a.index ?? 0) - Number(b.index ?? 0));
    const history = clusterRingHistories[worker.id];
    gpus.forEach((gpu, position) => {
      const index = gpu.index ?? position;
      const series = history?.gpus?.[String(index)] || {};
      const vramTotal = Number(gpu.vram_total) || 0;
      const vramUsed = Number(gpu.vram_used) || 0;
      rows.push({
        index,
        label: `${name} GPU${index}`,
        util_percent: Number(gpu.util) || 0,
        memory: { percent: vramTotal > 0 ? (vramUsed / vramTotal) * 100 : 0 },
        utilSeries: alignSeries(series.util, length),
        vramSeries: alignSeries(series.vram, length),
        remote: true,
      });
    });
  });
  return rows;
}

function hostRingGpus(snapshot) {
  const gpus = snapshot?.gpus || [];
  if (!snapshot?.gpu_available || telemetryGpuSelection() !== "all") return null;
  const local = [...gpus].sort((a, b) => Number(a.index ?? 0) - Number(b.index ?? 0)).map((gpu) => ({
    ...gpu,
    label: gpuRingLabel(gpu.index),
    remote: false,
  }));
  const extra = workerRingEntries();
  const rings = extra.length ? local.concat(extra) : local;
  return rings.length >= 2 ? rings : null;
}

async function refreshWorkerRingSources() {
  if (!includeWorkerGpuRings()) return;
  try {
    const data = await api("/api/cluster");
    clusterRingState = data;
    const online = (data.workers || []).filter((worker) => worker.status === "online");
    const next = {};
    await Promise.all(online.map(async (worker) => {
      try {
        next[worker.id] = await api(`/api/cluster/workers/${encodeURIComponent(worker.id)}/history`);
      } catch {
        next[worker.id] = clusterRingHistories[worker.id] || null;
      }
    }));
    clusterRingHistories = next;
    if (latestTelemetry) applyTelemetrySnapshot(latestTelemetry, { record: false });
  } catch {
    /* Free tier or offline: host rings stay as they are. */
  }
}

function bindWorkerGpuRings() {
  const input = document.getElementById("worker-gpu-rings");
  if (!input) return;
  input.checked = includeWorkerGpuRings();
  const sync = () => {
    localStorage.setItem(WORKER_RINGS_KEY, input.checked ? "1" : "0");
    if (!input.checked) {
      clusterRingState = null;
      clusterRingHistories = {};
    }
    if (latestTelemetry) applyTelemetrySnapshot(latestTelemetry, { record: false });
    if (input.checked) refreshWorkerRingSources();
  };
  input.addEventListener("change", sync);
  if (clusterRingTimer) window.clearInterval(clusterRingTimer);
  clusterRingTimer = window.setInterval(() => {
    if (includeWorkerGpuRings() && document.visibilityState === "visible") refreshWorkerRingSources();
  }, 5000);
  if (input.checked) refreshWorkerRingSources();
}

function selectedTelemetryGpuView(snapshot) {
  const gpus = snapshot?.gpus || [];
  if (!snapshot?.gpu_available || !gpus.length) {
    return snapshot?.gpu || aggregateTelemetryGpus([]);
  }
  const choice = telemetryGpuSelection();
  if (choice === "all") return aggregateTelemetryGpus(gpus);
  return gpus.find((gpu) => String(gpu.index) === String(choice)) || aggregateTelemetryGpus([]);
}

function formatGb(value, digits = 1) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "0 GB";
  const text = numeric >= 10 ? numeric.toFixed(0) : numeric.toFixed(digits);
  return `${text} GB`;
}

function formatUptime(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (days) return `${days}d ${hours}h`;
  if (hours) return `${hours}h ${minutes}m`;
  return `${minutes}m`;
}

function setTelemetryStatus(state) {
  const pill = document.getElementById("telemetry-status");
  if (!pill) return;
  pill.classList.remove("is-live", "is-reconnect", "is-offline");
  if (state === "live") {
    pill.textContent = "LIVE";
    pill.classList.add("is-live");
  } else if (state === "reconnect") {
    pill.textContent = "RECONNECTING";
    pill.classList.add("is-reconnect");
  } else {
    pill.textContent = "OFFLINE";
    pill.classList.add("is-offline");
  }
}

/* v1.7.0b: nested per-GPU rings (Apple Watch style) when "All GPUs" is picked and there are 2+ GPUs. */
const GPU_RING_COLORS = ["var(--accent)", "#2bb5a8", "#e8b04a", "#d96fa8", "#7f9cf5", "#9ccc65"];
/* v1.7.0c: extra ring colours (GPU1..GPU5) are configurable in Settings > Appearance, stored on this device. */
const GPU_RING_COLORS_KEY = "llm-dash-gpu-ring-colors";
const GPU_RING_DEFAULT_EXTRAS = GPU_RING_COLORS.slice(1);
const HEX_COLOR = /^#[0-9a-f]{6}$/i;

function loadExtraRingColors() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(GPU_RING_COLORS_KEY) || "null"); } catch { saved = null; }
  return GPU_RING_DEFAULT_EXTRAS.map((d, i) => (Array.isArray(saved) && HEX_COLOR.test(String(saved[i] || "")) ? saved[i] : d));
}

let extraRingColors = loadExtraRingColors();

function gpuRingColor(i) {
  const idx = i % GPU_RING_COLORS.length;
  return idx === 0 ? GPU_RING_COLORS[0] : extraRingColors[idx - 1];
}

function setExtraRingColors(colors) {
  extraRingColors = GPU_RING_DEFAULT_EXTRAS.map((d, i) => (colors && HEX_COLOR.test(String(colors[i] || "")) ? colors[i] : d));
  localStorage.setItem(GPU_RING_COLORS_KEY, JSON.stringify(extraRingColors));
  document.querySelectorAll("[data-ring-color]").forEach((input) => {
    input.value = extraRingColors[Number(input.dataset.ringColor)];
  });
  if (latestTelemetry) applyTelemetrySnapshot(latestTelemetry, { record: false });
  paintIdleCharts();
}

function bindExtraRingColors() {
  const inputs = document.querySelectorAll("[data-ring-color]");
  inputs.forEach((input) => {
    input.value = extraRingColors[Number(input.dataset.ringColor)];
    input.addEventListener("input", () => {
      const next = extraRingColors.slice();
      next[Number(input.dataset.ringColor)] = input.value;
      setExtraRingColors(next);
    });
  });
  document.getElementById("gpu-ring-colors-default")?.addEventListener("click", () => setExtraRingColors(GPU_RING_DEFAULT_EXTRAS));
  bindWorkerGpuRings();
}

function formatWatts(value) {
  const halves = Math.round((Number(value) || 0) * 2);
  return halves % 2 === 0 ? String(halves / 2) : (halves / 2).toFixed(1);
}

function powerCaption(gpu) {
  if (!gpu || gpu.power_w == null || !Number.isFinite(Number(gpu.power_w))) return "";
  const used = `${formatWatts(gpu.power_w)} W`;
  return gpu.power_limit_w != null && Number.isFinite(Number(gpu.power_limit_w))
    ? `${used} / ${formatWatts(gpu.power_limit_w)} W`
    : used;
}

function gpuRingLabel(index) {
  return `GPU${index}`;
}

/* rings: array of { percent, label } (outer first), or null for the normal single arc. */
function setGaugeRings(key, rings, scope = null) {
  const root = (scope || document).querySelector(`[data-metric="${key}"]`);
  if (!root) return;
  const svg = root.querySelector(".gauge-svg");
  const gauge = root.querySelector(".gauge");
  if (!svg || !gauge) return;
  svg.querySelectorAll(".gauge-ring").forEach((node) => node.remove());
  const track = svg.querySelector(".gauge-track");
  const fill = svg.querySelector(".gauge-fill");
  let labels = gauge.querySelector(".gauge-ring-labels");
  const multi = Array.isArray(rings) && rings.length >= 2;
  if (!multi) {
    [track, fill].forEach((node) => { if (node) { node.style.strokeWidth = ""; node.style.stroke = ""; } });
    if (track) track.setAttribute("d", "M 16 70 A 54 54 0 0 1 124 70");
    if (fill) fill.setAttribute("d", "M 16 70 A 54 54 0 0 1 124 70");
    if (labels) labels.remove();
    return;
  }
  const n = rings.length;
  const width = n <= 2 ? 6 : n === 3 ? 5 : 4;
  const gap = 2;
  const outer = 54;
  const inner = 16;
  const step = n <= 1 ? width + gap : Math.min(width + gap, (outer - inner) / Math.max(1, n - 1));
  const stroke = Math.max(2, Math.min(width, step - 0.6));
  const ns = "http://www.w3.org/2000/svg";
  rings.forEach((ring, i) => {
    const r = outer - i * step;
    const d = `M ${70 - r} 70 A ${r} ${r} 0 0 1 ${70 + r} 70`;
    const pct = Math.max(0, Math.min(100, Number(ring.percent) || 0));
    const color = gpuRingColor(i);
    let t; let f;
    if (i === 0) {
      t = track; f = fill;
    } else {
      t = document.createElementNS(ns, "path");
      t.setAttribute("class", "gauge-track gauge-ring");
      f = document.createElementNS(ns, "path");
      f.setAttribute("class", "gauge-fill gauge-ring");
      f.setAttribute("pathLength", "100");
      svg.insertBefore(t, svg.querySelector("text"));
      svg.insertBefore(f, svg.querySelector("text"));
    }
    [t, f].forEach((node) => { if (node) { node.setAttribute("d", d); node.style.strokeWidth = String(stroke); } });
    if (f) {
      f.setAttribute("stroke-dasharray", `${pct} 100`);
      f.style.stroke = color;
    }
  });
  if (!labels) {
    labels = document.createElement("div");
    labels.className = "gauge-ring-labels";
    gauge.append(labels);
  }
  labels.replaceChildren(...rings.flatMap((ring, i) => {
    const span = document.createElement("span");
    if (i) {
      const sep = document.createElement("span");
      sep.textContent = "·";
      span.append(sep, document.createTextNode(" "));
    }
    const val = document.createElement("span");
    val.style.color = gpuRingColor(i);
    val.textContent = `${ring.label} ${Math.round(Number(ring.percent) || 0)}%`;
    span.append(val);
    return span;
  }));
}

function setGauge(key, percent, reading, sub, caption, aria, scope = null) {
  /* v1.6.2e: `scope` lets the Telemetry card's worker view fill its own copy of the gauges. */
  const root = (scope || document).querySelector(`[data-metric="${key}"]`);
  if (!root) return;
  const pct = Math.max(0, Math.min(100, Number(percent) || 0));
  const fill = root.querySelector(".gauge-fill");
  if (fill) fill.setAttribute("stroke-dasharray", `${pct} 100`);
  const readingEl = root.querySelector(".gauge-reading");
  if (readingEl) readingEl.textContent = reading;
  const subEl = root.querySelector(".gauge-sub");
  if (subEl) subEl.textContent = sub;
  const idle = root.querySelector("[data-metric-idle]");
  if (idle) idle.textContent = `${reading} · ${sub}`;
  const cap = root.querySelector("[data-metric-caption]");
  if (cap) cap.textContent = caption;
  const gauge = root.querySelector("[data-metric-gauge]");
  if (gauge && aria) gauge.setAttribute("aria-label", aria);
}

function applyTelemetrySnapshot(snapshot, { record = true } = {}) {
  if (!snapshot) return;
  latestTelemetry = snapshot;
  if (record) {
    telemetryHistory = [...telemetryHistory, snapshot].slice(-60);
  }
  const host = snapshot.host || {};
  const ram = host.memory || {};
  const disk = host.disk || {};
  const gpu = selectedTelemetryGpuView(snapshot);
  const available = Boolean(snapshot.gpu_available && gpu?.available);
  const kicker = document.getElementById("telemetry-kicker");
  /* v1.6.2e: leave the "Cluster worker …" kicker alone while a worker is the selected source. */
  if (kicker && !kicker.closest(".telemetry-card")?.classList.contains("is-worker-source")) {
    const bits = ["Live host CPU, memory, and GPU"];
    if (host.uptime_seconds) bits.push(`Up ${formatUptime(host.uptime_seconds)}`);
    if (disk.total_gb) bits.push(`Disk ${disk.percent ?? 0}% of ${formatGb(disk.total_gb)}`);
    kicker.textContent = bits.join(" · ");
  }
  renderTelemetryTemps(snapshot);
  renderTopbarSpeeds(snapshot);
  renderPluginStats(snapshot);
  if (!available) {
    setGauge("gpu", 0, "0%", "No GPU", "No GPU detected", "GPU utilisation 0 percent, no GPU detected");
    setGaugeRings("gpu", null);
    setGaugeRings("vram", null);
    setGauge("vram", 0, "0%", "No GPU", "No GPU detected", "VRAM usage 0 percent, no GPU detected");
  } else {
    const temp = gpu.temperature_c != null ? `${gpu.temperature_c}°C` : "live";
    const power = powerCaption(gpu) || gpu.name || "live";
    setGauge("gpu", gpu.util_percent, `${Math.round(Number(gpu.util_percent) || 0)}%`, temp, power, `GPU utilisation ${Math.round(Number(gpu.util_percent) || 0)} percent`);
    const mem = gpu.memory || {};
    const vramSub = `${formatGb((mem.used_mb || 0) / 1024)} / ${formatGb((mem.total_mb || 0) / 1024)}`;
    /* v1.7.0b: power shows only under GPU utilisation. */
    setGauge("vram", mem.percent, `${Math.round(Number(mem.percent) || 0)}%`, vramSub, gpu.name || "", `VRAM usage ${Math.round(Number(mem.percent) || 0)} percent`);
  }
  const ringGpus = available ? hostRingGpus(snapshot) : null;
  setGaugeRings("gpu", ringGpus && ringGpus.map((g) => ({ percent: g.util_percent, label: g.label || gpuRingLabel(g.index) })), null);
  setGaugeRings("vram", ringGpus && ringGpus.map((g) => ({ percent: g.memory?.percent, label: g.label || gpuRingLabel(g.index) })), null);
  const ramSub = `${formatGb(ram.used_gb)} / ${formatGb(ram.total_gb)}`;
  const mmapGb = Number(ram.model_mmap_gb) || 0;
  const modelRssGb = Number(ram.model_rss_gb) || 0;
  const cachedGb = Number(ram.cached_gb) || 0;
  /* v1.5.5: --no-mmap / re-attached servers: fall back to the model's total resident RAM. */
  const ramCaption = mmapGb > 0
    ? `Model mmap ${formatGb(mmapGb)} · Cached ${formatGb(cachedGb)}`
    : modelRssGb > 0
      ? `Model RAM ${formatGb(modelRssGb)} · Cached ${formatGb(cachedGb)}`
      : (cachedGb > 0 ? `Cached ${formatGb(cachedGb)} · Free ${formatGb(ram.available_gb)}` : (disk.total_gb ? `Disk ${disk.percent}% of ${formatGb(disk.total_gb)}` : "System memory"));
  setGauge("ram", ram.percent, `${Number(ram.percent || 0).toFixed(1)}%`, ramSub, ramCaption, `System memory ${ram.percent || 0} percent`);
  applyRamBreakdown(ram);
  const cpuSub = host.cpu_count ? `${host.cpu_count} cores` : "CPU";
  const cpuCaption = host.cpu_freq_mhz ? `${Math.round(host.cpu_freq_mhz)} MHz` : (host.uptime_seconds ? `Up ${formatUptime(host.uptime_seconds)}` : "CPU");
  setGauge("cpu", host.cpu_percent, `${Number(host.cpu_percent || 0).toFixed(1)}%`, cpuSub, cpuCaption, `CPU utilisation ${host.cpu_percent || 0} percent`);
  const emulated = document.getElementById("telemetry-emulated-badge");
  if (emulated) emulated.hidden = !snapshot.emulated;
  applyThroughput(snapshot);
  applyNetworkThroughput(snapshot);
  applyWorkerGpus(snapshot);
  paintIdleCharts();
}

/* v1.6.2: connected cluster workers' GPUs (from their heartbeats) next to this host's gauges. */
function applyWorkerGpus(snapshot) {
  const strip = document.getElementById("worker-gpu-strip");
  const list = document.getElementById("worker-gpu-list");
  if (!strip || !list) return;
  const gpus = Array.isArray(snapshot.worker_gpus) ? snapshot.worker_gpus : [];
  const card = strip.closest(".telemetry-card");
  if (!gpus.length || card?.classList.contains("is-worker-source")) {
    strip.hidden = true;
    return;
  }
  const gbText = (mb) => (mb == null ? "?" : `${(Number(mb) / 1024).toFixed(1)} GB`);
  list.replaceChildren(...gpus.map((gpu) => {
    const tile = document.createElement("div");
    tile.className = "worker-tele-tile";
    const label = document.createElement("span");
    label.className = "worker-tele-label";
    label.textContent = `${gpu.worker || "Worker"} · ${gpu.name || "GPU"}`;
    const value = document.createElement("strong");
    value.className = "worker-tele-value";
    value.textContent = gpu.util == null ? "–" : `${Math.round(Number(gpu.util))}%`;
    const sub = document.createElement("small");
    sub.className = "hint";
    sub.textContent = `VRAM ${gbText(gpu.vram_used)} / ${gbText(gpu.vram_total)}${gpu.temp != null ? ` · ${Math.round(Number(gpu.temp))}°C` : ""}`;
    const bar = document.createElement("progress");
    bar.max = 100;
    bar.value = Math.max(0, Math.min(100, Number(gpu.util) || 0));
    tile.append(label, value, sub, bar);
    return tile;
  }));
  strip.hidden = false;
}

/* v1.5.1: memory-mapped GGUF weights live in the page cache, so show it next to "used". */
function applyRamBreakdown(ram) {
  const set = (id, value) => {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  };
  const has = (key) => ram && ram[key] !== undefined && ram[key] !== null;
  set("ram-used", has("used_gb") ? formatGb(ram.used_gb) : "—");
  set("ram-cached", has("cached_gb") ? formatGb(ram.cached_gb) : "—");
  const mmapGb = Number(ram?.model_mmap_gb) || 0;
  const rssGb = Number(ram?.model_rss_gb) || 0;
  const useRss = mmapGb < 0.05 && rssGb > 0;
  set("ram-mmap-label", useRss ? "Model RAM" : "Model mmap");
  set("ram-mmap", useRss ? formatGb(rssGb) : (has("model_mmap_gb") ? formatGb(ram.model_mmap_gb) : "—"));
  const mmapCell = document.getElementById("ram-mmap");
  if (mmapCell) mmapCell.title = rssGb > 0 ? `llama-server resident: ${formatGb(rssGb)} total · ${formatGb(mmapGb)} memory-mapped GGUF pages` : "";
  set("ram-available", has("available_gb") ? formatGb(ram.available_gb) : "—");
  const box = document.getElementById("ram-breakdown");
  if (box) box.title = "Cached = Linux page cache + buffers (includes memory-mapped model weights). Model mmap = resident GGUF pages of running llama-server processes.";
}

function formatTps(value) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n.toFixed(1) : "0.0";
}

function networkRates(snapshot) {
  const net = (snapshot && (snapshot.network || snapshot.host?.network)) || {};
  const fromBytes = (bytes, mbs) => {
    const raw = Number(bytes);
    if (Number.isFinite(raw) && raw >= 0) return raw / 1_000_000;
    const fallback = Number(mbs);
    return Number.isFinite(fallback) && fallback > 0 ? fallback : 0;
  };
  return {
    rx: fromBytes(net.rx_bytes_per_sec, net.rx_mb_per_sec),
    tx: fromBytes(net.tx_bytes_per_sec, net.tx_mb_per_sec),
  };
}

function formatRateMBs(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return "0.0";
  if (n >= 100) return n.toFixed(0);
  if (n >= 10) return n.toFixed(1);
  if (n >= 1) return n.toFixed(1);
  if (n >= 0.01) return n.toFixed(2);
  return n.toFixed(3);
}

function formatRateLabel(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return { value: "0.0", unit: "MB/s", text: "0.0 MB/s" };
  if (n >= 1) {
    const valueText = formatRateMBs(n);
    return { value: valueText, unit: "MB/s", text: `${valueText} MB/s` };
  }
  const kbs = n * 1000;
  const valueText = kbs >= 10 ? kbs.toFixed(0) : kbs >= 1 ? kbs.toFixed(1) : kbs.toFixed(2);
  return { value: valueText, unit: "KB/s", text: `${valueText} KB/s` };
}

function historyAverage(series) {
  if (!series.length) return 0;
  const total = series.reduce((sum, value) => sum + (Number(value) || 0), 0);
  return total / series.length;
}

/* tok/s charts sit at 0 between requests; skip those so idle gaps do not drag the average down. */
function activeHistoryAverage(series, fallback) {
  const active = series.filter((value) => (Number(value) || 0) > 0);
  if (active.length) return historyAverage(active);
  const last = Number(fallback) || 0;
  return last > 0 ? last : 0;
}

function networkScaleMax(peak) {
  const grown = Math.max(0, Number(peak) || 0) * 1.15;
  if (grown <= 1) return 1;
  if (grown <= 5) return 5;
  if (grown <= 10) return 10;
  if (grown <= 25) return 25;
  if (grown <= 50) return 50;
  if (grown <= 125) return 125;
  return niceCeiling(grown);
}

function applyNetworkThroughput(snapshot) {
  const strip = document.getElementById("net-strip");
  if (!strip) return;
  const { rx, tx } = networkRates(snapshot);
  const current = rx + tx;
  const series = seriesFromHistory("net");
  const historyPeak = series.reduce((max, value) => Math.max(max, Number(value) || 0), current);
  const prev = series.length >= 2 ? Number(series[series.length - 2]) || 0 : current;
  const busy = current >= 0.01;
  strip.classList.toggle("is-active", busy);
  const currentFmt = formatRateLabel(current);
  const value = document.getElementById("net-value");
  if (value) value.textContent = currentFmt.value;
  const unit = document.getElementById("net-unit");
  if (unit) unit.textContent = currentFmt.unit;
  const state = document.getElementById("net-state");
  if (state) {
    state.textContent = busy ? "Active" : "Idle";
    state.classList.toggle("is-live", busy);
  }
  const sub = document.getElementById("net-sub");
  if (sub) sub.textContent = `↓ rx ${formatRateLabel(rx).text} · ↑ tx ${formatRateLabel(tx).text}`;
  const peakEl = document.getElementById("net-peak");
  if (peakEl) peakEl.textContent = formatRateLabel(historyPeak).text;
  const avgEl = document.getElementById("net-avg");
  if (avgEl) avgEl.textContent = formatRateLabel(historyAverage(series)).text;
  const lastEl = document.getElementById("net-last");
  if (lastEl) lastEl.textContent = formatRateLabel(prev).text;
}

function applyThroughput(snapshot) {
  const strip = document.getElementById("throughput-strip");
  if (!strip) return;
  const tp = snapshot.throughput || {};
  const live = Number(tp.tokens_per_sec) || 0;
  const active = Number(tp.active_requests) || 0;
  const last = Number(tp.last_tokens_per_sec) || 0;
  const generating = live > 0 || active > 0;
  const current = live > 0 ? live : last;
  const series = seriesFromHistory("tps");
  const peak = series.reduce((max, value) => Math.max(max, Number(value) || 0), current);
  strip.classList.toggle("is-active", generating);
  strip.dataset.source = tp.source || "idle";
  const value = document.getElementById("throughput-value");
  if (value) value.textContent = formatTps(current);
  const state = document.getElementById("throughput-state");
  if (state) {
    state.textContent = generating ? (tp.source === "emulated" ? "Generating · EMU" : "Generating") : "Idle";
    state.classList.toggle("is-live", generating);
  }
  const sub = document.getElementById("throughput-sub");
  if (sub) {
    if (generating) {
      sub.textContent = active > 0 ? `${active} active request${active === 1 ? "" : "s"}` : "Generation just finished";
    } else if (last > 0 && tp.last_at) {
      const ago = Math.max(0, Math.round(Date.now() / 1000 - Number(tp.last_at)));
      const when = ago < 60 ? `${ago}s ago` : ago < 3600 ? `${Math.round(ago / 60)}m ago` : `${Math.round(ago / 3600)}h ago`;
      sub.textContent = `Last: ${formatTps(last)} tok/s · ${when}`;
    } else {
      sub.textContent = "No generation yet";
    }
  }
  const peakEl = document.getElementById("throughput-peak");
  if (peakEl) peakEl.textContent = formatTps(peak);
  const avgEl = document.getElementById("throughput-avg");
  if (avgEl) avgEl.textContent = formatTps(activeHistoryAverage(series, last));
  const lastGen = document.getElementById("throughput-last");
  if (lastGen) lastGen.textContent = formatTps(last);
  const activeEl = document.getElementById("throughput-active");
  if (activeEl) {
    const slotCount = Number(active) || 0;
    const clientCount = Number(tp.inflight_count) || 0;
    activeEl.textContent = `${slotCount} slot${slotCount === 1 ? "" : "s"}`;
    activeEl.classList.toggle("is-live", slotCount > 0);
    const clientEl = document.getElementById("throughput-clients");
    if (clientEl) {
      clientEl.textContent = `${clientCount} request${clientCount === 1 ? "" : "s"}`;
      clientEl.classList.toggle("is-live", clientCount > 0);
    }
  }
  window.dispatchEvent(new CustomEvent("anvil:throughput", { detail: tp }));
  applyPromptThroughput(tp, generating);
}

function applyPromptThroughput(tp, generating) {
  const strip = document.getElementById("pp-strip");
  if (!strip) return;
  const live = Number(tp.prompt_tokens_per_sec) || 0;
  const last = Number(tp.last_prompt_tokens_per_sec) || 0;
  const current = live > 0 ? live : last;
  const series = seriesFromHistory("pp");
  const peak = series.reduce((max, value) => Math.max(max, Number(value) || 0), current);
  const busy = live > 0;
  strip.classList.toggle("is-active", busy);
  const value = document.getElementById("pp-value");
  if (value) value.textContent = formatTps(current);
  const state = document.getElementById("pp-state");
  if (state) {
    state.textContent = busy ? "Processing" : (generating ? "Generating" : "Idle");
    state.classList.toggle("is-live", busy);
  }
  const sub = document.getElementById("pp-sub");
  if (sub) {
    if (busy) sub.textContent = "Prompt evaluation speed of the latest request";
    else if (last > 0) sub.textContent = `Last: ${formatTps(last)} pp tok/s`;
    else sub.textContent = "No prompt processed yet";
  }
  const peakEl = document.getElementById("pp-peak");
  if (peakEl) peakEl.textContent = formatTps(peak);
  const avgEl = document.getElementById("pp-avg");
  if (avgEl) avgEl.textContent = formatTps(activeHistoryAverage(series, last));
  const lastEl = document.getElementById("pp-last");
  if (lastEl) lastEl.textContent = formatTps(last);
}

function ingestTelemetryPayload(payload) {
  if (!payload) return;
  if (Array.isArray(payload.history) && payload.current) {
    // history points may be slim; prefer current-only if history items lack host
    if (payload.history.length && payload.history[0]?.host) {
      telemetryHistory = payload.history.slice(-60);
    } else {
      telemetryHistory = telemetryHistory.slice(-60);
    }
    applyTelemetrySnapshot(payload.current, { record: !payload.history?.length || !payload.history[0]?.host });
    if (payload.history?.length && payload.history[0]?.host) paintIdleCharts();
    return;
  }
  if (payload.current) applyTelemetrySnapshot(payload.current);
}

function seriesFromHistory(key) {
  return telemetryHistory.map((snapshot) => {
    const host = snapshot.host || {};
    const gpu = selectedTelemetryGpuView(snapshot);
    if (key === "cpu") return Number(host.cpu_percent || 0);
    if (key === "ram") return Number(host.memory?.percent || 0);
    if (key === "gpu") return snapshot.gpu_available ? Number(gpu.util_percent || 0) : 0;
    if (key === "vram") return snapshot.gpu_available ? Number(gpu.memory?.percent || 0) : 0;
    if (key === "tps") return Number(snapshot.throughput?.tokens_per_sec || 0);
    if (key === "pp") {
      const live = Number(snapshot.throughput?.prompt_tokens_per_sec || 0);
      const last = Number(snapshot.throughput?.last_prompt_tokens_per_sec || 0);
      return live > 0 ? live : last;
    }
    if (key === "net" || key === "net-rx" || key === "net-tx") {
      const rates = networkRates(snapshot);
      if (key === "net-rx") return rates.rx;
      if (key === "net-tx") return rates.tx;
      return rates.rx + rates.tx;
    }
    return 0;
  });
}

function telemetrySocketUrl() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/telemetry`;
}

function scheduleTelemetryReconnect() {
  window.clearTimeout(telemetryReconnectTimer);
  setTelemetryStatus("reconnect");
  telemetryReconnectTimer = window.setTimeout(() => {
    connectTelemetrySocket();
  }, telemetryBackoff);
  telemetryBackoff = Math.min(telemetryBackoff * 2, 10000);
}

function connectTelemetrySocket() {
  if (telemetrySocket && (telemetrySocket.readyState === WebSocket.OPEN || telemetrySocket.readyState === WebSocket.CONNECTING)) {
    return;
  }
  telemetryManualClose = false;
  setTelemetryStatus("reconnect");
  let socket;
  try {
    socket = new WebSocket(telemetrySocketUrl());
  } catch {
    scheduleTelemetryReconnect();
    return;
  }
  telemetrySocket = socket;
  socket.addEventListener("open", () => {
    telemetryBackoff = 1000;
    setTelemetryStatus("live");
  });
  socket.addEventListener("message", (event) => {
    let payload = null;
    try {
      payload = JSON.parse(event.data);
    } catch {
      return;
    }
    if (payload.type === "hello") {
      if (Array.isArray(payload.history) && payload.history[0]?.host) {
        telemetryHistory = payload.history.slice(-60);
      }
      if (payload.current) applyTelemetrySnapshot(payload.current, { record: !(payload.history && payload.history[0]?.host) });
      else paintIdleCharts();
      setTelemetryStatus("live");
      return;
    }
    if (payload.type === "restarting") {
      noteRestarting(payload);
      return;
    }
    if (payload.type === "notification" || payload.type === "notice") {
      showToast(payload.title || payload.message || "Cluster update", payload.kind || "warning", payload.detail || "", { notify: true });
      return;
    }
    if (payload.type === "sample" && payload.current) {
      applyTelemetrySnapshot(payload.current);
      setTelemetryStatus("live");
    }
  });
  socket.addEventListener("close", () => {
    if (telemetrySocket === socket) telemetrySocket = null;
    if (!telemetryManualClose) {
      noteConnectionLost();
      scheduleTelemetryReconnect();
    }
  });
  socket.addEventListener("error", () => {
    try { socket.close(); } catch { /* ignore */ }
  });
}

async function pollTelemetryHttp() {
  if (document.visibilityState !== "visible") return;
  if (telemetrySocket && telemetrySocket.readyState === WebSocket.OPEN) return;
  try {
    const data = await api("/api/telemetry");
    ingestTelemetryPayload(data);
  } catch {
    /* socket reconnect handles recovery */
  }
}

function startTelemetryHttpPoll() {
  if (telemetryPollTimer) return;
  telemetryPollTimer = window.setInterval(pollTelemetryHttp, TELEMETRY_POLL_MS);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") pollTelemetryHttp();
  });
}

async function startTelemetry() {
  setTelemetryStatus("reconnect");
  try {
    const data = await api("/api/telemetry");
    ingestTelemetryPayload(data);
  } catch {
    /* socket can still connect */
  }
  connectTelemetrySocket();
  startTelemetryHttpPoll();
}

function niceCeiling(value) {
  if (!(value > 0)) return 10;
  const exp = 10 ** Math.floor(Math.log10(value));
  const norm = value / exp;
  const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return nice * exp;
}

function sparklineMax(values) {
  const peak = (values || []).reduce((max, value) => Math.max(max, Number(value) || 0), 0);
  const minFloor = 10;
  return Math.min(100, Math.max(niceCeiling(peak * 1.25), minFloor));
}

function chartStyles() {
  const styles = getComputedStyle(document.documentElement);
  return {
    accent: styles.getPropertyValue("--accent").trim() || "#d97736",
    grid: styles.getPropertyValue("--chart-grid").trim() || "#262b33",
    gridWidth: parseFloat(styles.getPropertyValue("--chart-grid-width")) || 1,
    baselineWidth: parseFloat(styles.getPropertyValue("--chart-line-width")) || 1.5,
    baselineAlpha: parseFloat(styles.getPropertyValue("--chart-line-alpha")) || 0.28,
  };
}

/* Draws one sparkline canvas from a plain array of numbers. Used by the host charts and (v1.6.2e) the worker view. */
function drawSparkline(canvas, series, seriesKey, look = chartStyles()) {
  const { accent, grid, gridWidth, baselineWidth, baselineAlpha } = look;
  const parent = canvas.parentElement;
  const cssWidth = Math.max(parent?.clientWidth || canvas.clientWidth || 200, 80);
  const cssHeight = Number(canvas.dataset.height) || 72;
  const isTps = seriesKey === "tps" || seriesKey === "pp";
  const isNet = seriesKey === "net" || seriesKey === "net-rx" || seriesKey === "net-tx";
  const dpr = window.devicePixelRatio || 1;

  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const gpuLines = Array.isArray(canvas._gpuLines) && canvas._gpuLines.length >= 2 ? canvas._gpuLines : null;
  const values = series.length ? series : [0];
  const scaleValues = gpuLines ? values.concat(...gpuLines.map((line) => line.values || [])) : values;
  const maxVal = isNet
    ? networkScaleMax(Math.max(...values, 0))
    : isTps
      ? Math.max(niceCeiling(Math.max(...values, 0) * 1.25), 10)
      : sparklineMax(scaleValues);
  const scale = canvas.closest(".chart-block, .throughput-chart")?.querySelector("[data-chart-scale]")
    || parent?.querySelector("[data-chart-scale]")
    || document.querySelector(`[data-chart-scale="${seriesKey}"]`);
  if (scale) {
    const unit = isNet ? (canvas.dataset.unit || "MB/s") : isTps ? "tok/s" : "%";
    scale.textContent = `scale: 0–${maxVal} ${unit}`;
  }

  ctx.strokeStyle = grid;
  ctx.lineWidth = gridWidth;
  for (let i = 1; i <= 3; i += 1) {
    const y = Math.round((cssHeight / 4) * i) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(cssWidth, y);
    ctx.stroke();
  }

  const step = values.length > 1 ? cssWidth / (60 - 1) : cssWidth;
  const pad = cssHeight >= 60 ? 8 : 5;
  ctx.beginPath();
  values.forEach((value, index) => {
    const x = values.length === 1 ? 0 : index * step;
    const y = cssHeight - pad - (cssHeight - pad * 2) * (Math.max(0, Math.min(maxVal, value)) / maxVal);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  const lines = Array.isArray(canvas._gpuLines) && canvas._gpuLines.length >= 2 && !isTps && !isNet ? canvas._gpuLines : null;
  const drawLine = (vals, color) => {
    const st = vals.length > 1 ? cssWidth / (60 - 1) : cssWidth;
    ctx.beginPath();
    vals.forEach((value, index) => {
      const x = vals.length === 1 ? 0 : index * st;
      const y = cssHeight - pad - (cssHeight - pad * 2) * (Math.max(0, Math.min(maxVal, value)) / maxVal);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.globalAlpha = Math.max(baselineAlpha, 0.7);
    ctx.lineWidth = baselineWidth;
    ctx.stroke();
    ctx.globalAlpha = 1;
  };
  if (lines) {
    lines.forEach((line, i) => {
      const color = i === 0 ? accent : line.color;
      drawLine(line.values && line.values.length ? line.values : [0], color);
    });
    return;
  }
  ctx.strokeStyle = accent;
  ctx.globalAlpha = Math.max(baselineAlpha, 0.7);
  ctx.lineWidth = baselineWidth;
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function paintIdleCharts() {
  const look = chartStyles();
  /* Worker-view canvases use .worker-chart (not .idle-chart), so host history never lands on them. */
  const ringGpus = hostRingGpus(latestTelemetry);
  document.querySelectorAll(".idle-chart").forEach((canvas) => {
    const key = canvas.dataset.series || "";
    canvas._gpuLines = ringGpus && (key === "gpu" || key === "vram")
      ? ringGpus.map((g, i) => ({
        color: gpuRingColor(i),
        values: g.remote
          ? (key === "gpu" ? g.utilSeries : g.vramSeries) || []
          : telemetryHistory.map((snap) => {
            const match = (snap.gpus || []).find((x) => String(x.index) === String(g.index));
            if (!snap.gpu_available || !match) return 0;
            return key === "gpu" ? Number(match.util_percent || 0) : Number(match.memory?.percent || 0);
          }),
      }))
      : null;
    drawSparkline(canvas, seriesFromHistory(key), key, look);
  });
}

function formatSliderValue(kind, value) {
  const numeric = Number(value);
  if (kind === "context") return numeric.toLocaleString("en-GB");
  if (kind === "layers") return numeric >= 99 ? "99 (All)" : String(numeric);
  if (kind === "temp") return numeric.toFixed(2);
  if (kind === "logsize") return `${numeric} MB`;
  return String(value);
}

function updateSlider(input) {
  const min = Number(input.min);
  const max = Number(input.max);
  const val = Number(input.value);
  const pct = max === min ? 0 : ((val - min) / (max - min)) * 100;
  input.style.setProperty("--slider-fill", `${pct}%`);
  // v1.5.1: look inside the slider's own field first so a panel that is not attached yet
  // (server settings drawer) still shows the saved value instead of the HTML default.
  const readoutId = input.dataset.readout || "";
  const readout = readoutId
    ? (input.closest(".field")?.querySelector(`#${CSS.escape(readoutId)}`) || document.getElementById(readoutId))
    : null;
  if (readout) readout.textContent = formatSliderValue(input.dataset.slider, val);
}

function bindSliders(root = document, server = null) {
  root.querySelectorAll("input[data-slider]").forEach((input) => {
    updateSlider(input);
    if (input.dataset.bound === "1") return;
    input.dataset.bound = "1";
    input.addEventListener("input", () => {
      updateSlider(input);
      if (input.dataset.scope === "new") return;
      const current = server || selectedServer();
      if (!current) return;
      if (input.dataset.slider === "context") current.context = Number(input.value);
      if (input.dataset.slider === "layers") current.layers = Number(input.value);
      if (input.dataset.slider === "temp") current.temperature = Number(input.value);
      if (["context", "layers", "temp"].includes(input.dataset.slider) && current.preset) {
        current.preset = "";
        root.querySelectorAll("[data-preset]").forEach((chip) => {
          chip.classList.remove("is-active");
          chip.setAttribute("aria-pressed", "false");
        });
      }
      if (input.dataset.slider === "logsize") {
        persistLogSettings();
        return;
      }
      persistServers();
    });
  });
}

function copyText(text) {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(text);
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  document.execCommand("copy");
  area.remove();
  return Promise.resolve();
}

function visibleLogs() {
  const query = logState.query.trim().toLowerCase();
  return logState.lines.filter((line) => {
    if (logState.level !== "all" && line.level !== logState.level) return false;
    if (logState.instance !== "all" && line.instance !== logState.instance && line.instance !== "all") {
      return false;
    }
    if (!query) return true;
    const haystack = `${line.time} ${line.level} ${line.source} ${line.msg}`.toLowerCase();
    return haystack.includes(query);
  });
}

function serverTagForLog(line) {
  const raw = line?.instance || "";
  if (!raw || raw === "all") return "[system]";
  const server = servers.find((item) => item.id === raw || item.name === raw);
  return `[${server?.name || raw}]`;
}

function paintLogViewer(viewer, { tagged = false } = {}) {
  if (!viewer) return;
  const pinned = viewer.scrollHeight - viewer.scrollTop - viewer.clientHeight <= 24;
  const lines = visibleLogs();
  if (!lines.length) {
    viewer.textContent = logState.lines.length ? "—  no lines match the current filters" : "—  waiting for server logs";
    return;
  }
  viewer.replaceChildren(
    ...lines.map((line) => {
      const row = document.createElement("span");
      row.className = `log-line is-${(line.level || "INFO").toLowerCase()}`;
      const time = document.createElement("span");
      time.className = "log-time";
      time.textContent = line.time;
      const level = document.createElement("span");
      level.className = "log-level";
      level.textContent = String(line.level || "INFO").padEnd(5, " ");
      const tag = document.createElement("span");
      tag.className = "log-server";
      tag.textContent = serverTagForLog(line);
      row.append(time, "  ", level, "  ", tag, "  ", document.createTextNode(line.msg));
      if (!tagged) {
        const source = document.createElement("span");
        source.className = "log-source";
        source.textContent = `  ${line.source}`;
        tag.after(source);
      }
      return row;
    }),
  );
  if (pinned) viewer.scrollTop = viewer.scrollHeight;
}

function renderLogs() {
  paintLogViewer(document.getElementById("log-viewer"), { tagged: false });
  paintLogViewer(document.getElementById("dashboard-log-viewer"), { tagged: true });
}

function logPlainText() {
  const lines = visibleLogs();
  if (!lines.length) return document.getElementById("log-viewer")?.textContent?.trim() || "";
  return lines
    .map((line) => `${line.time}  ${String(line.level || "INFO").padEnd(5, " ")}  ${serverTagForLog(line)}  ${line.msg}`)
    .join("\n");
}

function downloadLogs() {
  const blob = new Blob([`${logPlainText()}\n`], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "anvil-llm-logs.txt";
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function clearLogs({ toast = true } = {}) {
  logState.lines = [];
  renderLogs();
  if (toast) showToast("Logs cleared.");
}

function loadLogSettings() {
  try {
    return JSON.parse(localStorage.getItem(LOG_SETTINGS_KEY) || "null") || {};
  } catch {
    return {};
  }
}

function persistLogSettings() {
  const maxMb = Number(document.getElementById("log-max-size")?.value || 50);
  const retention = document.getElementById("log-retention")?.value || "7";
  localStorage.setItem(LOG_SETTINGS_KEY, JSON.stringify({ maxMb, retention }));
}

function applyLogSettings() {
  const saved = loadLogSettings();
  const size = document.getElementById("log-max-size");
  const retention = document.getElementById("log-retention");
  if (size) size.value = String(saved.maxMb || 50);
  if (retention) retention.value = saved.retention || "7";
  if (size) updateSlider(size);
}

function helpButton(key, label) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "help-tip";
  btn.dataset.tip = TIPS[key];
  btn.setAttribute("aria-label", `About ${label}`);
  btn.setAttribute("aria-expanded", "false");
  btn.textContent = "?";
  return btn;
}

function labelled(text, key) {
  const wrap = document.createElement("span");
  wrap.className = "field-label";
  wrap.append(text, " ", helpButton(key, text));
  return wrap;
}

function hideTip() {
  const tip = document.getElementById("float-tip");
  if (tip) tip.hidden = true;
  document.querySelectorAll(".help-tip[aria-expanded='true']").forEach((btn) => {
    btn.setAttribute("aria-expanded", "false");
  });
  tipAnchor = null;
}

function placeTip(anchor) {
  const tip = document.getElementById("float-tip");
  if (!tip || !anchor?.dataset.tip) return;
  tip.hidden = false;
  tip.textContent = anchor.dataset.tip;
  tipAnchor = anchor;
  anchor.setAttribute("aria-expanded", "true");
  const rect = anchor.getBoundingClientRect();
  const box = tip.getBoundingClientRect();
  let top = rect.top - box.height - 8;
  if (top < 8) top = rect.bottom + 8;
  if (top + box.height > window.innerHeight - 8) {
    top = Math.max(8, window.innerHeight - box.height - 8);
  }
  let left = rect.left + rect.width / 2 - box.width / 2;
  left = Math.min(Math.max(8, left), window.innerWidth - box.width - 8);
  tip.style.top = `${Math.round(top)}px`;
  tip.style.left = `${Math.round(left)}px`;
}

function closeMenu() {
  const menu = document.getElementById("app-menu");
  if (!menu) return;
  menu.hidden = true;
  menu.replaceChildren();
  document.querySelectorAll("[data-open-load-menu]").forEach((btn) => {
    btn.setAttribute("aria-expanded", "false");
  });
}

function openLoadMenu(anchor) {
  const modelId = anchor.dataset.modelId;
  if (!featureAllowed("multi_server")) {
    const primary = primaryServer();
    if (!modelId) {
      showToast("Scan a .gguf library first, then load a model into a server.");
      return;
    }
    if (!primary) {
      showToast("No primary server is configured.");
      return;
    }
    assignModelToServer(modelId, primary.id);
    return;
  }

  const menu = document.getElementById("app-menu");
  if (!menu) return;
  const already = !menu.hidden && menu.dataset.anchor === "load";
  closeMenu();
  if (already) return;

  menu.dataset.anchor = "load";
  if (!servers.length) {
    const empty = document.createElement("button");
    empty.type = "button";
    empty.setAttribute("role", "menuitem");
    empty.textContent = "No servers configured";
    empty.disabled = true;
    menu.append(empty);
  } else {
    const menuModel = modelById(modelId);
    servers.forEach((server) => {
      const item = document.createElement("button");
      item.type = "button";
      item.setAttribute("role", "menuitem");
      item.textContent = serverLabel(server);
      // v1.5.5: diffusion models load into diffusion servers only (and LLMs into llama servers).
      if (menuModel && !modelFitsServer(menuModel, server)) {
        item.disabled = true;
        item.title = isDiffusionModel(menuModel) ? "Image models load into Image · Stable Diffusion servers" : "LLMs load into llama-server servers";
      }
      item.addEventListener("click", (event) => {
        event.preventDefault();
        closeMenu();
        const modelId = anchor.dataset.modelId;
        if (!modelId) {
          showToast("Scan a .gguf library first, then load a model into a server.");
          return;
        }
        assignModelToServer(modelId, server.id);
      });
      menu.append(item);
    });
  }

  menu.hidden = false;
  anchor.setAttribute("aria-expanded", "true");
  const rect = anchor.getBoundingClientRect();
  const width = menu.offsetWidth;
  let left = rect.right - width;
  left = Math.min(Math.max(8, left), window.innerWidth - width - 8);
  let top = rect.bottom + 4;
  if (top + menu.offsetHeight > window.innerHeight - 8) {
    top = Math.max(8, rect.top - menu.offsetHeight - 4);
  }
  menu.style.top = `${Math.round(top)}px`;
  menu.style.left = `${Math.round(left)}px`;
}

function renderLogFilter() {
  const select = document.getElementById("log-filter");
  if (!select) return;
  const previous = logState.instance;
  select.replaceChildren();
  const all = document.createElement("option");
  all.value = "all";
  all.textContent = "All instances";
  select.append(all);
  servers.forEach((server) => {
    const option = document.createElement("option");
    option.value = server.id;
    option.textContent = serverLabel(server);
    select.append(option);
  });
  const exists = previous === "all" || servers.some((server) => server.id === previous);
  select.value = exists ? previous : "all";
  logState.instance = select.value;
}

function renderStandbyTable() {
  const body = document.getElementById("standby-table-body");
  if (!body) return;
  const rows = servers.filter((server) => server.standbyEnabled);
  body.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.className = "empty-cell";
    td.textContent = "No standby models assigned. Enable Standby Model in a server's Settings, or when adding a server.";
    tr.append(td);
    body.append(tr);
    return;
  }
  rows.forEach((server) => {
    const locked = isServerLocked(server);
    const tr = document.createElement("tr");
    const model = document.createElement("td");
    const select = document.createElement("select");
    select.setAttribute("aria-label", `Standby model for ${server.name}`);
    fillStandbySelect(select, server.standbyModel);
    select.disabled = locked || !featureAllowed("standby_models");
    select.addEventListener("change", () => {
      server.standbyModel = select.value;
      server.standbyEnabled = true;
      persistServers();
      renderInstances();
      const label = modelDisplayName(select.value) || "the selected model";
      showToast(select.value ? `Standby model on ${server.name} set to ${label}.` : `Standby model cleared on ${server.name}.`);
    });
    model.append(select.closest(".select-with-location") || select);
    const assigned = document.createElement("td");
    assigned.textContent = server.name;
    const port = document.createElement("td");
    port.textContent = `Port ${server.port}`;
    const actions = document.createElement("td");
    const swap = document.createElement("button");
    swap.type = "button";
    swap.className = "btn btn-accent-outline btn-compact";
    swap.textContent = "Swap Model";
    swap.disabled = locked || !featureAllowed("standby_models") || !server.model || !server.standbyModel;
    swap.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      swapServerModels(server);
    });
    const wrap = document.createElement("div");
    wrap.className = "standby-actions";
    wrap.append(swap);
    actions.append(wrap);
    tr.append(model, assigned, port, actions);
    body.append(tr);
  });
}

function fillStandbySelect(select, current) {
  fillModelSelect(select, current, "Select a standby .gguf…");
}


/* v1.5.10b: live llama-server stats on each running Inference Instances card. */
let serverStatsTimer = null;
let serverStatsBusy = false;
let lastServerStats = {};

function currentViewName() {
  return document.querySelector("[data-tab][aria-selected='true']")?.dataset.tab || "";
}

function dashboardVisible() {
  return document.visibilityState === "visible" && currentViewName() === "dashboard";
}

function formatCount(value) {
  const n = Math.max(0, Math.round(Number(value) || 0));
  return n.toLocaleString();
}

const STATS_OPEN_KEY = "anvil-server-stats-open";

function statsOpenMap() {
  try {
    const raw = JSON.parse(localStorage.getItem(STATS_OPEN_KEY) || "{}");
    return raw && typeof raw === "object" ? raw : {};
  } catch {
    return {};
  }
}

function statsPanelOpen(serverId) {
  return Boolean(statsOpenMap()[serverId]);
}

function setStatsPanelOpen(serverId, open) {
  const map = statsOpenMap();
  if (open) map[serverId] = true;
  else delete map[serverId];
  localStorage.setItem(STATS_OPEN_KEY, JSON.stringify(map));
}

function syncStatsAffordance(serverId, available) {
  const block = document.querySelector(`.instance-block[data-server-id="${CSS.escape(serverId)}"]`);
  const row = block?.querySelector(".instance-row");
  if (!row) return;
  const open = available && statsPanelOpen(serverId);
  row.setAttribute("aria-expanded", open ? "true" : "false");
}

function toggleServerStats(serverId) {
  const block = document.querySelector(`.instance-block[data-server-id="${CSS.escape(serverId)}"]`);
  if (!block) return;
  const open = !statsPanelOpen(serverId);
  setStatsPanelOpen(serverId, open);
  const panel = block.querySelector(".instance-live-stats");
  if (panel && panel.childNodes.length) panel.hidden = !open;
  syncStatsAffordance(serverId, Boolean(panel && panel.childNodes.length));
  if (open) paintServerLiveStats(serverId, lastServerStats[serverId]);
}

function ensureServerLiveStatsEl(block) {
  let el = block.querySelector(".instance-live-stats");
  if (el) return el;
  el = document.createElement("div");
  el.className = "instance-live-stats";
  el.hidden = true;
  el.id = `server-stats-${block.dataset.serverId || ""}`;
  el.setAttribute("aria-live", "polite");
  el.setAttribute("aria-label", "Live server stats");
  const host = block.querySelector(".instance-card-body") || block;
  const load = host.querySelector(".instance-load");
  if (load) load.after(el);
  else {
    const row = block.querySelector(".instance-row");
    if (row) row.after(el);
    else block.append(el);
  }
  return el;
}

function makeLiveBar(ratio) {
  const track = document.createElement("div");
  track.className = "instance-live-bar";
  track.setAttribute("aria-hidden", "true");
  const fill = document.createElement("div");
  fill.className = "instance-live-bar-fill";
  const pct = Math.max(0, Math.min(100, (Number(ratio) || 0) * 100));
  fill.style.setProperty("--progress", `${pct}%`);
  track.append(fill);
  return track;
}

function makeLiveStat(key, label, value, unit, extra) {
  const wrap = document.createElement("div");
  wrap.className = "instance-live-stat";
  wrap.dataset.stat = key;
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  if (value !== "" && value != null) {
    const reading = document.createElement("span");
    reading.className = "instance-live-value";
    reading.textContent = value;
    dd.append(reading);
    if (unit) {
      const unitEl = document.createElement("span");
      unitEl.className = "instance-live-unit";
      unitEl.textContent = ` ${unit}`;
      dd.append(unitEl);
    }
  }
  if (extra) dd.append(extra);
  wrap.append(dt, dd);
  return wrap;
}

function paintServerLiveStats(serverId, stats) {
  const block = document.querySelector(`.instance-block[data-server-id="${CSS.escape(serverId)}"]`);
  if (!block) return;
  const el = ensureServerLiveStatsEl(block);
  const runtime = runtimeFor(serverId);
  const server = servers.find((item) => item.id === serverId);
  const show = Boolean(stats && stats.available)
    && (runtime.status || "stopped") === "running"
    && serverKind(server || {}) !== "diffusion"
    && !runtime.emulated;
  if (!show) {
    el.hidden = true;
    el.classList.remove("is-busy");
    el.replaceChildren();
    syncStatsAffordance(serverId, false);
    return;
  }
  el.hidden = !statsPanelOpen(serverId);
  syncStatsAffordance(serverId, true);
  el.classList.toggle("is-busy", Boolean(stats.busy));

  const list = document.createElement("dl");
  list.className = "instance-live-grid";
  list.append(
    makeLiveStat("pp", "Prompt", formatTps(stats.prompt_tokens_per_sec), "tok/s"),
    makeLiveStat("tg", "Generate", formatTps(stats.tokens_per_sec), "tok/s"),
    makeLiveStat("reply", "Reply", formatCount(stats.tokens_generated), "tokens"),
  );
  const progress = stats.prompt_progress_percent;
  if (progress != null && Number.isFinite(Number(progress))) {
    const pct = Math.max(0, Math.min(100, Number(progress)));
    list.append(makeLiveStat("prompt", "Prompt read", `${Math.round(pct)}%`, "", makeLiveBar(pct / 100)));
  }
  if (stats.context_total != null && Number(stats.context_total) > 0) {
    const used = Math.max(0, Number(stats.context_used) || 0);
    const total = Number(stats.context_total);
    list.append(makeLiveStat("ctx", "Context", `${formatCount(used)} / ${formatCount(total)}`, "", makeLiveBar(used / total)));
  }
  const slotCount = Number(stats.slot_count) || 0;
  if (slotCount > 0) {
    const slotsWrap = document.createElement("div");
    slotsWrap.className = "instance-live-slots";
    (stats.slots || []).forEach((slot, index) => {
      const pill = document.createElement("span");
      pill.className = `pill instance-slot-pill${slot.busy ? " is-busy" : ""}`;
      const number = Number.isInteger(slot.id) ? slot.id + 1 : index + 1;
      pill.textContent = slot.second_slot
        ? `Second slot · ${slot.busy ? "Busy" : "Idle"}`
        : slotCount === 1
          ? (slot.busy ? "Busy" : "Idle")
          : `Slot ${number} · ${slot.busy ? "Busy" : "Idle"}`;
      slotsWrap.append(pill);
    });
    list.append(makeLiveStat("slots", slotCount === 1 ? "Slot" : "Slots", "", "", slotsWrap));
  }
  el.replaceChildren(list);
}

/* v1.6.2h: compact live read / write tok/s of the request in progress on the server bar. */
function paintServerRwChip(serverId, stats) {
  const chip = document.querySelector('.instance-block[data-server-id="' + CSS.escape(serverId) + '"] [data-rw-chip]');
  if (!chip) return;
  const read = Number(stats?.prompt_tokens_per_sec) || 0;
  const write = Number(stats?.tokens_per_sec) || 0;
  const show = Boolean(stats && stats.available && stats.busy) && (read > 0 || write > 0);
  chip.hidden = !show;
  if (!show) {
    chip.textContent = "";
    chip.removeAttribute("title");
    return;
  }
  chip.textContent = "↓ " + formatTps(read) + " · ↑ " + formatTps(write) + " tok/s";
  chip.title = "Reading " + formatTps(read) + " tok/s · writing " + formatTps(write) + " tok/s";
}

function paintAllServerLiveStats(payload) {
  lastServerStats = payload && typeof payload === "object" ? payload : {};
  const ids = new Set([
    ...servers.map((server) => server.id),
    ...Object.keys(lastServerStats),
  ]);
  ids.forEach((id) => {
    paintServerLiveStats(id, lastServerStats[id]);
    paintServerRwChip(id, lastServerStats[id]);
  });
}

async function pullServerLiveStats() {
  if (serverStatsBusy || !dashboardVisible()) return;
  serverStatsBusy = true;
  try {
    const data = await api("/api/servers/stats");
    paintAllServerLiveStats(data?.servers || {});
  } catch {
    /* next tick retries */
  } finally {
    serverStatsBusy = false;
  }
}

function setServerStatsVisible(isVisible) {
  if (serverStatsTimer) {
    window.clearInterval(serverStatsTimer);
    serverStatsTimer = null;
  }
  if (!isVisible) return;
  pullServerLiveStats();
  serverStatsTimer = window.setInterval(() => {
    if (document.visibilityState === "visible") pullServerLiveStats();
  }, SERVER_STATS_POLL_MS);
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && currentViewName() === "dashboard") {
    pullServerLiveStats();
  }
});

function renderPresetSwitch() {
  const row = document.getElementById("preset-switch-row");
  const select = document.getElementById("primary-server");
  if (select) {
    const current = appSettings.primary_server_id || primaryServer()?.id || "";
    select.replaceChildren(...servers.map((server) => new Option(server.name || server.id, server.id)));
    if ([...select.options].some((option) => option.value === current)) select.value = current;
    if (!select.dataset.bound) {
      select.dataset.bound = "1";
      select.addEventListener("change", async () => {
        appSettings.primary_server_id = select.value;
        try {
          await api("/api/settings", { method: "POST", body: JSON.stringify({ primary_server_id: select.value }) });
        } catch { /* the choice still applies in this browser until settings save */ }
        renderInstances();
      });
    }
  }
  if (!row) return;
  row.replaceChildren();
  customPresets.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-ghost btn-compact";
    btn.textContent = preset.name;
    btn.title = "Load this preset on the primary server";
    btn.addEventListener("click", () => loadPresetOnPrimary(preset));
    row.append(btn);
  });
  const save = document.createElement("button");
  save.type = "button";
  save.className = "btn btn-accent-outline btn-compact";
  save.textContent = "Save as preset server";
  save.addEventListener("click", () => {
    const server = primaryServer();
    if (server) saveServerAsPreset(server, document);
  });
  row.append(save);
}

async function loadPresetOnPrimary(preset) {
  const server = primaryServer();
  if (!server || !preset) return;
  applyCustomPreset(server, preset, document);
  persistServers();
  const runtime = runtimeFor(server.id);
  showToast(`Loading ${preset.name} on ${server.name}…`, "info");
  try {
    if (runtime.status === "running" || runtime.status === "loading") await stopServerInstance(server);
    await startServerInstance(server);
  } catch (error) {
    showToast(error.message || "Could not load that preset.", "error");
  }
}

const DETAILS_OPEN_KEY = "anvil-server-details-open";
const detailsOpenMemory = {};

function detailsOpenMap() {
  try {
    const raw = JSON.parse(localStorage.getItem(DETAILS_OPEN_KEY) || "{}");
    return raw && typeof raw === "object" ? raw : {};
  } catch {
    return {};
  }
}

function detailsSectionKey(node) {
  if (!node) return "";
  if (node.id) return node.id;
  const named = [...node.classList].find((name) => name.startsWith("ss-") || name === "drawer");
  return named || node.querySelector("summary")?.textContent?.trim() || "";
}

function rememberDetailsOpen(serverId, node) {
  const key = detailsSectionKey(node);
  if (!serverId || !key) return;
  const map = detailsOpenMap();
  const row = { ...(map[serverId] || {}), ...(detailsOpenMemory[serverId] || {}) };
  if (node.open) row[key] = true;
  else delete row[key];
  detailsOpenMemory[serverId] = row;
  map[serverId] = row;
  try {
    localStorage.setItem(DETAILS_OPEN_KEY, JSON.stringify(map));
  } catch {
    /* private mode */
  }
}

function captureInstanceUi() {
  const list = document.getElementById("instance-list");
  const snap = { details: {}, values: {}, focus: null, scrolls: {}, windowY: window.scrollY };
  if (!list) return snap;
  list.querySelectorAll(".instance-block[data-server-id]").forEach((block) => {
    const serverId = block.dataset.serverId;
    block.querySelectorAll("details").forEach((node) => {
      const key = detailsSectionKey(node);
      if (!key) return;
      snap.details[`${serverId}:${key}`] = node.open;
      rememberDetailsOpen(serverId, node);
    });
    block.querySelectorAll("input, select, textarea").forEach((node) => {
      if (!node.id) return;
      snap.values[`${serverId}:${node.id}`] = node.type === "checkbox" || node.type === "radio" ? node.checked : node.value;
    });
    block.querySelectorAll(".instance-settings-drawer, .console, .drawer-body, .ss-advanced-body").forEach((node, index) => {
      snap.scrolls[`${serverId}:${node.className}:${index}`] = node.scrollTop;
    });
  });
  const active = document.activeElement;
  if (active && list.contains(active)) {
    const block = active.closest(".instance-block[data-server-id]");
    snap.focus = {
      serverId: block?.dataset.serverId || "",
      id: active.id || "",
      start: active.selectionStart,
      end: active.selectionEnd,
    };
  }
  return snap;
}

function restoreInstanceUi(snap) {
  if (!snap) return;
  const list = document.getElementById("instance-list");
  if (!list) return;
  const saved = detailsOpenMap();
  list.querySelectorAll(".instance-block[data-server-id]").forEach((block) => {
    const serverId = block.dataset.serverId;
    const row = { ...(saved[serverId] || {}), ...(detailsOpenMemory[serverId] || {}) };
    block.querySelectorAll("details").forEach((node) => {
      const key = detailsSectionKey(node);
      const live = snap.details[`${serverId}:${key}`];
      if (live === true || row[key]) node.open = true;
      node.addEventListener("toggle", () => rememberDetailsOpen(serverId, node));
    });
    block.querySelectorAll("input, select, textarea").forEach((node) => {
      const key = `${serverId}:${node.id}`;
      if (!node.id || !(key in snap.values)) return;
      if (node.type === "checkbox" || node.type === "radio") node.checked = Boolean(snap.values[key]);
      else node.value = snap.values[key];
    });
    block.querySelectorAll(".instance-settings-drawer, .console, .drawer-body, .ss-advanced-body").forEach((node, index) => {
      const top = snap.scrolls[`${serverId}:${node.className}:${index}`];
      if (top) node.scrollTop = top;
    });
  });
  if (snap.focus?.id) {
    const node = document.getElementById(snap.focus.id);
    if (node && list.contains(node)) {
      node.focus();
      if (typeof snap.focus.start === "number" && typeof node.setSelectionRange === "function") {
        try { node.setSelectionRange(snap.focus.start, snap.focus.end); } catch { /* not a text field */ }
      }
    }
  }
  if (typeof snap.windowY === "number") window.scrollTo(0, snap.windowY);
}

function renderInstances() {
  const list = document.getElementById("instance-list");
  if (!list) return;
  const uiSnap = captureInstanceUi();
  if (!servers.length) servers = [defaultServer()];
  if (!servers.some((server) => server.id === selectedServerId)) {
    selectedServerId = servers[0].id;
  }

  if (!featureAllowed("multi_server") && primaryServer()) {
    selectedServerId = primaryServer().id;
  }

  list.replaceChildren();
  servers.forEach((server) => {
    const locked = isServerLocked(server);
    const row = document.createElement("div");
    row.className = `instance-row${server.id === selectedServerId && !locked ? " is-selected" : ""}${locked ? " is-locked" : ""}`;
    row.dataset.serverId = server.id;
    if (!locked) {
      row.tabIndex = 0;
      row.setAttribute("role", "button");
      row.setAttribute("aria-pressed", server.id === selectedServerId ? "true" : "false");
    }

    const runtime = runtimeFor(server.id);
    const status = locked ? "locked" : (runtime.status || "stopped");
    const identity = document.createElement("div");
    identity.className = "instance-name-edit";
    const dot = document.createElement("span");
    dot.className = `status-dot${status === "running" ? " is-running" : status === "loading" ? " is-loading" : ""}`;
    dot.setAttribute("aria-hidden", "true");

    const title = document.createElement("span");
    title.className = "instance-title";
    const name = document.createElement("strong");
    name.textContent = server.name;
    name.title = server.name;
    title.title = server.name;
    const portTag = document.createElement("span");
    portTag.className = "instance-port-tag";
    portTag.textContent = `(Port ${server.port})`;
    if (serverKind(server) === "diffusion") portTag.textContent = "(Image · sd.cpp)";
    title.append(name, portTag);
    const loadedName = friendlyModelLabel(server, runtime);
    const modelCol = document.createElement("span");
    modelCol.className = "instance-model-col";
    if (loadedName) {
      const modelPill = document.createElement("span");
      modelPill.className = "pill model-name-pill";
      modelPill.textContent = loadedName;
      modelPill.title = loadedName;
      modelCol.append(modelPill);
    }
    if (serverKind(server) === "diffusion") {
      const kindPill = document.createElement("span");
      kindPill.className = "pill diffusion-pill";
      kindPill.textContent = "DIFFUSION";
      title.append(" ", kindPill);
    }
    if (serverKind(server) !== "diffusion" && server.rpcWorkerOnly) {
      const workerPill = document.createElement("span");
      workerPill.className = "pill worker-only-pill";
      workerPill.textContent = "Worker only";
      workerPill.title = "Host GPUs are not used. The model is placed on the ticked cluster workers.";
      title.append(" ", workerPill);
    }
    const templateChoice = normalizeChatTemplate(server.chatTemplate);
    if (serverKind(server) !== "diffusion" && templateChoice !== "builtin") {
      const templatePill = document.createElement("span");
      templatePill.className = "pill chat-template-pill";
      templatePill.textContent = `Template: ${chatTemplateLabel(templateChoice)}`;
      templatePill.title = templateChoice.startsWith(CHAT_TEMPLATE_FILE_PREFIX)
        ? "Custom chat template file (--chat-template-file)"
        : `llama.cpp chat template (--chat-template ${templateChoice})`;
      title.append(" ", templatePill);
    }
    const caps = makeCapabilityIcons(capabilitiesForServer(server), server);
    const radarSlot = document.createElement("span");
    radarSlot.className = "instance-radar-slot";
    radarSlot.append(serverRadarBadge(server));
    const kvIcon = makeKvCacheIcon(server);
    const kvSlot = document.createElement("span");
    kvSlot.className = "instance-kv-slot";
    if (kvIcon) kvSlot.append(kvIcon);
    const handle = document.createElement("button");
    handle.type = "button";
    handle.className = "server-drag-handle";
    handle.textContent = "⋮";
    handle.title = "Drag to reorder. Arrow keys also move this server.";
    handle.setAttribute("aria-label", `Reorder ${server.name}`);
    handle.draggable = settingsOpenServerId !== server.id;
    handle.disabled = settingsOpenServerId === server.id;
    handle.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
    });
    handle.addEventListener("keydown", (event) => {
      if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        event.preventDefault();
        event.stopPropagation();
        moveServer(server.id, event.key === "ArrowUp" ? -1 : 1);
      }
    });
    handle.addEventListener("dragstart", (event) => {
      if (settingsOpenServerId) {
        event.preventDefault();
        return;
      }
      event.dataTransfer.setData("text/plain", server.id);
      event.dataTransfer.effectAllowed = "move";
      block.classList.add("is-dragging");
    });
    handle.addEventListener("dragend", () => {
      document.querySelectorAll(".instance-block.is-dragging").forEach((item) => item.classList.remove("is-dragging"));
    });
    handle.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" || settingsOpenServerId) return;
      event.preventDefault();
      handle.setPointerCapture(event.pointerId);
      block.classList.add("is-dragging");
      const finish = (up) => {
        handle.releasePointerCapture(event.pointerId);
        block.classList.remove("is-dragging");
        handle.removeEventListener("pointerup", finish);
        handle.removeEventListener("pointercancel", finish);
        const target = document.elementFromPoint(up.clientX, up.clientY)?.closest?.(".instance-block");
        const toId = target?.dataset?.serverId;
        if (!toId || toId === server.id || settingsOpenServerId) return;
        const from = servers.findIndex((item) => item.id === server.id);
        const to = servers.findIndex((item) => item.id === toId);
        if (from < 0 || to < 0) return;
        pinPrimaryBeforeReorder();
        const [item] = servers.splice(from, 1);
        servers.splice(to, 0, item);
        saveServerOrder();
      };
      handle.addEventListener("pointerup", finish);
      handle.addEventListener("pointercancel", finish);
    });
    const rename = document.createElement("button");
    rename.type = "button";
    rename.className = "btn btn-ghost btn-compact";
    rename.dataset.renameServer = server.id;
    rename.textContent = "Rename";

    const rwChip = document.createElement("span");
    rwChip.className = "instance-rw-chip";
    rwChip.dataset.rwChip = "1";
    rwChip.hidden = true;
    const iconCol = document.createElement("span");
    iconCol.className = "instance-icon-col";
    iconCol.append(caps, kvSlot);
    const badgeCol = document.createElement("span");
    badgeCol.className = "instance-badge-col";
    badgeCol.append(radarSlot, rwChip);
    identity.append(dot, title);

    const actions = document.createElement("div");
    actions.className = "instance-actions";
    const pill = document.createElement("span");
    pill.className = `pill status-pill${status === "running" || status === "loading" ? ` is-${status}` : ""}`;
    pill.dataset.runtimeStatus = "1";
    if (locked) pill.textContent = "PRO · Locked";
    else if (status === "running") {
      const degraded = Array.isArray(runtime.rpc_skipped_names) && runtime.rpc_skipped_names.length;
      pill.textContent = runtime.emulated ? "Running · EMU" : serverKind(server) === "diffusion" ? "Ready" : (degraded ? "Degraded" : "Running");
      if (degraded) pill.classList.add("is-degraded");
    }
    else if (status === "loading") pill.textContent = runtime.status_text === "Reloading" ? "Reloading" : "Loading";
    else if (status === "unloaded") pill.textContent = "Unloaded (idle)";
    else if (status === "error") pill.textContent = "Error";
    else pill.textContent = "Stopped";
    const testCol = document.createElement("span");
    testCol.className = "instance-test-col";
    const statusCol = document.createElement("span");
    statusCol.className = "instance-status-col";
    statusCol.append(pill);
    if (!locked) {
      // Running cards keep Rename and Delete in settings so the row matches a stopped card.
      if (status !== "running" && status !== "loading") {
        actions.append(rename);
        if (servers.length > 1) actions.append(makeDeleteServerButton(server));
      }
      if (status === "running" || status === "loading") {
        if (status === "running") {
          const test = document.createElement("button");
          test.type = "button";
          test.className = "btn btn-accent-outline btn-compact server-test-btn";
          test.dataset.testServer = server.id;
          test.textContent = serverTestState[server.id]?.busy ? "Testing…" : "Test";
          test.disabled = Boolean(serverTestState[server.id]?.busy);
          test.title = serverKind(server) === "diffusion"
            ? "Render a tiny 256×256, 4-step test image with stable-diffusion.cpp (can take minutes on CPU)"
            : "Send a short prompt and measure latency, pp tok/s and tg tok/s";
          if (serverKind(server) === "diffusion" && serverTestState[server.id]?.busy) {
            test.textContent = `Rendering… ${Math.round((Date.now() - (serverTestState[server.id].startedAt || Date.now())) / 1000)} s`;
          }
          test.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            testServerInstance(server);
          });
          actions.append(test);
          const result = serverTestState[server.id]?.result;
          if (result) testCol.append(makeServerTestPill(result));
          const restart = document.createElement("button");
          restart.type = "button";
          restart.className = "btn btn-ghost btn-compact";
          restart.textContent = serverKind(server) === "diffusion" ? "Re-check" : "Restart";
          if (serverKind(server) === "diffusion") restart.title = "Re-check the model, VAE and text encoder files (stable-diffusion.cpp runs per request)";
          restart.addEventListener("click", (event) => {
            event.stopPropagation();
            restartServerInstance(server);
          });
          actions.append(restart);
        }
        const stop = document.createElement("button");
        stop.type = "button";
        stop.className = "btn btn-ghost";
        stop.textContent = "Stop";
        stop.addEventListener("click", (event) => {
          event.stopPropagation();
          stopServerInstance(server);
        });
        actions.append(stop);
      } else {
        const start = document.createElement("button");
        start.type = "button";
        start.className = "btn btn-accent-outline";
        start.textContent = "Start";
        start.addEventListener("click", (event) => {
          event.stopPropagation();
          startServerInstance(server);
        });
        actions.append(start);
      }
      actions.append(makeServerChevron(server));
    } else {
      const pro = document.createElement("span");
      pro.className = "pro-badge";
      pro.textContent = "PRO";
      actions.append(pro);
      if (servers.length > 1) {
        actions.append(makeDeleteServerButton(server));
      }
    }
    row.append(handle, identity, modelCol, iconCol, badgeCol, testCol, statusCol, actions);

    const block = document.createElement("div");
    block.className = "instance-block";
    block.dataset.serverId = server.id;
    const body = document.createElement("div");
    body.className = "instance-card-body";
    const load = document.createElement("div");
    load.className = "instance-load";
    load.hidden = status !== "loading";
    const track = document.createElement("div");
    track.className = "instance-load-track";
    const fill = document.createElement("div");
    fill.className = "instance-load-fill";
    const pct = Math.max(0, Math.min(100, Number(runtime.progress) || 0));
    fill.style.setProperty("--progress", `${pct}%`);
    track.append(fill);
    const loadLabel = document.createElement("span");
    loadLabel.className = "instance-load-label";
    loadLabel.textContent = runtime.status_text || (status === "loading" ? `Loading ${modelRecordFor(server)?.name || "model"}… ${pct}%` : "");
    load.append(track, loadLabel);
    const loadDetail = document.createElement("div");
    loadDetail.className = "instance-load-detail";
    load.append(loadDetail);
    renderLoadDetail(load, runtime);
    block.classList.add("has-drag-handle");
    if (locked) {
      handle.disabled = true;
      handle.draggable = false;
    }
    block.append(body);
    body.append(row, load);
    const rejoin = Array.isArray(runtime.rpc_rejoin_available) ? runtime.rpc_rejoin_available.filter((item) => item && (item.name || item.id)) : [];
    if (!locked && status === "running" && rejoin.length) {
      const banner = document.createElement("div");
      banner.className = "cluster-rejoin-banner";
      const names = rejoin.map((item) => item.name || item.id).join(", ");
      const text = document.createElement("span");
      text.textContent = `Worker back: restart to use ${names}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-accent-outline btn-compact";
      btn.textContent = "Restart to use worker";
      btn.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        restartServerInstance(server);
      });
      banner.append(text, btn);
      body.append(banner);
    } else if (!locked && status === "running" && runtime.status_text && (String(runtime.status_text).startsWith("degraded:") || String(runtime.status_text).includes("one GPU"))) {
      const note = document.createElement("div");
      note.className = "cluster-degraded-note";
      note.textContent = runtime.status_text;
      body.append(note);
    } else if (!locked && status === "error" && (runtime.status_text || runtime.error)) {
      const note = document.createElement("div");
      note.className = "cluster-degraded-note";
      note.textContent = runtime.status_text || runtime.error;
      body.append(note);
      const rollbackTo = String(runtime.error || runtime.status_text || "").match(/Roll back Strata to (\S+)/);
      if (server.engine === "strata" && rollbackTo) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-accent-outline btn-compact";
        btn.textContent = `Roll back Strata to ${rollbackTo[1].replace(/\.$/, "")}`;
        btn.addEventListener("click", async (event) => {
          event.preventDefault();
          event.stopPropagation();
          try {
            const data = await api("/api/engines/strata/rollback", { method: "POST", body: "{}" });
            showToast(`Strata rolled back to ${data.version || rollbackTo[1]}.`, "info");
            renderInstances();
          } catch (error) {
            showToast(error.message || "Could not roll back Strata.", "error");
          }
        });
        body.append(btn);
      }
    }
    if (!locked && settingsOpenServerId === server.id) {
      const drawer = document.createElement("div");
      drawer.className = "instance-settings-drawer";
      drawer.id = `server-settings-${server.id}`;
      if (runtimeFor(server.id).status === "running" || runtimeFor(server.id).status === "loading") {
        const tools = document.createElement("div");
        tools.className = "instance-settings-tools";
        const renameAgain = document.createElement("button");
        renameAgain.type = "button";
        renameAgain.className = "btn btn-ghost btn-compact";
        renameAgain.dataset.renameServer = server.id;
        renameAgain.textContent = "Rename";
        tools.append(renameAgain);
        if (servers.length > 1) tools.append(makeDeleteServerButton(server));
        drawer.append(tools);
      }
      drawer.append(renderInstancePanel(server));
      body.append(drawer);
    }

    if (!locked) {
    row.setAttribute("aria-expanded", statsPanelOpen(server.id) ? "true" : "false");
    row.setAttribute("aria-controls", `server-stats-${server.id}`);
    row.title = "Click to show or hide live stats";
    row.addEventListener("click", (event) => {
      // Header click toggles live stats. Settings stay on the chevron.
      if (isServerBarControl(event.target, row)) return;
      toggleServerStats(server.id);
    });
    row.addEventListener("keydown", (event) => {
      if (event.target !== row) return;
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        toggleServerSettings(server.id);
      }
    });
    block.addEventListener("dragover", (event) => {
      if (settingsOpenServerId) return;
      event.preventDefault();
    });
    block.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      block.classList.remove("is-dragging");
      document.querySelectorAll(".instance-block.is-dragging").forEach((item) => item.classList.remove("is-dragging"));
      if (settingsOpenServerId) return;
      const fromId = event.dataTransfer.getData("text/plain");
      if (!fromId || fromId === server.id) return;
      const from = servers.findIndex((item) => item.id === fromId);
      const to = servers.findIndex((item) => item.id === server.id);
      if (from < 0 || to < 0) return;
      pinPrimaryBeforeReorder();
      const [item] = servers.splice(from, 1);
      servers.splice(to, 0, item);
      saveServerOrder();
    });
    }

    list.append(block);
  });

  renderPresetSwitch();
  renderLogFilter();
  renderStandbyTable();
  renderLogs();
  paintAllServerLiveStats(lastServerStats);
  restoreInstanceUi(uiSnap);
  syncModelColumnWidth();
}

function syncModelColumnWidth() {
  const list = document.getElementById("instance-list");
  if (!list) return;
  let width = 0;
  list.querySelectorAll(".model-name-pill").forEach((pill) => {
    width = Math.max(width, Math.ceil(pill.scrollWidth));
  });
  list.style.setProperty("--model-col", width ? `${Math.min(width, 224)}px` : "0px");
}

function fillMmprojSelect(select, hint, server) {
  if (!select) return;
  const model = modelRecordFor(server);
  const candidates = Array.isArray(model?.mmproj_candidates) ? model.mmproj_candidates : [];
  const choice = normalizeMmprojChoice(server.mmproj);
  select.replaceChildren();
  const autoLabel = model?.mmproj ? `Auto (${String(model.mmproj).split("/").pop()})` : "Auto (none found in folder)";
  [["auto", autoLabel], ["none", "None (text only)"]].forEach(([value, label]) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    select.append(option);
  });
  candidates.forEach((path) => {
    const option = document.createElement("option");
    option.value = path;
    option.textContent = String(path).split("/").pop();
    select.append(option);
  });
  if (choice !== "auto" && choice !== "none" && !candidates.includes(choice)) {
    const orphan = document.createElement("option");
    orphan.value = choice;
    orphan.textContent = `${String(choice).split("/").pop()} (not in model folder)`;
    select.append(orphan);
  }
  select.value = choice;
  if (hint) {
    if (!model) hint.textContent = "Pick a model first; Auto pairs a matching mmproj*.gguf from its folder.";
    else if (choice === "none") hint.textContent = "Vision off — the model loads text-only.";
    else if (choice === "auto") hint.textContent = model.mmproj ? "Vision on — the paired projector is used." : "No projector in this model's folder; the model loads text-only.";
    else hint.textContent = "Vision on — this projector is used.";
  }
}

/* v1.5.5: ONE settings component for both editing an existing server and creating a new one
   (mode "create" renders the same fields for an unsaved draft), so the two can never drift. */
function renderInstancePanel(server, { mode = "edit" } = {}) {
  const creating = mode === "create";
  const panel = document.createElement("div");
  panel.className = `instance instance-panel${creating ? " is-create" : ""}`;
  panel.dataset.mode = creating ? "create" : "edit";
  panel.innerHTML = `
    <form class="settings-form ss-form" action="#" method="get" autocomplete="off">
      <fieldset class="field-full ss-section ss-model">
        <legend>Model</legend>
        <label class="field field-full server-kind-field">
          <span>Server type</span>
          <select id="instance-kind" aria-label="Server type" aria-describedby="instance-kind-hint">
            <option value="llama">LLM · llama-server</option>
            <option value="diffusion">Image · Stable Diffusion</option>
          </select>
          <small class="hint" id="instance-kind-hint"></small>
        </label>
        <div class="field-full llama-only" id="instance-engine-block">
          <label class="field field-full">
            <span>Inference engine <button type="button" class="help-tip" data-tip="llama.cpp runs GGUF models on a CPU or GPU. Strata runs supported MoE models and needs an NVIDIA GPU. QEngine runs its own checkpoints and needs an NVIDIA GPU with compute capability 8.6 or newer. Basalt runs .basalt packs and needs an NVIDIA Blackwell GPU." aria-label="About the inference engine" aria-expanded="false">?</button></span>
            <select id="instance-engine" aria-label="Inference engine">
              <option value="llama.cpp">llama.cpp (GGUF)</option>
              <option value="basalt">Basalt (NVIDIA Blackwell, .basalt models)</option>
              <option value="strata">Strata (MIT)</option>
              <option value="qengine">QEngine (MIT, sm_86+)</option>
            </select>
            <small class="hint" id="instance-engine-hint"></small>
          </label>
          <div class="btn-row field-full" id="instance-basalt-row" hidden>
            <button type="button" class="btn btn-ghost btn-compact" id="instance-basalt-install">Install Basalt</button>
            <button type="button" class="btn btn-ghost btn-compact" id="instance-engine-uninstall" hidden>Uninstall</button>
            <button type="button" class="btn btn-ghost btn-compact" id="instance-strata-build" hidden>Build Strata for this machine</button>
            <button type="button" class="btn btn-ghost btn-compact" id="instance-engine-cancel" hidden>Cancel</button>
            <small class="hint" id="instance-basalt-status" aria-live="polite"></small>
          </div>
          <pre class="moe-tune-log field-full" id="instance-engine-log" hidden></pre>
          <div class="field-full" id="instance-strata-fields" hidden>
            <label class="field"><span>VRAM reserve first GPU (MiB)</span><input type="number" id="instance-strata-vram" min="0" max="65536" value="700" /></label>
            <label class="field"><span>VRAM reserve later GPUs (MiB)</span><input type="number" id="instance-strata-vram-later" min="0" max="65536" value="700" /></label>
            <label class="check-field field-full">
              <input type="checkbox" id="instance-strata-vision" />
              <span>Vision (read images)</span>
            </label>
            <small class="hint field-full" id="instance-strata-vision-hint">Uses extra VRAM. Takes effect after a server restart.</small>
            <div class="field-full" id="instance-strata-vram-cards"></div>
            <label class="field"><span>KV type</span><select id="instance-strata-kv"><option value="fp16">fp16</option><option value="int8">int8</option><option value="fp8">fp8</option><option value="k8v4">k8v4</option><option value="q4_0">q4_0</option></select></label>
            <label class="field"><span>Layer split</span><input type="text" id="instance-strata-split" maxlength="64" placeholder="e.g. 12,12" /></label>
            <label class="field"><span>Speculative decoding</span><select id="instance-strata-spec"><option value="none">Off</option><option value="mtp">MTP</option><option value="drafting">Drafting</option></select><small class="hint" id="instance-strata-spec-hint">Some Strata packs need speculative decoding on. If a start fails with "needs --spec", turn this back on.</small></label>
            <label class="field" id="instance-strata-tp-field"><span>Tensor parallel <button type="button" class="help-tip" data-tip="Off passes --tp 1 and keeps layer split. Auto lets Strata choose. 2 forces two-GPU tensor parallel. Strata v0.2.48 can fail to start with tensor parallel on two matched GPUs: https://github.com/Niko1221/Strata/issues/12824" aria-label="About Tensor parallel" aria-expanded="false">?</button></span><select id="instance-strata-tp" aria-label="Tensor parallel"><option value="1">Off</option><option value="auto">Auto</option><option value="2">2</option></select><small class="hint" id="instance-strata-tp-hint">Default Off. On Strata v0.2.48, Auto can enable TP=2 and fail while capturing the verify window. See <a href="https://github.com/Niko1221/Strata/issues/12824" target="_blank" rel="noopener">Strata issue 12824</a>.</small></label>
            <button type="button" class="btn btn-ghost btn-compact" id="instance-strata-prepare">Prepare model</button>
            <small class="hint" id="instance-strata-prepare-status" aria-live="polite"></small>
          </div>
          <div class="field-full" id="instance-qengine-fields" hidden>
            <label class="field"><span>Max sequences</span><input type="number" id="instance-qengine-seqs" min="1" max="64" value="4" /></label>
            <label class="field"><span>KV bits</span><select id="instance-qengine-kv"><option value="8">8</option><option value="4">4</option></select></label>
            <label class="field"><span>Small-VRAM mode</span><select id="instance-qengine-small"><option value="auto">Auto</option><option value="on">On</option><option value="off">Off</option></select></label>
          </div>
        </div>
        <label class="field field-full">
          <span class="label-slot" data-label="model"></span>
          <div class="select-with-location">
            <select id="instance-model">
              <option value="">Select a .gguf model…</option>
            </select>
            <span class="location-pill model-storage-pill" hidden></span>
          </div>
        </label>
        <fieldset class="field-full diffusion-fieldset diffusion-only">
          <legend>Image generation defaults</legend>
          <div class="sd-requirements field-full" id="sd-requirements" role="status" aria-live="polite"></div>
          <label class="field">
            <span>Steps</span>
            <input type="number" id="sd-steps" min="1" max="150" step="1" inputmode="numeric" />
          </label>
          <label class="field">
            <span>CFG scale</span>
            <input type="number" id="sd-cfg" min="0" max="30" step="0.5" inputmode="decimal" />
          </label>
          <label class="field">
            <span>Width</span>
            <input type="number" id="sd-width" min="64" max="3840" step="64" inputmode="numeric" />
          </label>
          <label class="field">
            <span>Height</span>
            <input type="number" id="sd-height" min="64" max="3840" step="64" inputmode="numeric" />
          </label>
          <label class="field">
            <span>Sampler</span>
            <select id="sd-sampler" aria-label="Sampling method">
              <option value="">Model default</option>
              ${SD_SAMPLERS.map((name) => `<option value="${name}">${name}</option>`).join("")}
            </select>
          </label>
          <label class="field">
            <span>Seed</span>
            <input type="number" id="sd-seed" min="-1" step="1" inputmode="numeric" placeholder="-1 = random" />
          </label>
          <label class="field field-full">
            <span>Negative prompt</span>
            <input type="text" id="sd-negative" maxlength="2000" placeholder="blurry, low quality" />
          </label>
          <label class="field">
            <span>CLIP skip</span>
            <input type="number" id="sd-clip-skip" min="0" max="12" step="1" inputmode="numeric" placeholder="0 = model default" title="0 = model default. Pony and most anime SDXL models want 2." />
          </label>
          <label class="field field-full">
            <span>LoRA folder <code>--lora-model-dir</code></span>
            <input type="text" id="sd-lora-dir" maxlength="4096" placeholder="Empty = the loras folder inside your models folder" />
          </label>
          <label class="field field-full">
            <span>Weights type</span>
            <select id="sd-model-mode" aria-label="Weights type">
              <option value="auto">Auto (split weights when text encoders are set)</option>
              <option value="full">Full checkpoint (-m)</option>
              <option value="diffusion">Diffusion weights only (--diffusion-model)</option>
            </select>
          </label>
          ${SD_COMPANIONS.map(([key, , label, flag]) => `
          <label class="field field-full">
            <span>${label} <code>${flag}</code></span>
            <select data-sd-companion="${key}" id="sd-${key.slice(2).toLowerCase()}" aria-label="${label}"></select>
          </label>`).join("")}
          <small class="hint field-full">These defaults apply when an image request leaves them out. stable-diffusion.cpp runs once per request, so Start checks the files and marks this server Ready for <code>/v1/images/generations</code>.</small>
        </fieldset>
        <label class="field field-full" id="instance-mmproj-field">
          <span class="label-slot" data-label="mmproj"></span>
          <select id="instance-mmproj" aria-label="Vision projector (mmproj)"></select>
          <small class="hint" id="instance-mmproj-hint">Auto pairs a matching mmproj*.gguf from the model's folder.</small>
        </label>
        <div class="field field-full preset-field">
          <span>Model Preset</span>
          <div class="preset-chips" role="group" aria-label="Built-in model presets">
            <button type="button" class="chip preset-chip" data-preset="coding" aria-pressed="false">Coding</button>
            <button type="button" class="chip preset-chip" data-preset="creative" aria-pressed="false">Creative</button>
            <button type="button" class="chip preset-chip" data-preset="low-vram" aria-pressed="false">Low VRAM / Fast</button>
            <span class="custom-preset-chips" id="custom-preset-chips"></span>
            <button type="button" class="chip preset-chip preset-chip--save" id="preset-save-btn" title="Save the current settings as a custom preset">+ Save as preset</button>
          </div>
          <small class="hint" id="instance-preset-hint">One click sets temperature and context; saved on this host.</small>
        </div>
      </fieldset>
      <fieldset class="field-full ss-section ss-perf">
        <legend>Performance &amp; GPU</legend>
        <label class="field field-full field-slider">
          <span class="slider-label">
            <span class="label-slot" data-label="layers"></span>
            <output id="layers-readout" for="gpu-layers">33</output>
          </span>
          <input type="range" id="gpu-layers" min="0" max="99" step="1" data-slider="layers" data-readout="layers-readout" />
        </label>
        <label class="field field-full">
          <span>CPU Threads</span>
          <input type="number" id="instance-threads" min="0" max="256" step="1" />
          <small class="hint">0 = auto (host cores, capped at 8)</small>
        </label>
        <label class="field field-full llama-only">
          <span>Ubatch size <button type="button" class="help-tip" data-tip="Micro-batch size. Passes -ub N (--ubatch-size)." aria-label="About Ubatch size" aria-expanded="false">?</button></span>
          <input type="number" id="instance-ubatch" min="0" max="65536" step="1" inputmode="numeric" placeholder="default" />
          <small class="hint">Blank or 0 = llama default (512). Applies on the next start.</small>
        </label>
        <label class="field field-full" id="instance-gpu-field">
          <span class="label-slot" data-label="gpu"></span> <span class="pro-badge" id="instance-gpu-pro-badge" hidden>PRO</span>
          <span class="select-with-badge">
            <select id="instance-gpu" aria-label="GPU assignment"></select>
          </span>
        </label>
        <label class="field" id="instance-main-gpu-field">
          <span>Main GPU <span class="pro-badge" data-pro-only hidden>PRO</span></span>
          <input type="number" id="instance-main-gpu" min="-1" max="63" step="1" aria-label="Main GPU index (-1 = auto)" />
        </label>
        <label class="field" id="instance-tensor-split-field">
          <span>Tensor split <span class="pro-badge" data-pro-only hidden>PRO</span></span>
          <input type="text" id="instance-tensor-split" maxlength="128" placeholder="e.g. 3,1" aria-label="Tensor split ratios" />
        </label>
        <small class="hint field-full multi-gpu-hint">Main GPU picks which card holds the shared parts of the model. Tensor split (e.g. 3,1) spreads layers across the pinned GPUs. <button type="button" class="help-tip" data-tip="Main GPU sets --main-gpu. Tensor split uses --tensor-split and CUDA_VISIBLE_DEVICES." aria-label="About multi-GPU settings" aria-expanded="false">?</button></small>
      </fieldset>
      ${clusterFieldset()}
      <fieldset class="field-full ss-section ss-context llama-only">
        <legend>Context &amp; chat defaults</legend>
        <label class="field field-full field-slider context-field">
          <span class="slider-label">
            <span class="context-label-wrap"><span class="label-slot" data-label="context"></span><span class="pill ctx-max-pill" id="ctx-max-pill" hidden></span></span>
            <output id="context-readout" for="context-length">4,096</output>
          </span>
          <input type="range" id="context-length" min="256" max="32768" step="1" data-slider="context" data-readout="context-readout" />
          <label class="field context-exact">
            <span>Exact context</span>
            <input type="number" id="context-exact" min="256" max="1048576" step="1" inputmode="numeric" aria-label="Exact context size" />
          </label>
          <small class="hint" id="ctx-kv-estimate"></small>
          <small class="hint ctx-warning" id="ctx-warning" role="status" hidden></small>
        </label>
        <label class="field field-full field-slider">
          <span class="slider-label">
            <span class="label-slot" data-label="temperature"></span>
            <output id="temp-readout" for="temperature">0.70</output>
          </span>
          <input type="range" id="temperature" min="0" max="2" step="0.05" data-slider="temp" data-readout="temp-readout" />
        </label>
        <label class="check-field field-full thinking-toggle">
          <input type="checkbox" id="instance-thinking" />
          <span>Thinking / Reasoning</span>
        </label>
        <p class="hint thinking-hint">On allows thinking. Set a token budget below, or leave it unlimited. Off turns thinking off (Qwen 3, Gemma 4, R1-style). Applies on next start. Template thinking (Advanced → Chat template) tells the chat template whether to think. <button type="button" class="help-tip" data-tip="Off passes --reasoning-budget 0. On with a budget passes --reasoning-budget N. Unlimited omits the flag." aria-label="About Thinking / Reasoning" aria-expanded="false">?</button></p>
        <div class="second-slot-block field-full" id="instance-second-slot-block">
          <label class="check-field field-full">
            <input type="checkbox" id="instance-second-slot" />
            <span>Enable second slot</span>
          </label>
          <label class="field field-full field-slider">
            <span class="slider-label">
              <span>Second slot size</span>
              <output id="second-slot-readout" for="instance-second-slot-size">2,048</output>
            </span>
            <input type="range" id="instance-second-slot-size" min="1024" max="6144" step="256" value="2048" aria-label="Second slot size" />
          </label>
          <p class="hint" id="instance-second-slot-split">30K for chats, 2K for second slot</p>
          <p class="hint">A small reserved slot that plugins can use for quick replies. Normal chats never use it. Needs a server restart.</p>
          <p class="hint ctx-warning" id="instance-second-slot-warning" role="status" hidden></p>
        </div>
        <div class="thinking-budget field-full" id="thinking-budget" hidden>
          <div class="thinking-budget-head">
            <span class="thinking-budget-title">Thinking budget</span>
            <label class="check-field thinking-budget-unlimited">
              <input type="checkbox" id="instance-thinking-unlimited" />
              <span>Unlimited</span>
            </label>
          </div>
          <div class="field field-slider">
            <span class="slider-label">
              <span>Tokens</span>
              <output id="thinking-budget-readout" for="thinking-budget-range">Unlimited</output>
            </span>
            <input type="range" id="thinking-budget-range" min="256" max="16384" step="256" value="4096" aria-label="Thinking budget slider" />
          </div>
          <label class="field thinking-budget-exact">
            <span>Custom tokens</span>
            <input type="number" id="thinking-budget-exact" min="1" max="131072" step="1" inputmode="numeric" placeholder="Unlimited" aria-label="Custom thinking budget in tokens" />
          </label>
          <p class="hint">Unlimited omits <code>--reasoning-budget</code>. A number passes <code>--reasoning-budget N</code>. The slider steps by 256 tokens from 256 to 16,384; the box accepts 1 to 131,072. Applies on next start.</p>
        </div>
      </fieldset>
      <fieldset class="field-full ss-section ss-network llama-only">
        <legend>Network</legend>
        <label class="field field-full">
          <span class="label-slot" data-label="port"></span>
          <input type="number" id="instance-port" min="1" max="65535" />
        </label>
          <label class="check-field field-full">
            <input type="checkbox" id="instance-lan-bind" />
            <span>LAN Bind (0.0.0.0)</span>
          </label>
          <p class="hint lan-bind-hint">Off = 127.0.0.1 only. Turn on for direct LAN access to this port; the shared /v1 endpoint via Anvil-LLM already works over your LAN. Applies on next start.</p>
      </fieldset>
    </form>
    <details class="drawer ss-advanced">
      <summary>Advanced</summary>
      <div class="drawer-body ss-advanced-body">
        <details class="field-full ss-sub ss-sub-rope llama-only">
          <summary>Long context &amp; parallel slots</summary>
          <div class="ss-sub-body">
            <fieldset class="field-full ctx-rope-fieldset">
              <legend>Context, RoPE &amp; Parallel Slots</legend>
              <label class="field field-full">
                <span>Parallel Slots <button type="button" class="help-tip" data-tip="Passes --parallel N." aria-label="About Parallel Slots" aria-expanded="false">?</button></span>
                <input type="number" id="instance-parallel" min="0" max="64" step="1" inputmode="numeric" aria-describedby="instance-parallel-hint" />
              </label>
              <small class="hint field-full" id="instance-parallel-hint">0 = llama-server default. The context is shared between slots.</small>
              <label class="field">
                <span>RoPE scaling</span>
                <select id="instance-rope-scaling" aria-label="RoPE scaling type">
                  <option value="">Model default</option>
                  <option value="none">None</option>
                  <option value="linear">Linear</option>
                  <option value="yarn">YaRN</option>
                </select>
              </label>
              <label class="field">
                <span>RoPE scale factor</span>
                <input type="number" id="instance-rope-scale" min="0" max="64" step="0.25" inputmode="decimal" placeholder="e.g. 4" />
              </label>
              <label class="field">
                <span>YaRN original context</span>
                <input type="number" id="instance-yarn-orig-ctx" min="0" max="1048576" step="256" inputmode="numeric" placeholder="from model" />
              </label>
              <label class="field">
                <span>RoPE freq base</span>
                <input type="number" id="instance-rope-freq-base" min="0" step="1" inputmode="decimal" placeholder="model default" />
              </label>
              <small class="hint field-full" id="instance-rope-hint">YaRN extends a model past its trained context; picking it fills these in from the GGUF metadata. <button type="button" class="help-tip" data-tip="YaRN passes --rope-scaling yarn --rope-scale --yarn-orig-ctx." aria-label="About RoPE and YaRN" aria-expanded="false">?</button></small>
            </fieldset>
          </div>
        </details>
        <details class="field-full ss-sub ss-sub-gpu llama-only">
          <summary>GPU tuning</summary>
          <div class="ss-sub-body">
            <label class="field field-full" id="instance-flash-attn-field">
              <span>Flash Attention <button type="button" class="help-tip" data-tip="On or Off is mapped to -fa / --flash-attn in the form your llama.cpp build supports." aria-label="About Flash Attention" aria-expanded="false">?</button></span>
              <select id="instance-flash-attn" aria-label="Flash Attention">
                <option value="auto">Auto (llama.cpp default)</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </select>
              <small class="hint">Auto leaves the llama.cpp default unchanged. Applies on next start.</small>
            </label>
            <label class="check-field field-full">
              <input type="checkbox" id="instance-power-enabled" />
              <span>Enable Custom Power Limit</span>
            </label>
            <p class="hint" id="instance-power-hint">Using card stock default</p>
            <label class="field field-full" id="instance-power-wrap">
              <span class="label-slot" data-label="power"></span>
              <div class="input-suffix">
                <input type="number" id="instance-power" min="0" step="1" />
                <span>W</span>
              </div>
            </label>
            <fieldset class="field-full moe-fieldset" id="instance-moe-fieldset" hidden>
              <legend>MoE options <span class="pill moe-pill" title="Mixture of Experts model">[M] MoE</span></legend>
              <label class="check-field field-full" data-moe-flag="cpu_moe">
                <input type="checkbox" id="instance-cpu-moe" />
                <span>Keep all experts in RAM <button type="button" class="help-tip" data-tip="Passes --cpu-moe." aria-label="About Keep all experts in RAM" aria-expanded="false">?</button></span>
              </label>
              <label class="field" data-moe-flag="n_cpu_moe">
                <span>Experts in RAM, first N layers <button type="button" class="help-tip" data-tip="Passes --n-cpu-moe N." aria-label="About Experts in RAM" aria-expanded="false">?</button></span>
                <input type="number" id="instance-n-cpu-moe" min="0" max="4096" step="1" inputmode="numeric" placeholder="0 = off" />
              </label>
              <label class="field" data-moe-flag="moe_cache_mib">
                <span>GPU expert cache (MiB) <button type="button" class="help-tip" data-tip="Passes --moe-cache-mib." aria-label="About GPU expert cache" aria-expanded="false">?</button></span>
                <input type="number" id="instance-moe-cache-mib" min="0" max="1048576" step="256" inputmode="numeric" placeholder="0 = off" />
              </label>
              <label class="field" data-moe-flag="moe_cache_cpu_share">
                <span>CPU share of cache misses <button type="button" class="help-tip" data-tip="Passes --moe-cache-cpu-share." aria-label="About CPU share of cache misses" aria-expanded="false">?</button></span>
                <input type="number" id="instance-moe-cache-share" min="0" max="1" step="0.05" inputmode="decimal" placeholder="default (0)" />
              </label>
              <small class="hint field-full" id="instance-moe-hint">Keeps the big expert weights in system RAM so the rest fits on the GPU; the cache keeps the most used experts in VRAM. Applies on next start.</small>
              <div class="btn-row field-full moe-tune-row">
                <button type="button" class="btn btn-ghost btn-compact" id="moe-tune-btn">Tune MoE cache</button>
                <button type="button" class="btn btn-ghost btn-compact" id="moe-tune-cancel" hidden>Cancel</button>
                <button type="button" class="btn btn-accent btn-compact" id="moe-tune-apply" hidden>Apply recommended</button>
              </div>
              <small class="hint field-full" id="moe-tune-status" aria-live="polite"></small>
              <pre class="moe-tune-log field-full" id="moe-tune-log" hidden></pre>
          </div>
        </details>
        <details class="field-full ss-sub ss-sub-speed llama-only" id="instance-speed-section">
          <summary>Speed</summary>
          <div class="ss-sub-body">
            <label class="field field-full">
              <span>Op offload <button type="button" class="help-tip" data-tip="Auto passes --no-op-offload when the model is split over cluster (RPC) workers and some weights stay on the CPU, which stops prompt processing from shipping weights over the network. On keeps the llama.cpp default; Off always passes --no-op-offload." aria-label="About op offload" aria-expanded="false">?</button></span>
              <select id="instance-op-offload" aria-label="Op offload">
                <option value="auto">Auto (off for partial offload over RPC)</option>
                <option value="on">On (llama.cpp default)</option>
                <option value="off">Off (--no-op-offload)</option>
              </select>
            </label>
            <label class="field field-full">
              <span>Tensor overrides (-ot) <button type="button" class="help-tip" data-tip="Passes -ot / --override-tensor PATTERN=BUFFER, e.g. exps=CPU to keep MoE expert tensors in RAM. Comma separated, no spaces." aria-label="About tensor overrides" aria-expanded="false">?</button></span>
              <input type="text" id="instance-override-tensor" maxlength="512" spellcheck="false" autocomplete="off" placeholder="none" />
            </label>
            <label class="check-field field-full">
              <input type="checkbox" id="instance-ngram" />
              <span>N-gram lookup decoding <button type="button" class="help-tip" data-tip="Passes --spec-type ngram-cache with a per-server lookup cache (-lcd). Speeds up replies that repeat earlier text (code, documents). Needs a recent llama.cpp core." aria-label="About n-gram lookup" aria-expanded="false">?</button></span>
            </label>
            <label class="field field-full" id="instance-ngram-dir-field">
              <span>Lookup cache folder</span>
              <input type="text" id="instance-ngram-dir" maxlength="4096" spellcheck="false" autocomplete="off" placeholder="default: data folder / ngram-cache" />
            </label>
            <label class="check-field field-full">
              <input type="checkbox" id="instance-ctk" />
              <span>Quantise K cache (q8_0)</span>
            </label>
            <label class="check-field field-full">
              <input type="checkbox" id="instance-ctv" />
              <span>Quantise V cache (q8_0)</span>
            </label>
            <small class="hint field-full" id="instance-ctv-hint">V quantisation needs flash attention. It is turned on automatically unless Extra flags already set it.</small>
            <label class="field field-full">
              <span>Speculative decoding</span>
              <select id="instance-spec-type" aria-label="Speculative decoding type">
                <option value="none">None</option>
                <option value="draft-mtp">draft-mtp</option>
                <option value="draft-simple">draft-simple</option>
                <option value="ngram-simple">ngram-simple</option>
                <option value="ngram-cache">ngram-cache</option>
              </select>
            </label>
            <label class="field field-full">
              <span>Draft model</span>
              <select id="instance-spec-draft" aria-label="Draft model"><option value="">Auto (mtp sidecar)</option></select>
            </label>
            <label class="field">
              <span>Draft tokens (n-max)</span>
              <input type="number" id="instance-spec-n" min="1" max="16" step="1" value="3" />
            </label>
            <label class="field">
              <span>Draft GPU layers</span>
              <input type="number" id="instance-spec-layers" min="0" max="999" step="1" value="0" />
            </label>
            <label class="field field-full">
              <span>Cache reuse (0 = off)</span>
              <input type="number" id="instance-cache-reuse" min="0" max="1048576" step="64" value="0" />
            </label>
            <label class="field">
              <span>llama.cpp device</span>
              <select id="instance-llama-device" aria-label="llama.cpp CPU, GPU or test build">
                <option value="auto">Auto</option>
                <option value="gpu">GPU build</option>
                <option value="cpu">CPU build</option>
              </select>
            </label>
            <label class="field">
              <span>Idle unload (minutes, 0 = off)</span>
              <input type="number" id="instance-idle" min="0" max="10080" step="1" value="0" />
            </label>
            <div class="btn-row field-full">
              <button type="button" class="btn btn-ghost btn-compact" id="instance-autotune">Auto-tune</button>
              <small class="hint" id="instance-autotune-status" aria-live="polite"></small>
            </div>
            <small class="hint field-full" id="instance-speed-hint">Applies on next start. Flags already in Extra flags are not duplicated.</small>
          </div>
        </details>
        <details class="field-full ss-sub ss-sub-template llama-only">
          <summary>Chat template</summary>
          <div class="ss-sub-body">
            <fieldset class="field-full chat-template-fieldset" id="instance-chat-template-fieldset">
              <legend>Chat template</legend>
              <label class="field field-full">
                <span>Template</span>
                <select id="instance-chat-template" aria-label="Chat template" aria-describedby="instance-chat-template-hint">
                  <option value="builtin">Built-in (from model)</option>
                </select>
                <small class="hint" id="instance-chat-template-hint">Built-in uses the template stored in the GGUF (llama.cpp's default). Applies on next start. <button type="button" class="help-tip" data-tip="A named template passes --chat-template NAME. Custom file uses --chat-template-file." aria-label="About Chat template" aria-expanded="false">?</button></small>
              </label>
              <div class="chat-template-file field-full" id="instance-chat-template-file" hidden>
                <label class="field field-full">
                  <span>Uploaded template file</span>
                  <select id="instance-chat-template-file-select" aria-label="Uploaded chat template file"></select>
                </label>
                <div class="btn-row field-full chat-template-actions">
                  <label class="btn btn-ghost btn-compact chat-template-upload-btn">
                    <span>Upload .jinja / .txt</span>
                    <input type="file" id="instance-chat-template-upload" accept=".jinja,.jinja2,.txt,text/plain" class="visually-hidden" />
                  </label>
                  <button type="button" class="btn btn-ghost btn-compact" id="instance-chat-template-delete">Delete file</button>
                </div>
                <small class="hint field-full" id="instance-chat-template-file-hint" aria-live="polite">Custom files are saved on this host in its data folder (chat-templates).</small>
              </div>
              <label class="field field-full">
                <span>Template thinking <button type="button" class="help-tip" data-tip="Auto passes no flag. On / Off pass --chat-template-kwargs '{&quot;enable_thinking&quot;:true|false}' to the template. The Thinking / Reasoning checkbox (Context & chat defaults) controls --reasoning-budget 0." aria-label="About Template thinking" aria-expanded="false">?</button></span>
                <select id="instance-chat-template-thinking" aria-label="Template thinking" aria-describedby="instance-chat-template-thinking-hint">
                  <option value="auto">Auto (model / template default)</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
                <small class="hint" id="instance-chat-template-thinking-hint">Auto uses the model / template default. On / Off asks the template to turn thinking on or off. The Thinking / Reasoning checkbox in Context &amp; chat defaults above still controls whether thinking is allowed. Applies on next start.</small>
              </label>
              <small class="hint field-full chat-template-override" id="instance-chat-template-override" hidden></small>
            </fieldset>
          </div>
        </details>
        <details class="field-full ss-sub ss-sub-failover llama-only">
          <summary>Failover &amp; standby</summary>
          <div class="ss-sub-body">
          <label class="check-field field-full failover-toggle">
            <input type="checkbox" id="instance-failover" />
            <span>Auto-failover if this server fails <span class="pro-badge" data-pro-only hidden>PRO</span></span>
          </label>
          <label class="field field-full" id="instance-fallback-field">
            <span>Fail over to</span>
            <select id="instance-fallback" aria-label="Failover target"></select>
          </label>
            <label class="check-field field-full">
              <input type="checkbox" id="instance-standby" />
              <span>Enable Standby Model</span>
            </label>
            <label class="field field-full" id="instance-standby-wrap">
              <span>Standby Model</span>
              <div class="select-with-location">
                <select id="instance-standby-model"></select>
                <span class="location-pill model-storage-pill" hidden></span>
              </div>
            </label>
          </div>
        </details>
        <details class="field-full ss-sub ss-sub-flags">
          <summary>Extra flags</summary>
          <div class="ss-sub-body">
            <label class="field field-full">
              <span class="label-slot" data-label="flags"></span>
              <input type="text" id="instance-flags" placeholder="--no-mmap" />
            </label>
          </div>
        </details>
          <p class="hint">Server settings are saved on this host and shared with every device.</p>
      </div>
    </details>
    <div class="output-log"${creating ? " hidden" : ""}>
      <div class="output-log-head">Output Log</div>
      <pre class="console" id="instance-console"></pre>
    </div>
  `;

  const labelMap = {
    model: "Model",
    port: "Port",
    context: "Context Length",
    layers: "GPU Layers",
    temperature: "Temperature",
    power: "GPU Power Limit",
    flags: "Extra llama-server flags",
    gpu: "GPU Assignment",
    mmproj: "Vision Projector (mmproj)",
  };
  panel.querySelectorAll(".label-slot").forEach((slot) => {
    const key = slot.dataset.label;
    slot.replaceWith(labelled(labelMap[key], key));
  });
  applyServerKindLayout(panel, server, { creating });

  const port = panel.querySelector("#instance-port");
  const context = panel.querySelector("#context-length");
  const layers = panel.querySelector("#gpu-layers");
  const temp = panel.querySelector("#temperature");
  const power = panel.querySelector("#instance-power");
  const powerEnabled = panel.querySelector("#instance-power-enabled");
  const powerWrap = panel.querySelector("#instance-power-wrap");
  const powerHint = panel.querySelector("#instance-power-hint");
  const flags = panel.querySelector("#instance-flags");
  const threads = panel.querySelector("#instance-threads");
  const ubatch = panel.querySelector("#instance-ubatch");
  const standby = panel.querySelector("#instance-standby");
  const standbyWrap = panel.querySelector("#instance-standby-wrap");
  const standbyModel = panel.querySelector("#instance-standby-model");
  const consoleBox = panel.querySelector("#instance-console");
  const lanBind = panel.querySelector("#instance-lan-bind");
  if (lanBind) {
    lanBind.checked = Boolean(server.lanBind);
    lanBind.addEventListener("change", () => {
      server.lanBind = Boolean(lanBind.checked);
      persistServers();
      const status = runtimeFor(server.id).status;
      if (status === "running" || status === "loading") {
        showToast(`Restart ${server.name} to apply LAN Bind.`, "info", "", { notify: false });
      }
    });
  }

  const mmprojSelect = panel.querySelector("#instance-mmproj");
  const mmprojHint = panel.querySelector("#instance-mmproj-hint");
  const syncMmproj = () => fillMmprojSelect(mmprojSelect, mmprojHint, server);
  syncMmproj();
  mmprojSelect?.addEventListener("change", () => {
    server.mmproj = normalizeMmprojChoice(mmprojSelect.value);
    persistServers();
    syncMmproj();
    const status = runtimeFor(server.id).status;
    if (status === "running" || status === "loading") {
      showToast(`Restart ${server.name} to apply the vision projector.`, "info", "", { notify: false });
    }
  });
  const thinking = panel.querySelector("#instance-thinking");
  // v1.5.3a: Thinking / Reasoning only applies to models that advertise it; otherwise the
  // checkbox is disabled with a hint (the Thinking icon stays hidden for those models).
  const thinkingHint = panel.querySelector(".thinking-hint");
  const thinkingDefaultHint = thinkingHint ? thinkingHint.innerHTML : "";
  const syncThinkingBudget = bindThinkingBudget(panel, server, { creating });
  const syncThinkingLocal = () => {
    if (thinking) {
      const supported = !server.model || modelSupportsThinking(server);
      thinking.disabled = !supported;
      thinking.checked = supported ? server.thinking !== false : false;
      thinking.closest(".thinking-toggle")?.classList.toggle("is-unsupported", !supported);
      thinking.closest(".thinking-toggle")?.setAttribute("title", supported ? "" : "Not supported by this model");
      if (thinkingHint) {
        thinkingHint.classList.toggle("is-unsupported", !supported);
        if (supported) thinkingHint.innerHTML = thinkingDefaultHint;
        else thinkingHint.textContent = "Not supported by this model: it doesn't advertise thinking/reasoning tags, so the Thinking icon stays hidden.";
      }
    }
    syncThinkingBudget();
  };
  if (!creating) syncThinkingSupport = syncThinkingLocal;
  if (thinking) {
    syncThinkingLocal();
    thinking.addEventListener("change", () => {
      server.thinking = Boolean(thinking.checked);
      server.enabledCapabilities = { ...enabledCapabilitiesFor(server), Thinking: server.thinking };
      persistServers();
      refreshServerRowCapabilities(server.id);
      syncThinkingBudget();
      panel.querySelector("#instance-chat-template-thinking")?.dispatchEvent(new Event("refresh-note"));
      const status = runtimeFor(server.id).status;
      if (status === "running" || status === "loading") {
        showToast(`Restart ${server.name} to apply Thinking ${server.thinking ? "on" : "off"}.`, "info", "", { notify: false });
      }
    });
  } else {
    syncThinkingBudget();
  }
  renderCustomPresetChips(panel, server);
  if (!customPresets.length) loadCustomPresets().then(() => renderCustomPresetChips(panel, server)).catch(() => {});
  panel.querySelector("#preset-save-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    saveServerAsPreset(server, panel);
  });
  bindMultiGpuFields(panel, server);
  panel.querySelectorAll("[data-preset]").forEach((chip) => {
    const active = chip.dataset.preset === server.preset;
    chip.classList.toggle("is-active", active);
    chip.setAttribute("aria-pressed", active ? "true" : "false");
    chip.title = MODEL_PRESETS[chip.dataset.preset]?.hint || "";
    chip.addEventListener("click", (event) => {
      event.preventDefault();
      if (applyModelPreset(server, chip.dataset.preset, panel)) {
        showToast(`${MODEL_PRESETS[chip.dataset.preset].label} preset applied`, "success", "", { notify: false });
      }
    });
  });

  port.value = String(server.port);
  context.value = String(server.context);
  layers.value = String(server.layers);
  temp.value = String(server.temperature);
  if (powerEnabled) powerEnabled.checked = Boolean(server.powerLimitEnabled);
  power.value = String(server.powerLimitEnabled && server.powerLimit > 0 ? server.powerLimit : stockPowerWatts());
  syncPowerLimitControls(powerEnabled, powerWrap, power, powerHint, server);
  flags.value = server.extraFlags;
  if (threads) threads.value = String(server.threads || 0);
  if (ubatch) ubatch.value = server.ubatchSize ? String(server.ubatchSize) : "";
  standby.checked = server.standbyEnabled && featureAllowed("standby_models");
  standby.disabled = !featureAllowed("standby_models");
  standbyWrap.hidden = !standby.checked;
  if (!featureAllowed("standby_models")) {
    const gate = document.createElement("span");
    gate.className = "pro-badge";
    gate.textContent = "PRO";
    standby.closest(".check-field")?.append(" ", gate);
  }
  const modelSelect = panel.querySelector("#instance-model");
  const gpuSelect = panel.querySelector("#instance-gpu");
  const gpuBadge = panel.querySelector("#instance-gpu-pro-badge");
  fillModelSelect(modelSelect, server.model, undefined, { kind: serverKind(server) });
  fillStandbySelect(standbyModel, server.standbyModel);
  const syncDiffusion = bindDiffusionControls(panel, server);
  fillGpuAssignmentSelect(gpuSelect, featureAllowed("multi_gpu") ? server.gpuAssignment : String(primaryGpuIndex()));
  if (gpuSelect) {
    gpuSelect.disabled = !featureAllowed("multi_gpu");
    if (!featureAllowed("multi_gpu")) gpuSelect.value = "0";
  }
  if (gpuBadge) gpuBadge.hidden = featureAllowed("multi_gpu");
  panel.querySelector("#instance-gpu-field")?.classList.toggle("is-locked", !featureAllowed("multi_gpu"));
  modelSelect?.addEventListener("change", () => {
    server.model = modelSelect.value;
    if (server.mmproj && server.mmproj !== "auto" && server.mmproj !== "none") server.mmproj = "auto";
    persistServers();
    refreshServerRowCapabilities(server.id);
    syncMmproj();
    syncThinkingLocal();
    syncContextControls();
    if (serverKind(server) === "diffusion") {
      const record = modelRecordFor(server);
      noteClearedCompanions(server, record, resetIncompatibleCompanions(server, record));
      autoFillCompanions(server, record);
      persistServers();
      syncDiffusion();
    }
  });
  gpuSelect?.addEventListener("change", () => {
    if (!featureAllowed("multi_gpu")) {
      gpuSelect.value = "0";
      return;
    }
    server.gpuAssignment = normalizeGpuAssignment(gpuSelect.value);
    persistServers();
  });
  consoleBox.textContent = `—  ${serverLabel(server)} selected
—  ready`;

  panel.querySelector(".settings-form").addEventListener("submit", (event) => event.preventDefault());

  port.addEventListener("change", () => {
    const next = Number(port.value);
    if (!Number.isFinite(next) || next < 1 || next > 65535) {
      port.value = String(server.port);
      return;
    }
    if (servers.some((other) => other.id !== server.id && Number(other.port) === next)) {
      showToast(`Port ${next} is already used by another server.`);
      port.value = String(server.port);
      return;
    }
    server.port = next;
    persistServers();
    if (!creating) renderInstances();
  });

  powerEnabled?.addEventListener("change", () => {
    server.powerLimitEnabled = Boolean(powerEnabled.checked);
    if (server.powerLimitEnabled && !(Number(server.powerLimit) > 0)) {
      server.powerLimit = stockPowerWatts();
    }
    if (power) power.value = String(server.powerLimit || stockPowerWatts());
    syncPowerLimitControls(powerEnabled, powerWrap, power, powerHint, server);
    persistServers();
  });
  power.addEventListener("change", () => {
    server.powerLimit = Number(power.value) || stockPowerWatts();
    persistServers();
  });
  flags.addEventListener("input", () => {
    server.extraFlags = flags.value;
    persistServers();
  });
  const flashAttn = panel.querySelector("#instance-flash-attn");
  if (flashAttn) {
    flashAttn.value = normalizeFlashAttn(server.flashAttn);
    flashAttn.addEventListener("change", () => {
      server.flashAttn = normalizeFlashAttn(flashAttn.value);
      flashAttn.value = server.flashAttn;
      persistServers();
      const status = runtimeFor(server.id).status;
      if (status === "running" || status === "loading") {
        showToast(`Restart ${server.name} to apply Flash Attention ${server.flashAttn}.`, "info", "", { notify: false });
      }
    });
  }
  bindChatTemplateFields(panel, server, creating);
  bindSpeedControls(panel, server);
  bindLaunchExtras(panel, server, { creating });
  ubatch?.addEventListener("change", () => {
    server.ubatchSize = Math.max(0, Math.min(65536, Math.round(Number(ubatch.value) || 0)));
    ubatch.value = server.ubatchSize ? String(server.ubatchSize) : "";
    persistServers();
  });
  threads?.addEventListener("change", () => {
    server.threads = Math.max(0, Math.min(256, Math.round(Number(threads.value) || 0)));
    threads.value = String(server.threads);
    persistServers();
  });
  standby.addEventListener("change", () => {
    server.standbyEnabled = standby.checked;
    if (!standby.checked) server.standbyModel = "";
    if (standbyWrap) standbyWrap.hidden = !standby.checked;
    persistServers();
    if (!creating) renderInstances();
  });
  standbyModel.addEventListener("change", () => {
    server.standbyModel = standbyModel.value;
    persistServers();
    renderStandbyTable();
  });

  bindContextControls(panel, server, { creating });
  bindSecondSlotControls(panel, server, { creating });
  bindMoeControls(panel, server, { creating });
  bindClusterControls(panel, server, {
    save: () => {
      persistServers();
      if (!creating) {
        const state = runtimeFor(server.id).status;
        if (state === "running" || state === "loading") showToast(`Restart ${server.name} to apply cluster workers.`, "info", "", { notify: false });
      }
    },
  });
  bindSliders(panel, server);
  syncContextControls();
  return panel;

  function syncContextControls() {
    panel.dispatchEvent(new CustomEvent("anvil:context-sync"));
  }
}

/* ---- v1.5.5: context cap from GGUF metadata, RoPE / YaRN, Parallel Slots, KV-cache warning ---- */
const CTX_ABSOLUTE_MAX = 1048576;
const CTX_UNKNOWN_MAX = 32768;
const ROPE_TYPES = new Set(["", "none", "linear", "yarn"]);

function nativeContextFor(model) {
  return Math.max(0, Number(model?.context_length) || 0);
}

/* Max usable context: the model's trained context, or (with linear / YaRN) orig × scale. */
function contextLimitFor(model, server) {
  const native = nativeContextFor(model);
  const scaling = String(server?.ropeScaling || "");
  const scale = Number(server?.ropeScale) || 0;
  const orig = Number(server?.yarnOrigCtx) || Number(model?.context_meta?.rope_original_context) || native;
  let max = native || CTX_UNKNOWN_MAX;
  let scaled = false;
  if ((scaling === "linear" || scaling === "yarn") && scale > 1 && orig > 0) {
    max = Math.round(orig * scale);
    scaled = true;
  }
  return { native, max: Math.max(2048, Math.min(CTX_ABSOLUTE_MAX, max)), scaled, known: native > 0 };
}

function formatTokens(value) {
  return Math.round(Number(value) || 0).toLocaleString("en-GB");
}

function clampSecondSlotSize(value) {
  const n = Math.round(Number(value));
  const raw = Number.isFinite(n) ? n : 2048;
  const stepped = 1024 + Math.round((raw - 1024) / 256) * 256;
  return Math.max(1024, Math.min(6144, stepped));
}

function formatSlotShare(value) {
  const n = Math.round(Number(value) || 0);
  return n >= 1024 && n % 1024 === 0 ? `${n / 1024}K` : formatTokens(n);
}

function secondSlotVisible(server) {
  if (serverKind(server) !== "llama") return false;
  if ((server.engine || "llama.cpp") !== "llama.cpp") return false;
  const caps = capabilitiesForServer(server);
  return !(caps.includes("Embedding") && !caps.includes("Chat"));
}

/* f16 KV cache estimate; falls back to a generic 160 KB/token when the header lacks it. */
const CTX_SNAPS = [2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 163840, 196608, 262144];

function snapContext(value, max) {
  const n = Math.max(256, Math.min(1048576, Math.round(Number(value) || 0)));
  const cap = Math.max(256, Math.min(1048576, Number(max) || 1048576));
  const steps = CTX_SNAPS.filter((step) => step <= cap);
  if (!steps.length) return Math.min(n, cap);
  let best = steps[0];
  steps.forEach((step) => {
    if (Math.abs(step - n) < Math.abs(best - n)) best = step;
  });
  return best;
}

function estimateKvBytes(model, ctx, server) {
  const meta = model?.context_meta || {};
  const layers = Number(meta.block_count) || 0;
  const heads = Number(meta.head_count_kv) || 0;
  const keyLen = Number(meta.key_length) || 0;
  const valueLen = Number(meta.value_length) || 0;
  const kBytes = server?.cacheTypeK ? 1 : 2;
  const vBytes = server?.cacheTypeV ? 1 : 2;
  if (layers && heads && (keyLen || valueLen)) {
    return layers * heads * (keyLen * kBytes + valueLen * vBytes) * Math.max(0, Number(ctx) || 0);
  }
  const perToken = Number(model?.kv_bytes_per_token) || 160 * 1024;
  const scale = ((server?.cacheTypeK ? 0.5 : 1) + (server?.cacheTypeV ? 0.5 : 1)) / 2;
  return perToken * scale * Math.max(0, Number(ctx) || 0);
}

function contextMemoryWarning(model, server) {
  if (!model) return "";
  const ctx = Number(server?.context) || 0;
  const kv = estimateKvBytes(model, ctx);
  const size = Number(model.size_bytes) || 0;
  const mem = latestTelemetry?.host?.memory || {};
  const gib = 1024 ** 3;
  const totalBytes = (Number(mem.total_gb) || 0) * gib;
  const availBytes = (Number(mem.available_gb) || 0) * gib + (runtimeFor(server.id)?.status === "running" ? size + kv : 0);
  const vram = (latestTelemetry?.gpu_available ? latestTelemetry?.gpus || [] : []).reduce((sum, gpu) => sum + (Number(gpu?.memory?.total_mb) || 0) * 1024 * 1024, 0);
  const need = size + kv;
  const kvLabel = `KV cache ≈ ${formatGb(kv / gib)} at ${formatTokens(ctx)} tokens`;
  if (totalBytes > 0 && need > totalBytes * 0.92 + vram) {
    return `${kvLabel} + model ${formatGb(size / gib)} ≈ ${formatGb(need / gib)} — more than this host's ${formatGb((totalBytes + vram) / gib)} of memory. Lower the context or add --cache-type-k q8_0 --cache-type-v q8_0.`;
  }
  if (availBytes > 0 && need > availBytes + vram) {
    return `${kvLabel} + model ${formatGb(size / gib)} ≈ ${formatGb(need / gib)} — more than the ${formatGb((availBytes + vram) / gib)} free right now; it may swap or fail to load.`;
  }
  return "";
}

/* v1.5.5: one shared panel for both server kinds; LLM-only fields hide on diffusion servers. */
const LLAMA_ONLY_SELECTORS = [
  ".preset-field", "#instance-port", "#instance-gpu-field", "#instance-main-gpu-field", "#instance-tensor-split-field",
  ".multi-gpu-hint", ".failover-toggle", "#instance-fallback-field", ".context-field", "#gpu-layers", "#temperature",
  "#instance-mmproj-field", ".thinking-toggle", ".thinking-hint", "#thinking-budget", ".ctx-rope-fieldset", "#instance-power-enabled",
  "#instance-power-hint", "#instance-power-wrap", "#instance-lan-bind", ".lan-bind-hint", "#instance-standby",
  "#instance-standby-wrap", ".moe-fieldset", "#instance-flash-attn-field", "#instance-chat-template-fieldset",
];

function applyServerKindLayout(panel, server, { creating = false } = {}) {
  const kind = serverKind(server);
  panel.dataset.kind = kind;
  LLAMA_ONLY_SELECTORS.forEach((selector) => {
    panel.querySelectorAll(selector).forEach((el) => {
      const host = el.matches("input, select") ? el.closest("label.field, label.check-field, .field") || el : el;
      host.classList.add("llama-only");
    });
  });
  const kindSelect = panel.querySelector("#instance-kind");
  const kindHint = panel.querySelector("#instance-kind-hint");
  if (kindSelect) {
    kindSelect.value = kind;
    kindSelect.disabled = !creating;
    if (kindHint) {
      kindHint.textContent = creating
        ? (kind === "diffusion" ? "Image server: picks only diffusion models (SD / SDXL / Flux / Qwen-Image)." : "LLM server: picks only .gguf language models.")
        : "Fixed for this server — add a new server to use the other type.";
    }
    kindSelect.addEventListener("change", () => {
      if (!creating) return;
      server.kind = kindSelect.value === "diffusion" ? "diffusion" : "llama";
      server.model = "";
      const host = panel.parentElement;
      if (host) host.replaceChildren(renderInstancePanel(server, { mode: "create" }));
    });
  }
  const flags = panel.querySelector("#instance-flags");
  if (flags && kind === "diffusion") {
    flags.placeholder = "--vae-tiling --diffusion-fa";
    const label = flags.closest("label")?.querySelector("span");
    if (label) label.textContent = "Extra sd-cli flags";
  }
}

const SD_LLM_ENCODER_RE = /qwen[-_]?2[._]?5[-_]?vl|llama[-_]?3[._]?1.*8b|qwen[-_]?3[-_]?4b/i;

function companionCandidates(key) {
  const spec = SD_COMPANIONS.find(([name]) => name === key);
  const ids = spec ? spec[4] : [];
  const role = key === "sdVae" ? "vae" : "text_encoder";
  const list = libraryModels.filter((model) => {
    if (isDiffusionModel(model) && model.diffusion_role === role) return true;
    return key === "sdLlm" && !isDiffusionModel(model) && !model.is_projector && SD_LLM_ENCODER_RE.test(model.filename || model.name || "");
  });
  return list.sort((a, b) => (ids.includes(b.diffusion_component) ? 1 : 0) - (ids.includes(a.diffusion_component) ? 1 : 0));
}

function fillCompanionSelect(select, server) {
  const key = select.dataset.sdCompanion;
  const current = server?.[key] || "";
  select.replaceChildren();
  const none = document.createElement("option");
  none.value = "";
  none.textContent = "None (built into the model)";
  select.append(none);
  companionCandidates(key).forEach((model) => {
    const option = document.createElement("option");
    option.value = model.path;
    option.textContent = `${model.name} (${model.size_human}) [${modelStorageLabel(model)}]`;
    select.append(option);
  });
  if (current && ![...select.options].some((option) => option.value === current)) {
    const orphan = document.createElement("option");
    orphan.value = current;
    orphan.textContent = `${current.split("/").pop()} (missing)`;
    select.append(orphan);
  }
  select.value = current;
}

const FLAG_TO_COMPANION = Object.fromEntries(SD_COMPANIONS.map(([key, , , flag]) => [flag, key]));

/* v1.5.9b: when a server's model changes, drop companion files the new architecture does not use
   (e.g. a Wan VAE / UMT5 encoder left over after switching to SD1.5). Returns the cleared labels. */
function resetIncompatibleCompanions(server, model) {
  if (!server || !model || !Array.isArray(model.diffusion_components) || model.diffusion_arch === "Unknown") return [];
  const allowed = {};
  model.diffusion_components.forEach((component) => {
    (allowed[component.flag] ||= new Set()).add(component.id);
  });
  const cleared = [];
  SD_COMPANIONS.forEach(([key, , label, flag]) => {
    const value = server[key];
    if (!value) return;
    const record = libraryModels.find((item) => item.path === value);
    const cid = record?.diffusion_component || "";
    if (!allowed[flag] || (cid && !allowed[flag].has(cid))) {
      server[key] = "";
      cleared.push(label);
    }
  });
  return cleared;
}

function noteClearedCompanions(server, model, cleared) {
  if (!cleared.length) return;
  showToast(`Cleared ${cleared.join(", ")}: not used by ${model?.diffusion_arch || "this"} models.`, "info", "", { notify: false });
}

function autoFillCompanions(server, model) {
  if (!server || !model || !Array.isArray(model.diffusion_components)) return [];
  const filled = [];
  model.diffusion_components.forEach((component) => {
    const key = FLAG_TO_COMPANION[component.flag];
    if (!key || server[key] || !component.present || !component.matches?.length) return;
    if (!component.required) return; // optional VAEs stay "built in" unless picked by hand
    server[key] = component.matches[0];
    filled.push(component.label);
  });
  return filled;
}

function diffusionRequirementItems(model, server = null) {
  if (!model || !Array.isArray(model.diffusion_components)) return [];
  return model.diffusion_components.map((component) => {
    const key = FLAG_TO_COMPANION[component.flag];
    const chosen = key && server ? server[key] : "";
    const state = chosen ? "selected" : component.present ? "present" : component.required ? "missing" : "optional";
    return { ...component, state, chosen };
  });
}

function renderDiffusionRequirements(box, model, server = null) {
  if (!box) return;
  box.replaceChildren();
  if (!model) {
    box.textContent = "Pick a diffusion model to see its architecture and the files it needs.";
    return;
  }
  const head = document.createElement("div");
  head.className = "sd-arch-line";
  const pill = document.createElement("span");
  pill.className = "pill diffusion-pill";
  pill.textContent = "DIFFUSION";
  const arch = document.createElement("strong");
  arch.textContent = model.diffusion_arch && model.diffusion_arch !== "Unknown" ? model.diffusion_arch : "Unknown architecture";
  head.append(pill, " ", arch);
  box.append(head);
  const items = diffusionRequirementItems(model, server);
  if (!items.length) {
    const note = document.createElement("small");
    note.className = "hint";
    note.textContent = "Single-file checkpoint — no extra VAE or text encoder needed.";
    box.append(note);
    return;
  }
  const list = document.createElement("ul");
  list.className = "sd-components";
  items.forEach((item) => {
    const li = document.createElement("li");
    li.className = `sd-component is-${item.state}`;
    li.dataset.component = item.id;
    const mark = { selected: "✓", present: "✓", missing: "✗", optional: "○" }[item.state];
    const where = item.chosen ? item.chosen.split("/").pop() : item.matches?.[0]?.split("/").pop() || "";
    const text = {
      selected: `selected: ${where}`,
      present: `present: ${where}`,
      missing: "missing — download it into your models folder",
      optional: "optional (built into most checkpoints)",
    }[item.state];
    li.textContent = `${mark} ${item.label} (${item.flag}) — ${text}`;
    // v1.5.9e: missing rows get Download; present rows with more than one variant get a version switcher.
    if (server && componentCatalogue?.[item.id] && (item.state === "missing" || (item.state !== "optional" && (componentCatalogue[item.id].variants || []).length > 1))) {
      li.append(componentDownloadControls(item, server, box, model));
    }
    list.append(li);
  });
  box.append(list);
  const missing = items.filter((item) => item.state === "missing" && componentCatalogue?.[item.id]);
  if (server && missing.length > 1) {
    const all = document.createElement("button");
    all.type = "button";
    all.className = "btn btn-accent-outline btn-compact sd-download-all";
    const total = missing.reduce((sum, item) => sum + (Number(defaultVariant(item.id)?.size) || 0), 0);
    all.textContent = `Download all missing (${formatBytesShort(total)})`;
    all.addEventListener("click", (event) => {
      event.preventDefault();
      missing.forEach((item) => startComponentDownload(item.id, componentVariantChoice[item.id] || "", server, box, model));
    });
    box.append(all);
  }
  if (server && !componentCatalogue) loadComponentCatalogue().then(() => { if (box.isConnected) renderDiffusionRequirements(box, model, server); });
}

/* ---- v1.5.6: one-click downloads for missing VAE / text encoders (verified HF files) ---- */
let componentCatalogue = null;
let componentCataloguePromise = null;
const componentVariantChoice = {};
const componentDownloads = {}; // component id -> { id, status, percent, error, dest_path, server }

function loadComponentCatalogue(force = false) {
  if (force) componentCataloguePromise = null;
  if (!componentCataloguePromise) {
    componentCataloguePromise = api("/api/diffusion/components")
      .then((data) => { componentCatalogue = data?.components || {}; return componentCatalogue; })
      .catch(() => { componentCataloguePromise = null; return null; });
  }
  return componentCataloguePromise;
}

function variantMatchesPath(variant, path) {
  if (!variant || !path) return false;
  if (variant.path && variant.path === path) return true;
  const name = (variant.filename || String(variant.file || "").split("/").pop() || "");
  return Boolean(name) && path.split(/[/\\]/).pop() === name;
}

function defaultVariant(cid, item) {
  const variants = componentCatalogue?.[cid]?.variants || [];
  const chosen = componentVariantChoice[cid];
  if (chosen) {
    const picked = variants.find((v) => v.id === chosen);
    if (picked) return picked;
  }
  const wired = item?.chosen || item?.matches?.[0] || "";
  const fromDisk = variants.find((v) => variantMatchesPath(v, wired));
  if (fromDisk) return fromDisk;
  return variants.find((v) => v.default) || variants[0] || null;
}

function formatBytesShort(bytes) {
  const gb = Number(bytes || 0) / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.max(1, Math.round(Number(bytes || 0) / 1024 ** 2))} MB`;
}

function componentDownloadControls(item, server, box, model) {
  const wrap = document.createElement("span");
  wrap.className = "sd-download";
  const entry = componentCatalogue?.[item.id];
  if (!entry) return wrap;
  const job = componentDownloads[item.id];
  if (job && ["queued", "downloading", "finalising", "starting"].includes(job.status)) {
    const progress = document.createElement("span");
    progress.className = "pill sd-download-progress";
    progress.textContent = job.status === "starting" ? "Starting…" : job.status === "finalising" ? "Finishing… (verifying and moving into place)" : `Downloading ${Math.round(Number(job.percent) || 0)}%`;
    wrap.append(progress);
    return wrap;
  }
  if (entry.variants.length > 1) {
    const select = document.createElement("select");
    select.className = "sd-variant-select";
    select.setAttribute("aria-label", `${item.label} version`);
    entry.variants.forEach((variant) => {
      const option = document.createElement("option");
      option.value = variant.id;
      let mark = "";
      if (variantMatchesPath(variant, item.chosen)) mark = " — in use";
      else if (variant.present) mark = " — on disk";
      option.textContent = `${variant.label} · ${variant.size_human}${mark}`;
      select.append(option);
    });
    select.value = defaultVariant(item.id, item)?.id || "";
    select.addEventListener("click", (event) => event.stopPropagation());
    select.addEventListener("change", () => {
      componentVariantChoice[item.id] = select.value;
      const picked = entry.variants.find((v) => v.id === select.value);
      // v1.5.9e: an already-downloaded version is wired straight away; no second click.
      if (picked?.present && picked.path) {
        wireComponent(item.id, picked.path, entry.server_key, server, box, model);
        return;
      }
      renderDiffusionRequirements(box, model, server);
    });
    wrap.append(select);
  }
  const variant = defaultVariant(item.id, item);
  const alreadyWired = variant && variantMatchesPath(variant, item.chosen);
  if (variant?.present && alreadyWired) {
    const inUse = document.createElement("span");
    inUse.className = "hint sd-version-in-use";
    inUse.textContent = "In use";
    wrap.append(inUse);
  } else if (!variant?.present) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn btn-accent btn-compact sd-download-btn";
    button.dataset.component = item.id;
    button.textContent = `Download (${variant?.size_human || "?"})`;
    button.title = variant ? `${variant.repo}/${variant.file}${variant.note ? ` — ${variant.note}` : ""}` : "";
    if (job?.status === "error") {
      const err = document.createElement("small");
      err.className = "hint sd-download-error";
      err.textContent = ` ${job.error || "Download failed"} — try again.`;
      wrap.append(err);
    }
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      startComponentDownload(item.id, variant?.id || "", server, box, model);
    });
    wrap.append(button);
    // v1.5.9d: show why a variant is recommended (e.g. T5-XXL Q8_0 for CPU).
    if (variant?.note) {
      const hint = document.createElement("small");
      hint.className = "hint sd-download-note";
      hint.textContent = variant.note;
      wrap.append(hint);
    }
  }
  // Unused copies stay on disk unless the user confirms Delete unused.
  (entry.variants || []).forEach((unused) => {
    if (!unused.present || !unused.path) return;
    if (variantMatchesPath(unused, item.chosen)) return;
    const link = document.createElement("button");
    link.type = "button";
    link.className = "btn btn-ghost btn-compact sd-delete-unused";
    link.textContent = `Delete unused ${unused.filename} (${unused.size_human})`;
    link.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      deleteUnusedVariant(item.id, unused, server, box, model);
    });
    wrap.append(link);
  });
  return wrap;
}

async function deleteUnusedVariant(cid, variant, server, box, model) {
  const name = variant.filename || "this file";
  if (!window.confirm(`Delete ${name} (${variant.size_human})?\n\nThe version in use will be kept.`)) return;
  try {
    await api("/api/diffusion/components/delete", { method: "POST", body: JSON.stringify({ component: cid, variant: variant.id }) });
    showToast(`Deleted ${name}.`, "success", "", { notify: false });
    await loadComponentCatalogue(true);
    try { await refreshLibrary(); } catch { /* row still updates from the catalogue */ }
    if (box.isConnected) renderDiffusionRequirements(box, modelRecordFor(server) || model, server);
  } catch (error) {
    showToast(error.message || "Could not delete that file.", "error");
  }
}

async function startComponentDownload(cid, variant, server, box, model) {
  const current = componentDownloads[cid];
  if (current && ["starting", "queued", "downloading", "finalising"].includes(current.status)) return; // no duplicate jobs
  componentDownloads[cid] = { status: "starting", percent: 0, server: server.id };
  renderDiffusionRequirements(box, model, server); // instant feedback (mobile)
  try {
    const data = await api("/api/diffusion/components/download", { method: "POST", body: JSON.stringify({ component: cid, variant }) });
    if (data?.already_present) {
      componentDownloads[cid] = { status: "completed", percent: 100, dest_path: data.path, server: server.id };
      wireComponent(cid, data.path, data.server_key, server, box, model);
      return;
    }
    const job = data?.download || {};
    componentDownloads[cid] = { ...job, server: server.id, server_key: data.server_key };
    showToast(`Downloading ${data.label || cid}…`, "info", job.basename || "", { notify: false });
    pollComponentDownload(cid, server, box, model);
  } catch (error) {
    componentDownloads[cid] = { status: "error", error: error.message || "Could not start the download.", server: server.id };
    renderDiffusionRequirements(box, model, server);
  }
}

async function pollComponentDownload(cid, server, box, model) {
  const job = componentDownloads[cid];
  if (!job?.id) return;
  try {
    const data = await api(`/api/marketplace/downloads/${encodeURIComponent(job.id)}`);
    const next = { ...job, ...(data?.download || {}) };
    componentDownloads[cid] = next;
    if (next.status === "completed") {
      wireComponent(cid, next.dest_path, job.server_key, server, box, model);
      return;
    }
    if (["error", "canceled"].includes(next.status)) {
      next.status = "error";
      if (box.isConnected) renderDiffusionRequirements(box, model, server);
      return;
    }
  } catch {
    /* keep polling */
  }
  const live = document.querySelector(`#sd-requirements [data-component="${CSS.escape(cid)}"] .sd-download-progress`);
  if (live) live.textContent = `Downloading ${Math.round(Number(componentDownloads[cid]?.percent) || 0)}%`;
  else if (box.isConnected) renderDiffusionRequirements(box, model, server);
  setTimeout(() => pollComponentDownload(cid, server, box, model), 1500);
}

async function wireComponent(cid, path, serverKey, server, box, model) {
  const key = serverKey || componentCatalogue?.[cid]?.server_key;
  if (key && path) {
    server[key] = path;
    persistServers();
  }
  try {
    await loadComponentCatalogue(true);
    await refreshLibrary();
  } catch {
    /* the row still shows "selected" from the server card */
  }
  const fresh = modelRecordFor(server) || model;
  if (box.isConnected) {
    const panel = box.closest(".instance-panel") || document;
    panel.querySelectorAll("[data-sd-companion]").forEach((select) => fillCompanionSelect(select, server));
    renderDiffusionRequirements(box, fresh, server);
  }
  showToast(`${componentCatalogue?.[cid]?.label || cid} downloaded and selected.`, "success", path ? path.split("/").pop() : "", { notify: false });
}

function bindDiffusionControls(panel, server) {
  const box = panel.querySelector("#sd-requirements");
  const sync = () => {
    if (serverKind(server) !== "diffusion") return;
    panel.querySelectorAll("[data-sd-companion]").forEach((select) => fillCompanionSelect(select, server));
    renderDiffusionRequirements(box, modelRecordFor(server), server);
  };
  const fields = [
    ["#sd-steps", "sdSteps"], ["#sd-cfg", "sdCfgScale"], ["#sd-width", "sdWidth"], ["#sd-height", "sdHeight"],
    ["#sd-sampler", "sdSampler"], ["#sd-seed", "sdSeed"], ["#sd-negative", "sdNegativePrompt"], ["#sd-model-mode", "sdModelMode"],
    ["#sd-lora-dir", "sdLoraDir"], ["#sd-clip-skip", "sdClipSkip"],
  ];
  fields.forEach(([selector, key]) => {
    const input = panel.querySelector(selector);
    if (!input) return;
    input.value = String(server[key] ?? "");
    input.addEventListener("change", () => {
      const next = normalizeDiffusionFields({ ...server, [key]: input.matches("input[type=number]") ? Number(input.value) : input.value });
      server[key] = next[key];
      input.value = String(server[key]);
      persistServers();
    });
  });
  panel.querySelectorAll("[data-sd-companion]").forEach((select) => {
    select.addEventListener("change", () => {
      server[select.dataset.sdCompanion] = select.value;
      persistServers();
      renderDiffusionRequirements(box, modelRecordFor(server), server);
    });
  });
  sync();
  return sync;
}

function bindThinkingBudget(panel, server, { creating = false } = {}) {
  const wrap = panel.querySelector("#thinking-budget");
  const unlimited = panel.querySelector("#instance-thinking-unlimited");
  const slider = panel.querySelector("#thinking-budget-range");
  const exact = panel.querySelector("#thinking-budget-exact");
  const readout = panel.querySelector("#thinking-budget-readout");
  if (!wrap) return () => {};

  const noteRestart = () => {
    if (creating) return;
    const status = runtimeFor(server.id).status;
    if (status !== "running" && status !== "loading") return;
    const label = server.thinkingBudget < 0 ? "unlimited" : `${formatTokens(server.thinkingBudget)} tokens`;
    showToast(`Restart ${server.name} to apply thinking budget (${label}).`, "info", "", { notify: false });
  };

  const sync = () => {
    const box = panel.querySelector("#instance-thinking");
    const on = Boolean(box) && !box.disabled && server.thinking !== false;
    wrap.hidden = !on;
    const budget = normalizeThinkingBudget(server.thinkingBudget);
    server.thinkingBudget = budget;
    const isUnlimited = budget < 0;
    if (!isUnlimited) wrap.dataset.lastBudget = String(budget);
    wrap.classList.toggle("is-unlimited", isUnlimited);
    if (unlimited) unlimited.checked = isUnlimited;
    const sliderValue = snapThinkingBudgetSlider(isUnlimited ? (wrap.dataset.lastBudget || THINKING_BUDGET_SLIDER_DEFAULT) : budget);
    if (slider) {
      slider.disabled = isUnlimited;
      slider.value = String(sliderValue);
      updateSlider(slider);
    }
    if (exact) {
      exact.disabled = isUnlimited;
      exact.value = isUnlimited ? "" : String(budget);
      exact.placeholder = isUnlimited ? "Unlimited" : "";
    }
    if (readout) readout.textContent = isUnlimited ? "Unlimited" : formatTokens(budget);
  };

  unlimited?.addEventListener("change", () => {
    if (unlimited.checked) {
      server.thinkingBudget = -1;
    } else {
      const typed = Math.round(Number(exact?.value));
      const remembered = Math.round(Number(wrap.dataset.lastBudget));
      if (String(exact?.value || "").trim() !== "" && Number.isFinite(typed) && typed >= 1) {
        server.thinkingBudget = Math.min(THINKING_BUDGET_MAX, typed);
      } else if (Number.isFinite(remembered) && remembered >= 1) {
        server.thinkingBudget = Math.min(THINKING_BUDGET_MAX, remembered);
      } else {
        server.thinkingBudget = snapThinkingBudgetSlider(slider?.value || THINKING_BUDGET_SLIDER_DEFAULT);
      }
    }
    persistServers();
    sync();
    noteRestart();
  });
  slider?.addEventListener("input", () => {
    const n = snapThinkingBudgetSlider(slider.value);
    server.thinkingBudget = n;
    if (unlimited) unlimited.checked = false;
    wrap.classList.remove("is-unlimited");
    if (exact) {
      exact.disabled = false;
      exact.value = String(n);
      exact.placeholder = "";
    }
    if (readout) readout.textContent = formatTokens(n);
    updateSlider(slider);
    persistServers();
  });
  slider?.addEventListener("change", noteRestart);
  exact?.addEventListener("change", () => {
    let n = Math.round(Number(exact.value));
    if (String(exact.value).trim() === "" || !Number.isFinite(n)) {
      exact.value = server.thinkingBudget > 0 ? String(server.thinkingBudget) : "";
      return;
    }
    n = Math.max(1, Math.min(THINKING_BUDGET_MAX, n));
    server.thinkingBudget = n;
    persistServers();
    sync();
    noteRestart();
  });
  panel.addEventListener("anvil:thinking-sync", sync);
  return sync;
}

function bindContextControls(panel, server, { creating = false } = {}) {
  const context = panel.querySelector("#context-length");
  const exact = panel.querySelector("#context-exact");
  const kvLine = panel.querySelector("#ctx-kv-estimate");
  const pill = panel.querySelector("#ctx-max-pill");
  const warning = panel.querySelector("#ctx-warning");
  const parallel = panel.querySelector("#instance-parallel");
  const parallelHint = panel.querySelector("#instance-parallel-hint");
  const scaling = panel.querySelector("#instance-rope-scaling");
  const scale = panel.querySelector("#instance-rope-scale");
  const orig = panel.querySelector("#instance-yarn-orig-ctx");
  const freq = panel.querySelector("#instance-rope-freq-base");
  if (parallel) parallel.value = String(server.parallelSlots || 0);
  if (scaling) scaling.value = ROPE_TYPES.has(server.ropeScaling) ? server.ropeScaling : "";
  if (scale) scale.value = server.ropeScale ? String(server.ropeScale) : "";
  if (orig) orig.value = server.yarnOrigCtx ? String(server.yarnOrigCtx) : "";
  if (freq) freq.value = server.ropeFreqBase ? String(server.ropeFreqBase) : "";

  const restartNote = () => {
    if (creating) return;
    const status = runtimeFor(server.id).status;
    if (status === "running" || status === "loading") showToast(`Restart ${server.name} to apply context settings.`, "info", "", { notify: false });
  };

  const sync = () => {
    const model = modelRecordFor(server);
    const limit = contextLimitFor(model, server);
    if (context) {
      context.max = String(limit.max);
      if (Number(server.context) > limit.max && limit.known) {
        server.context = limit.max;
        persistServers();
      }
      context.value = String(server.context);
      updateSlider(context);
    }
    if (exact && document.activeElement !== exact) exact.value = String(server.context || "");
    if (kvLine) {
      const bytes = estimateKvBytes(model, server.context, server);
      kvLine.textContent = bytes ? `KV cache ≈ ${formatGb(bytes / (1024 ** 3))} VRAM at ${formatTokens(server.context)} tokens${server.cacheTypeK || server.cacheTypeV ? " (q8_0)" : ""}.` : "";
    }
    if (pill) {
      if (!model) {
        pill.hidden = true;
      } else {
        pill.hidden = false;
        pill.textContent = !limit.known
          ? "Max unknown"
          : limit.scaled
            ? `Max ${formatTokens(limit.max)} (${server.ropeScaling === "yarn" ? "YaRN" : "linear"} ×${Number(server.ropeScale)})`
            : `Max ${formatTokens(limit.native)}`;
        pill.title = limit.known
          ? `Trained context from the GGUF metadata: ${formatTokens(limit.native)} tokens.${limit.scaled ? ` RoPE scaling raises the cap to ${formatTokens(limit.max)}.` : " Use RoPE / YaRN (Advanced) to go further."}`
          : "This GGUF does not report its trained context length.";
      }
    }
    if (warning) {
      const text = contextMemoryWarning(model, server);
      warning.hidden = !text;
      warning.textContent = text;
    }
    if (parallelHint) {
      const slots = Number(server.parallelSlots) || 0;
      parallelHint.textContent = slots > 1
        ? `Context is split across slots: each of the ${slots} slots gets ${formatTokens(Math.floor((Number(server.context) || 0) / slots))} tokens. Raise Context Length to ${slots} × the per-request context you need.`
        : "0 = llama-server default. The context is shared between slots.";
    }
    const yarn = server.ropeScaling === "yarn";
    const scaled = yarn || server.ropeScaling === "linear";
    if (scale) scale.disabled = !scaled;
    if (orig) orig.disabled = !yarn;
  };
  panel.addEventListener("anvil:context-sync", sync);
  context?.addEventListener("change", () => {
    const limit = contextLimitFor(modelRecordFor(server), server);
    server.context = snapContext(context.value, limit.max);
    context.value = String(server.context);
    if (exact) exact.value = String(server.context);
    updateSlider(context);
    persistServers();
    sync();
    panel.dispatchEvent(new Event("anvil:second-slot-sync"));
  });
  context?.addEventListener("input", () => {
    server.context = Number(context.value) || server.context;
    if (exact && document.activeElement !== exact) exact.value = String(server.context);
    const text = contextMemoryWarning(modelRecordFor(server), server);
    if (warning) {
      warning.hidden = !text;
      warning.textContent = text;
    }
    if (parallelHint && Number(server.parallelSlots) > 1) sync();
    panel.dispatchEvent(new Event("anvil:second-slot-sync"));
    if (kvLine) {
      const bytes = estimateKvBytes(modelRecordFor(server), server.context, server);
      kvLine.textContent = bytes ? `KV cache ≈ ${formatGb(bytes / (1024 ** 3))} VRAM at ${formatTokens(server.context)} tokens.` : "";
    }
  });
  exact?.addEventListener("change", () => {
    let n = Math.round(Number(exact.value));
    if (!Number.isFinite(n)) n = server.context;
    n = Math.max(256, Math.min(1048576, n));
    const limit = contextLimitFor(modelRecordFor(server), server);
    if (limit.known) n = Math.min(n, limit.max);
    server.context = n;
    exact.value = String(n);
    if (context) {
      context.value = String(n);
      updateSlider(context);
    }
    persistServers();
    sync();
    restartNote();
  });

  parallel?.addEventListener("change", () => {
    server.parallelSlots = Math.max(0, Math.min(64, Math.round(Number(parallel.value) || 0)));
    parallel.value = String(server.parallelSlots);
    persistServers();
    sync();
    panel.dispatchEvent(new Event("anvil:second-slot-sync"));
    restartNote();
  });
  scaling?.addEventListener("change", () => {
    const next = ROPE_TYPES.has(scaling.value) ? scaling.value : "";
    server.ropeScaling = next;
    const model = modelRecordFor(server);
    const native = Number(model?.context_meta?.rope_original_context) || nativeContextFor(model);
    if (next === "yarn" || next === "linear") {
      // Auto-fill from the GGUF: original ctx = trained ctx, scale = target ctx / native ctx
      // (target = current context when it is already above native, else the common ×4).
      if (native > 0) {
        if (next === "yarn") server.yarnOrigCtx = native;
        const target = Number(server.context) > native ? Number(server.context) : native * 4;
        server.ropeScale = Math.max(1, Math.round((target / native) * 100) / 100);
      }
    } else {
      server.ropeScale = 0;
      server.yarnOrigCtx = 0;
    }
    if (scale) scale.value = server.ropeScale ? String(server.ropeScale) : "";
    if (orig) orig.value = server.yarnOrigCtx ? String(server.yarnOrigCtx) : "";
    persistServers();
    sync();
    restartNote();
  });
  scale?.addEventListener("change", () => {
    const value = Number(scale.value);
    server.ropeScale = Number.isFinite(value) && value > 0 ? Math.min(64, Math.round(value * 100) / 100) : 0;
    scale.value = server.ropeScale ? String(server.ropeScale) : "";
    persistServers();
    sync();
    restartNote();
  });
  orig?.addEventListener("change", () => {
    const value = Math.round(Number(orig.value));
    server.yarnOrigCtx = Number.isFinite(value) && value > 0 ? Math.min(CTX_ABSOLUTE_MAX, value) : 0;
    orig.value = server.yarnOrigCtx ? String(server.yarnOrigCtx) : "";
    persistServers();
    sync();
    restartNote();
  });
  freq?.addEventListener("change", () => {
    const value = Number(freq.value);
    server.ropeFreqBase = Number.isFinite(value) && value > 0 ? Math.min(1e10, value) : 0;
    freq.value = server.ropeFreqBase ? String(server.ropeFreqBase) : "";
    persistServers();
    restartNote();
  });
}

function bindSecondSlotControls(panel, server, { creating = false } = {}) {
  const block = panel.querySelector("#instance-second-slot-block");
  const box = panel.querySelector("#instance-second-slot");
  const slider = panel.querySelector("#instance-second-slot-size");
  const readout = panel.querySelector("#second-slot-readout");
  const split = panel.querySelector("#instance-second-slot-split");
  const warning = panel.querySelector("#instance-second-slot-warning");
  if (!block || !box || !slider) return;

  const restartNote = () => {
    if (creating) return;
    const status = runtimeFor(server.id).status;
    if (status === "running" || status === "loading") showToast(`Restart ${server.name} to apply the second slot.`, "info", "", { notify: false });
  };

  const sync = () => {
    server.secondSlotSize = clampSecondSlotSize(server.secondSlotSize);
    const visible = secondSlotVisible(server);
    block.hidden = !visible;
    box.checked = Boolean(server.secondSlot);
    slider.value = String(server.secondSlotSize);
    slider.disabled = !server.secondSlot;
    if (readout) readout.textContent = formatTokens(server.secondSlotSize);
    const context = Number(server.context) || 0;
    const chat = Math.max(0, context - server.secondSlotSize);
    if (split) split.textContent = `${formatSlotShare(chat)} for chats, ${formatSlotShare(server.secondSlotSize)} for second slot`;
    const tooSmall = Boolean(server.secondSlot) && context <= server.secondSlotSize;
    const autoSlots = Boolean(server.secondSlot) && !(Number(server.parallelSlots) > 0);
    if (warning) {
      warning.hidden = !tooSmall && !autoSlots;
      warning.textContent = tooSmall
        ? `This context is too small for a ${formatTokens(server.secondSlotSize)}-token second slot. Raise Context Size or lower the second slot size.`
        : autoSlots
          ? "Parallel Slots is Auto, so with the second slot on this server uses 1 chat slot plus the second slot. Set Parallel Slots to 2 or more if you want more chat slots."
          : "";
    }
  };

  box.addEventListener("change", () => {
    server.secondSlot = box.checked;
    persistServers();
    sync();
    restartNote();
  });
  slider.addEventListener("input", () => {
    server.secondSlotSize = clampSecondSlotSize(slider.value);
    slider.value = String(server.secondSlotSize);
    if (readout) readout.textContent = formatTokens(server.secondSlotSize);
    sync();
  });
  slider.addEventListener("change", () => {
    persistServers();
    restartNote();
  });
  panel.addEventListener("anvil:second-slot-sync", sync);
  panel.addEventListener("anvil:context-sync", sync);
  sync();
}

function beginRename(serverId) {
  const row = document.querySelector(`.instance-row[data-server-id="${CSS.escape(serverId)}"]`);
  const server = servers.find((item) => item.id === serverId);
  if (!row || !server) return;
  const title = row.querySelector("strong");
  if (!title) return;
  const input = document.createElement("input");
  input.type = "text";
  input.value = server.name;
  input.maxLength = 80;
  input.setAttribute("aria-label", "Server name");
  title.replaceWith(input);
  input.focus();
  input.select();

  const commit = () => {
    const name = input.value.trim().slice(0, 80);
    if (name) {
      server.name = name;
      persistServers();
    }
    renderInstances();
  };
  input.addEventListener("blur", commit);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      input.blur();
    }
    if (event.key === "Escape") {
      input.value = server.name;
      input.blur();
    }
  });
}

function isAddDrawerOpen() {
  return Boolean(document.getElementById("add-server-drawer") && !document.getElementById("add-server-drawer").hidden);
}

function closeAddDrawer({ focusButton = true } = {}) {
  const drawer = document.getElementById("add-server-drawer");
  if (drawer) drawer.hidden = true;
  // Drop the create panel so its #instance-* fields never duplicate an edit panel's ids.
  document.getElementById("new-server-settings")?.replaceChildren();
  newServerDraft = null;
  document.getElementById("add-server-btn")?.setAttribute("aria-expanded", "false");
  if (focusButton) document.getElementById("add-server-btn")?.focus();
}

function newServerDraftDefaults() {
  return normalizeServer({
    id: `srv-${Date.now()}`,
    name: "",
    port: nextPort(),
    context: serverDefaults.context,
    layers: serverDefaults.layers,
    temperature: 0.7,
    gpuAssignment: featureAllowed("multi_gpu") ? "auto" : String(primaryGpuIndex()),
  }, servers.length);
}

function openAddDrawer() {
  const drawer = document.getElementById("add-server-drawer");
  if (!drawer) return;
  settingsOpenServerId = null;
  renderInstances();
  newServerDraft = newServerDraftDefaults();
  newServerDraft.name = "";
  const nameInput = document.getElementById("new-server-name");
  if (nameInput) nameInput.value = "";
  const host = document.getElementById("new-server-settings");
  if (host) host.replaceChildren(renderInstancePanel(newServerDraft, { mode: "create" }));
  api(`/api/servers/next-port?start=${nextPort()}`).then((data) => {
    const input = host?.querySelector("#instance-port");
    if (newServerDraft && data?.port && document.activeElement !== input) {
      newServerDraft.port = Number(data.port);
      if (input) input.value = String(data.port);
    }
  }).catch(() => {});
  applyGpuGates();
  drawer.hidden = false;
  document.getElementById("add-server-btn")?.setAttribute("aria-expanded", "true");
  nameInput?.focus();
}

function toggleAddDrawer() {
  if (isAddDrawerOpen()) closeAddDrawer();
  else openAddDrawer();
}

/* === v1.5.2: server bar accordion === */
const SERVER_BAR_CONTROLS = "button, a, input, select, textarea, label, summary, [data-capability], .cap-icon, .radar-badge, .server-test-pill, [contenteditable='true']";

function isServerBarControl(target, row) {
  const control = target?.closest?.(SERVER_BAR_CONTROLS);
  if (!control) return false;
  // The chevron is a button but is part of the toggle itself.
  if (control.classList?.contains("server-chevron")) return false;
  return row ? row.contains(control) : true;
}

function makeServerChevron(server) {
  const open = settingsOpenServerId === server.id;
  const chevron = document.createElement("button");
  chevron.type = "button";
  chevron.className = `server-chevron${open ? " is-open" : ""}`;
  chevron.dataset.serverChevron = server.id;
  chevron.setAttribute("aria-expanded", open ? "true" : "false");
  chevron.setAttribute("aria-controls", `server-settings-${server.id}`);
  chevron.setAttribute("aria-label", `${open ? "Hide" : "Show"} settings for ${server.name}`);
  chevron.title = open ? "Hide settings" : "Show settings";
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M4 6l4 4 4-4");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.8");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.append(path);
  chevron.append(svg);
  chevron.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    toggleServerSettings(server.id);
  });
  return chevron;
}

function makeDeleteServerButton(server) {
  const del = document.createElement("button");
  del.type = "button";
  del.className = "btn btn-ghost btn-compact btn-delete-server";
  del.dataset.deleteServer = server.id;
  del.textContent = "Delete";
  del.setAttribute("aria-label", `Delete ${server.name}`);
  del.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    openDeleteServerModal(server.id);
  });
  return del;
}

function toggleServerSettings(serverId) {
  closeAddDrawer({ focusButton: false });
  settingsOpenServerId = settingsOpenServerId === serverId ? null : serverId;
  if (settingsOpenServerId) selectedServerId = settingsOpenServerId;
  renderInstances();
}

async function swapServerModels(server) {
  if (!server) return;
  if (!server.standbyModel) {
    showToast("Assign a standby model first.");
    return;
  }
  if (!server.model) {
    showToast("Select an active model before swapping.");
    return;
  }
  const originalModel = server.model;
  const originalStandby = server.standbyModel;
  const originalName = modelDisplayName(originalModel);
  const standbyName = modelDisplayName(originalStandby);
  const payload = {
    ...serverStartPayload(server),
    model: modelPathFor(originalModel),
    model_name: originalName,
    standby_model: modelPathFor(originalStandby),
    standby_model_name: standbyName,
    start: true,
  };

  server.model = originalStandby;
  server.standbyModel = originalModel;
  server.standbyEnabled = true;
  server.enabledCapabilities = enabledCapabilitiesFor(server);
  serverRuntimes[server.id] = {
    ...(serverRuntimes[server.id] || {}),
    id: server.id,
    name: server.name,
    status: "loading",
    progress: 0,
    status_text: `Loading ${standbyName || "model"}…`,
  };
  persistServers();
  renderInstances();
  renderStandbyTable();
  updateServerLoadDom(server.id);
  beginRuntimePoll();
  showToast(`Swapped models on ${server.name} — loading ${standbyName || "the swapped model"}…`);

  try {
    const result = await api(`/api/servers/${encodeURIComponent(server.id)}/swap`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (result?.server) {
      serverRuntimes[server.id] = result.server;
      if (result.server.enabled_capabilities) {
        server.enabledCapabilities = {
          ...enabledCapabilitiesFor(server),
          ...result.server.enabled_capabilities,
        };
        persistServers();
      }
      renderInstances();
    }
    beginRuntimePoll();
    pullBackendLogs();
    refreshChatModels({ quiet: true }).catch(() => {});
  } catch (error) {
    const message = error.message || "Could not load the swapped model.";
    refreshChatModels({ quiet: true }).catch(() => {});
    showToast(`Swapped models on ${server.name}. ${message}`);
  }
}

function addServer(event) {
  event?.preventDefault?.();
  if (!featureAllowed("multi_server")) {
    showToast("Multiple servers are a Pro feature.");
    return;
  }
  const draft = newServerDraft;
  if (!draft) return;
  const name = document.getElementById("new-server-name")?.value.trim().slice(0, 80);
  const port = Number(draft.port);
  if (!name) {
    showToast("Please enter a server name.");
    return;
  }
  if (!Number.isFinite(port) || port < 1 || port > 65535) {
    showToast("Please enter a port between 1 and 65535.");
    return;
  }
  if (servers.some((server) => Number(server.port) === port)) {
    showToast(`Port ${port} is already in use.`);
    return;
  }
  // Every field the shared settings panel edits is carried over from the draft.
  const server = normalizeServer({
    ...draft,
    name,
    port,
    standbyEnabled: featureAllowed("standby_models") && Boolean(draft.standbyEnabled),
    standbyModel: featureAllowed("standby_models") && draft.standbyEnabled ? draft.standbyModel || "" : "",
    gpuAssignment: featureAllowed("multi_gpu") ? normalizeGpuAssignment(draft.gpuAssignment) : String(primaryGpuIndex()),
  }, servers.length);
  servers.push(server);
  selectedServerId = server.id;
  persistServers();
  appendLog("INFO", server.name, server.id, `server added ${serverLabel(server)}`);
  closeAddDrawer({ focusButton: false });
  renderInstances();
  showToast(`${serverLabel(server)} added.`);
}

let uploadFolders = [];
let readonlyFolders = [];
let uploadJob = null;

function formatDataSize(bytes) {
  const value = Number(bytes) || 0;
  if (value < 1024) return `${value} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let size = value / 1024;
  let unit = units[0];
  for (let i = 0; i < units.length; i += 1) {
    unit = units[i];
    if (size < 1024 || i === units.length - 1) break;
    size /= 1024;
  }
  return `${size.toFixed(size >= 10 || unit === "KB" ? 1 : 2).replace(/\.0$/, "")} ${unit}`;
}

function isGgufFile(file) {
  if (!file || !file.name) return false;
  const name = file.name.split(/[/\\]/).pop() || "";
  if (!name || name.startsWith(".")) return false;
  const lower = name.toLowerCase();
  // v1.5.9c: image models and components (VAE / text encoders) are usually .safetensors.
  return lower.endsWith(".gguf") || lower.endsWith(".safetensors");
}

function isSafetensorsFile(file) {
  return Boolean(file?.name) && file.name.toLowerCase().endsWith(".safetensors");
}


const GGUF_MAGIC = [0x47, 0x47, 0x55, 0x46];
const GGUF_VERSIONS = new Set([1, 2, 3]);

async function peekSafetensorsHeader(file) {
  const reason = "Invalid .safetensors file: header does not match the safetensors format.";
  if (!file || file.size < 10) return { ok: false, reason };
  const view = new DataView(await file.slice(0, 9).arrayBuffer());
  const length = Number(view.getBigUint64(0, true));
  if (!(length >= 2 && length <= 100 * 1024 * 1024) || view.getUint8(8) !== 0x7b) return { ok: false, reason };
  return { ok: true };
}

async function peekGgufHeader(file) {
  if (isSafetensorsFile(file)) return peekSafetensorsHeader(file);
  if (!file || file.size < 24) {
    return { ok: false, reason: "Invalid GGUF file: header does not match GGUF format." };
  }
  const buffer = await file.slice(0, 16).arrayBuffer();
  const view = new DataView(buffer);
  for (let i = 0; i < 4; i += 1) {
    if (view.getUint8(i) !== GGUF_MAGIC[i]) {
      return { ok: false, reason: "Invalid GGUF file: header does not match GGUF format." };
    }
  }
  const version = view.getUint32(4, true);
  if (!GGUF_VERSIONS.has(version)) {
    return { ok: false, reason: "Invalid GGUF file: header does not match GGUF format." };
  }
  return { ok: true, version };
}

function collapseUploadCardIfIdle({ requireAwayFromLibrary = false } = {}) {
  if (uploadJob) return;
  if (requireAwayFromLibrary) {
    const current = document.querySelector("[data-tab][aria-selected='true']")?.dataset.tab;
    if (current === "models") return;
  }
  setCardOpen(document.getElementById("upload-card"), false, { remember: false });
}

function resetUploadPanel() {
  const input = document.getElementById("gguf-file");
  if (input) input.value = "";
  setUploadProgress({ idle: true });
}

function destinationLabel(folder) {
  const free = folder.free_human || (folder.free_bytes ? formatDataSize(folder.free_bytes) : "");
  return free ? `${folder.path} (${free} free)` : folder.path;
}

function fillUploadDestinations(payload) {
  uploadFolders = payload?.upload_folders || uploadFolders || [];
  readonlyFolders = payload?.readonly_folders || readonlyFolders || [];
  const select = document.getElementById("upload-folder");
  const note = document.getElementById("upload-readonly-note");
  if (!select) return;
  const previous = select.value === CHOOSE_CUSTOM_PATH ? (customUploadFolder?.path || "") : select.value;
  const destinations = [...uploadFolders];
  if (customUploadFolder && !destinations.some((folder) => folder.path === customUploadFolder.path)) {
    destinations.push(customUploadFolder);
  }
  select.replaceChildren();
  destinations.forEach((folder) => {
    const option = document.createElement("option");
    option.value = folder.path;
    option.textContent = destinationLabel(folder);
    select.append(option);
  });
  const choose = document.createElement("option");
  choose.value = CHOOSE_CUSTOM_PATH;
  choose.textContent = "Choose custom path…";
  select.append(choose);
  const preferred = destinations.find((folder) => folder.path === previous)
    || destinations.find((folder) => folder.path === customUploadFolder?.path)
    || destinations.find((folder) => folder.default_upload)
    || destinations[0];
  select.value = preferred?.path || CHOOSE_CUSTOM_PATH;
  if (!preferred) select.value = CHOOSE_CUSTOM_PATH;
  else select.value = preferred.path;
  select.disabled = Boolean(uploadJob);
  if (note) {
    if (readonlyFolders.length) {
      const names = readonlyFolders.map((folder) => folder.path).join(", ");
      note.textContent = `Read-only mounts such as ${names} are excluded from uploads. Use Browse… to pick a writable folder.`;
      note.hidden = false;
    } else {
      note.textContent = "";
      note.hidden = true;
    }
  }
}

function setUploadProgress({ received = 0, total = 0, speed = 0, idle = false, error = "" } = {}) {
  const shell = document.getElementById("upload-progress-shell");
  const label = document.getElementById("upload-progress-label");
  const bar = document.getElementById("upload-progress-bar");
  const speedLabel = document.getElementById("upload-speed-label");
  const percent = total > 0 ? Math.min(100, Math.round((received / total) * 100)) : 0;
  if (bar) {
    bar.style.setProperty("--progress", idle ? "0%" : `${percent}%`);
    bar.setAttribute("aria-valuenow", String(idle ? 0 : percent));
  }
  if (label) {
    if (idle) label.textContent = "Idle";
    else if (error) label.textContent = error;
    else label.textContent = `${percent}% · ${formatDataSize(received)} / ${formatDataSize(total)}`;
  }
  if (speedLabel) {
    speedLabel.textContent = !idle && speed > 0 ? `${(speed / (1024 * 1024)).toFixed(2)} MB/s` : "";
  }
  if (shell) {
    const inProgress = !idle && !error;
    const state = error ? "error" : idle ? "idle" : "uploading";
    shell.setAttribute("aria-label", `Upload progress, ${state}`);
    shell.classList.toggle("is-active", inProgress);
    shell.hidden = !inProgress;
  }
  if (uploadJob && !idle) {
    uploadJob.received = received;
    uploadJob.total = total;
    uploadJob.speed = speed;
    if (error) uploadJob.error = error;
  }
  refreshNotifications();
}

function setUploadBusy(busy) {
  const dropzone = document.getElementById("upload-dropzone");
  const choose = document.getElementById("upload-choose-btn");
  const select = document.getElementById("upload-folder");
  const cancel = document.getElementById("upload-cancel-btn");
  const fileInput = document.getElementById("gguf-file");
  dropzone?.classList.toggle("is-busy", busy);
  if (choose) choose.disabled = busy;
  if (select) select.disabled = busy;
  const browseBtn = document.getElementById("upload-browse-btn");
  if (browseBtn) browseBtn.disabled = busy;
  if (fileInput) fileInput.disabled = busy;
  if (cancel) cancel.hidden = !busy;
}

function parseUploadError(text, fallback) {
  if (!text) return fallback;
  try {
    const data = JSON.parse(text);
    const detail = data?.detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
    }
    return detail || data?.message || fallback;
  } catch {
    return text || fallback;
  }
}

function putUploadChunk(job, file, chunk, workerIndex) {
  return new Promise((resolve, reject) => {
    if (job.cancelled) {
      reject(new DOMException("Upload cancelled.", "AbortError"));
      return;
    }
    const xhr = new XMLHttpRequest();
    job.xhrs.push(xhr);
    xhr.open("PUT", `/api/models/uploads/${encodeURIComponent(job.uploadId)}/chunk?offset=${chunk.offset}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (event) => {
      job.inflight[workerIndex] = event.lengthComputable ? event.loaded : 0;
      const received = job.committedBytes + job.inflight.reduce((sum, value) => sum + value, 0);
      const elapsed = Math.max(0.001, (Date.now() - job.startedAt) / 1000);
      setUploadProgress({ received: Math.min(received, file.size), total: file.size, speed: received / elapsed });
    };
    xhr.onload = () => {
      job.inflight[workerIndex] = 0;
      const index = job.xhrs.indexOf(xhr);
      if (index >= 0) job.xhrs.splice(index, 1);
      if (xhr.status >= 200 && xhr.status < 300) {
        job.committedBytes += chunk.size;
        const elapsed = Math.max(0.001, (Date.now() - job.startedAt) / 1000);
        setUploadProgress({
          received: Math.min(job.committedBytes + job.inflight.reduce((sum, value) => sum + value, 0), file.size),
          total: file.size,
          speed: job.committedBytes / elapsed,
        });
        resolve();
        return;
      }
      reject(new Error(parseUploadError(xhr.responseText, xhr.statusText || "Upload chunk failed.")));
    };
    xhr.onerror = () => {
      job.inflight[workerIndex] = 0;
      reject(new Error("Network error while uploading a chunk."));
    };
    xhr.onabort = () => {
      job.inflight[workerIndex] = 0;
      reject(new DOMException("Upload cancelled.", "AbortError"));
    };
    xhr.send(file.slice(chunk.offset, chunk.offset + chunk.size));
  });
}

async function uploadChunksInParallel(job, file, chunkSize, concurrency) {
  const chunks = [];
  for (let offset = 0; offset < file.size; offset += chunkSize) {
    chunks.push({ offset, size: Math.min(chunkSize, file.size - offset) });
  }
  const workers = Math.max(1, Math.min(concurrency, chunks.length));
  job.inflight = Array.from({ length: workers }, () => 0);
  let next = 0;
  const runWorker = async (workerIndex) => {
    while (next < chunks.length) {
      if (job.cancelled) throw new DOMException("Upload cancelled.", "AbortError");
      const index = next;
      next += 1;
      await putUploadChunk(job, file, chunks[index], workerIndex);
    }
  };
  try {
    await Promise.all(Array.from({ length: workers }, (_, workerIndex) => runWorker(workerIndex)));
  } catch (error) {
    job.cancelled = true;
    (job.xhrs || []).slice().forEach((xhr) => {
      try { xhr.abort(); } catch { /* already finished */ }
    });
    throw error;
  }
}

async function cancelActiveUpload() {
  const job = uploadJob;
  if (!job) return;
  job.cancelled = true;
  job.controller.abort();
  (job.xhrs || []).splice(0).forEach((xhr) => {
    try {
      xhr.abort();
    } catch {
      /* already finished */
    }
  });
  if (job.uploadId) {
    try {
      await api(`/api/models/uploads/${encodeURIComponent(job.uploadId)}`, { method: "DELETE" });
    } catch {
      /* session may already be gone */
    }
  }
}

async function uploadGguf(file) {
  if (uploadJob) {
    showToast("An upload is already in progress.");
    return;
  }
  if (!isGgufFile(file)) {
    showToast("Only .gguf and .safetensors files can be uploaded.", "error");
    return;
  }
  const header = await peekGgufHeader(file);
  if (!header.ok) {
    showToast(header.reason, "error");
    resetUploadPanel();
    return;
  }
  const folder = document.getElementById("upload-folder")?.value;
  if (!folder || folder === CHOOSE_CUSTOM_PATH) {
    showToast("Choose a writable destination folder first.", "error");
    return;
  }
  const job = {
    cancelled: false,
    controller: new AbortController(),
    uploadId: "",
    startedAt: Date.now(),
    xhrs: [],
    inflight: [],
    committedBytes: 0,
    filename: file.name,
    folder,
    received: 0,
    total: file.size,
    speed: 0,
  };
  uploadJob = job;
  refreshNotifications();
  setCardOpen(document.getElementById("upload-card"), true, { remember: false });
  setUploadBusy(true);
  setUploadProgress({ received: 0, total: file.size });
  try {
    const started = await api("/api/models/uploads/init", {
      method: "POST",
      body: JSON.stringify({
        filename: file.name,
        size_bytes: file.size,
        target_folder: folder,
      }),
      signal: job.controller.signal,
    });
    job.uploadId = started.upload_id;
    const chunkSize = Number(started.chunk_size) || 32 * 1024 * 1024;
    const concurrency = Number(started.concurrency) || 4;
    await uploadChunksInParallel(job, file, chunkSize, concurrency);
    setUploadProgress({ received: file.size, total: file.size, speed: file.size / Math.max(0.001, (Date.now() - job.startedAt) / 1000) });
    showBusy("Please wait — finalising upload & updating model list…");
    let completed;
    try {
      completed = await api(`/api/models/uploads/${encodeURIComponent(job.uploadId)}/complete`, {
        method: "POST",
        signal: job.controller.signal,
      });
      if (completed?.models) libraryModels = completed.models;
      if (completed?.folders || completed?.upload_folders) {
        fillUploadDestinations(completed);
        if (completed.folders) {
          modelFolders = completed.folders;
          renderFolderTable();
        }
      }
      resetLibraryPager();
      renderLibraryTable();
      refreshModelSelects();
      renderStandbyTable();
      await refreshLibrary();
    } finally {
      hideBusy();
    }
    const name = completed?.model?.filename || file.name;
    resetUploadPanel();
    showToast("Upload finished", "success", name, { notify: true });
  } catch (error) {
    hideBusy();
    if (job.cancelled || error?.name === "AbortError") {
      resetUploadPanel();
      showToast("Upload cancelled.");
    } else {
      setUploadProgress({ received: 0, total: file.size, error: "Failed" });
      showToast(error.message || "Upload failed.", "error");
    }
  } finally {
    if (uploadJob === job) uploadJob = null;
    setUploadBusy(false);
    collapseUploadCardIfIdle({ requireAwayFromLibrary: true });
    refreshNotifications();
  }
}

function initUploadShell() {
  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("gguf-file");
  const choose = document.getElementById("upload-choose-btn");
  const cancel = document.getElementById("upload-cancel-btn");
  const uploadCard = document.getElementById("upload-card");
  if (uploadCard) bindCollapsible(uploadCard);
  if (!dropzone || !fileInput) return;

  const pickFile = () => {
    if (uploadJob) return;
    fileInput.click();
  };

  dropzone.addEventListener("click", (event) => {
    event.preventDefault();
    pickFile();
  });

  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      pickFile();
    }
  });

  choose?.addEventListener("click", (event) => {
    event.preventDefault();
    pickFile();
  });

  cancel?.addEventListener("click", (event) => {
    event.preventDefault();
    cancelActiveUpload();
  });

  ["dragenter", "dragover"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      if (!uploadJob) dropzone.classList.add("is-hover");
    });
  });

  dropzone.addEventListener("dragleave", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-hover");
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-hover");
    const file = event.dataTransfer?.files?.[0];
    if (file) uploadGguf(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) uploadGguf(file);
  });
}


function bindMultiGpuFields(panel, server) {
  const pro = featureAllowed("multi_gpu");
  panel.querySelectorAll("[data-pro-only]").forEach((badge) => { badge.hidden = pro; });
  const mainGpu = panel.querySelector("#instance-main-gpu");
  const split = panel.querySelector("#instance-tensor-split");
  const failover = panel.querySelector("#instance-failover");
  const fallback = panel.querySelector("#instance-fallback");
  const fallbackField = panel.querySelector("#instance-fallback-field");
  if (mainGpu) {
    mainGpu.value = String(Number.isInteger(server.mainGpu) ? server.mainGpu : -1);
    mainGpu.disabled = !pro;
    mainGpu.addEventListener("change", () => {
      const n = Math.round(Number(mainGpu.value));
      server.mainGpu = Number.isFinite(n) ? Math.max(-1, Math.min(63, n)) : -1;
      mainGpu.value = String(server.mainGpu);
      persistServers();
    });
  }
  if (split) {
    split.value = server.tensorSplit || "";
    split.disabled = !pro;
    split.addEventListener("change", () => {
      const clean = normalizeTensorSplit(split.value);
      if (split.value.trim() && !clean) {
        showToast("Tensor split must be numbers separated by commas, e.g. 3,1", "error");
        split.value = server.tensorSplit || "";
        return;
      }
      server.tensorSplit = clean;
      split.value = clean;
      persistServers();
    });
  }
  const syncFallback = () => {
    if (!fallback) return;
    fallback.replaceChildren(new Option("Standby model on this port", ""));
    servers.filter((item) => item.id !== server.id).forEach((item) => fallback.append(new Option(`${item.name} · :${item.port}`, item.id)));
    fallback.value = [...fallback.options].some((o) => o.value === server.fallbackServerId) ? server.fallbackServerId : "";
    if (fallbackField) fallbackField.hidden = !server.failover;
  };
  if (failover) {
    failover.checked = Boolean(server.failover) && pro;
    failover.disabled = !pro;
    failover.addEventListener("change", () => {
      server.failover = Boolean(failover.checked);
      persistServers();
      syncFallback();
    });
  }
  fallback?.addEventListener("change", () => {
    server.fallbackServerId = fallback.value;
    persistServers();
  });
  syncFallback();
}

function serverStartPayload(server) {
  const model = modelRecordFor(server);
  return {
    id: server.id,
    name: server.name,
    port: Number(server.port) || 1234,
    model: model?.path || server.model || "",
    model_name: model?.name || server.model || server.name,
    context: Number(server.context) || serverDefaults.context,
    layers: numberOr(server.layers, serverDefaults.layers),
    threads: Number(server.threads) || 0,
    ubatch_size: clampNumber(server.ubatchSize, 0, 65536, 0, true),
    temperature: Number(server.temperature) || 0.7,
    gpu_assignment: featureAllowed("multi_gpu") ? server.gpuAssignment : String(primaryGpuIndex()),
    extra_flags: server.extraFlags || "",
    power_limit_enabled: Boolean(server.powerLimitEnabled),
    power_limit: Number(server.powerLimit) || 0,
    detected_capabilities: capabilitiesForServer(server),
    enabled_capabilities: enabledCapabilitiesFor(server),
    standby_model: modelPathFor(server.standbyModel),
    standby_model_name: modelDisplayName(server.standbyModel),
    lan_bind: Boolean(server.lanBind),
    mmproj: normalizeMmprojChoice(server.mmproj),
    thinking: server.thinking !== false,
    thinking_budget: normalizeThinkingBudget(server.thinkingBudget),
    main_gpu: featureAllowed("multi_gpu") && Number.isInteger(server.mainGpu) ? server.mainGpu : -1,
    tensor_split: featureAllowed("multi_gpu") ? normalizeTensorSplit(server.tensorSplit) : "",
    failover: featureAllowed("failover") && Boolean(server.failover),
    fallback_server_id: featureAllowed("failover") && server.failover ? server.fallbackServerId || "" : "",
    parallel: clampNumber(server.parallelSlots, 0, 64, 0, true),
    second_slot: Boolean(server.secondSlot),
    second_slot_size: clampSecondSlotSize(server.secondSlotSize),
    rope_scaling: ["none", "linear", "yarn"].includes(server.ropeScaling) ? server.ropeScaling : "",
    rope_scale: clampNumber(server.ropeScale, 0, 64, 0),
    yarn_orig_ctx: clampNumber(server.yarnOrigCtx, 0, 1048576, 0, true),
    rope_freq_base: clampNumber(server.ropeFreqBase, 0, 1e10, 0),
    flash_attn: normalizeFlashAttn(server.flashAttn),
    ...speedStartFields(server),
    chat_template: normalizeChatTemplate(server.chatTemplate),
    chat_template_thinking: normalizeTemplateThinking(server.chatTemplateThinking),
    ...moeStartFields(server),
    ...clusterStartFields(server),
    kind: serverKind(server),
    ...(serverKind(server) === "diffusion" ? diffusionStartFields(server) : {}),
  };
}

/* ---- v1.5.6: MoE options (--cpu-moe / --n-cpu-moe / --moe-cache-mib / --moe-cache-cpu-share) ---- */
let moeFlagsPromise = null;

/* v1.6.1: engine switch, op offload (LDP-88), tensor overrides and n-gram lookup. */
function normalizeOverrideTensor(value) {
  const text = String(value ?? "").trim().slice(0, 512);
  return /^[^\s=,]+=[A-Za-z0-9_]+(?:,[^\s=,]+=[A-Za-z0-9_]+)*$/.test(text) ? text : "";
}

function speedStartFields(server) {
  if (serverKind(server) !== "llama") return {};
  return {
    op_offload: ["auto", "on", "off"].includes(server.opOffload) ? server.opOffload : "auto",
    override_tensor: normalizeOverrideTensor(server.overrideTensor),
    ngram_lookup: Boolean(server.ngramLookup),
    ngram_cache_dir: String(server.ngramCacheDir || "").trim(),
    engine: ["basalt", "strata", "qengine"].includes(server.engine) ? server.engine : "llama.cpp",
    strata_vision: server.strataVision || "off",
    strata_vram_reserve_by_gpu: server.strataVramReserveByGpu || {},
    strata_kv: server.strataKv || "int8",
    strata_layer_split: server.strataLayerSplit || "",
    strata_vram_reserve_mib: Number.isFinite(Number(server.strataVramReserve)) ? Number(server.strataVramReserve) : 700,
    strata_vram_reserve_later_mib: Number.isFinite(Number(server.strataVramReserveLater)) ? Number(server.strataVramReserveLater) : 700,
    strata_spec: server.strataSpec || "mtp",
    strata_tp: server.strataTp || "1",
    qengine_max_seqs: Number(server.qengineMaxSeqs) || 4,
    qengine_kv_bits: Number(server.qengineKvBits) || 8,
    qengine_small_vram: server.qengineSmallVram || "auto",
    cache_type_k_q8: Boolean(server.cacheTypeK),
    cache_type_v_q8: Boolean(server.cacheTypeV),
    spec_type: server.specType || "none",
    spec_draft_model: server.specDraft || "",
    spec_draft_n_max: clampNumber(server.specN, 0, 16, 3, true),
    spec_draft_gpu_layers: clampNumber(server.specLayers, 0, 999, 0, true),
    cache_reuse: clampNumber(server.cacheReuse, 0, 1048576, 0, true),
    llama_device: server.llamaDevice || "auto",
    idle_minutes: clampNumber(server.idleMinutes, 0, 10080, 0, true),
    follow_autotune: server.followAutotune !== false,
    second_slot: Boolean(server.secondSlot),
    second_slot_size: clampSecondSlotSize(server.secondSlotSize),
  };
}

let speedFlagsPromise = null;

function bindLaunchExtras(panel, server, { creating = false } = {}) {
  const wire = (selector, read, write) => {
    const node = panel.querySelector(selector);
    if (!node) return;
    read(node);
    node.addEventListener("change", () => {
      write(node);
      persistServers();
      panel.dispatchEvent(new CustomEvent("anvil:context-sync"));
    });
  };
  wire("#instance-ctk", (node) => { node.checked = Boolean(server.cacheTypeK); }, (node) => { server.cacheTypeK = node.checked; });
  wire("#instance-ctv", (node) => { node.checked = Boolean(server.cacheTypeV); }, (node) => {
    server.cacheTypeV = node.checked;
    if (node.checked && server.flashAttn !== "on") {
      server.flashAttn = "on";
      const flash = panel.querySelector("#instance-flash-attn");
      if (flash) flash.value = "on";
    }
  });
  wire("#instance-spec-type", (node) => { node.value = server.specType || "none"; }, (node) => { server.specType = node.value || "none"; });
  wire("#instance-spec-n", (node) => { node.value = String(server.specN || 3); }, (node) => { server.specN = Math.max(1, Math.min(16, Math.round(Number(node.value) || 3))); });
  wire("#instance-spec-layers", (node) => { node.value = String(server.specLayers || 0); }, (node) => { server.specLayers = Math.max(0, Math.round(Number(node.value) || 0)); });
  wire("#instance-cache-reuse", (node) => { node.value = String(server.cacheReuse || 0); }, (node) => { server.cacheReuse = Math.max(0, Math.round(Number(node.value) || 0)); });
  fillLlamaDeviceSelect(panel.querySelector("#instance-llama-device"), server.llamaDevice);
  wire("#instance-llama-device", (node) => { fillLlamaDeviceSelect(node, server.llamaDevice); }, (node) => { server.llamaDevice = node.value || "auto"; });
  wire("#instance-idle", (node) => { node.value = String(server.idleMinutes || 0); }, (node) => { server.idleMinutes = Math.max(0, Math.round(Number(node.value) || 0)); });
  const draft = panel.querySelector("#instance-spec-draft");
  if (draft) {
    draft.replaceChildren(new Option("Auto (mtp sidecar)", ""));
    libraryModels.filter((model) => model.draft || model.role === "draft").forEach((model) => {
      draft.append(new Option(`Draft · ${model.name}`, model.path || model.id));
    });
    draft.value = server.specDraft || "";
    draft.addEventListener("change", () => { server.specDraft = draft.value; persistServers(); });
  }
  panel.querySelector("#instance-autotune")?.addEventListener("click", async () => {
    const model = modelRecordFor(server);
    const status = panel.querySelector("#instance-autotune-status");
    if (!model?.path) {
      if (status) status.textContent = "Pick a model first.";
      return;
    }
    try {
      const data = await api("/api/autotune/estimate", { method: "POST", body: JSON.stringify({ model: model.path, server_id: server.id }) });
      const est = data.estimate || {};
      server.layers = Number(est.layers) || 0;
      server.moeNCpu = Number(est.n_cpu_moe) || 0;
      server.cacheTypeK = Boolean(est.cache_type_k_q8);
      server.followAutotune = true;
      persistServers();
      if (status) status.textContent = `Estimate: ${server.layers} GPU layers, n-cpu-moe ${server.moeNCpu}${est.llama_fit ? " (llama.cpp --fit is available)" : ""}.`;
      const job = await api("/api/autotune/start", { method: "POST", body: JSON.stringify({ model: model.path, server_id: server.id }) });
      const jobId = job.job?.id;
      if (status) status.textContent = (job.job?.log || []).slice(-1)[0] || "Live test started.";
      if (!jobId) return;
      for (let attempt = 0; attempt < 40; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 3000));
        const cur = await api(`/api/autotune/jobs/${jobId}`);
        const live = cur.job || {};
        if (status) status.textContent = (live.log || []).slice(-1)[0] || "Testing…";
        if (live.status === "done") {
          const best = live.saved?.values;
          if (best) {
            server.layers = Number(best.layers) || 0;
            server.moeNCpu = Number(best.n_cpu_moe) || 0;
            persistServers();
          }
          if (status) status.textContent = (live.log || []).slice(-1)[0] || "Auto-tune finished.";
          break;
        }
      }
    } catch (error) {
      if (status) status.textContent = error.message || "Auto-tune failed.";
    }
  });
}

function bindSpeedControls(panel, server) {
  const box = panel.querySelector("#instance-speed-section");
  if (!box) return;
  const engine = panel.querySelector("#instance-engine");
  const engineHint = panel.querySelector("#instance-engine-hint");
  const basaltRow = panel.querySelector("#instance-basalt-row");
  const basaltBtn = panel.querySelector("#instance-basalt-install");
  const basaltStatus = panel.querySelector("#instance-basalt-status");
  const op = box.querySelector("#instance-op-offload");
  const ot = box.querySelector("#instance-override-tensor");
  const ngram = box.querySelector("#instance-ngram");
  const ngramDir = box.querySelector("#instance-ngram-dir");
  const ngramDirField = box.querySelector("#instance-ngram-dir-field");
  const hint = box.querySelector("#instance-speed-hint");
  engine.value = ["basalt", "strata", "qengine"].includes(server.engine) ? server.engine : "llama.cpp";
  op.value = ["auto", "on", "off"].includes(server.opOffload) ? server.opOffload : "auto";
  ot.value = server.overrideTensor || "";
  ngram.checked = Boolean(server.ngramLookup);
  ngramDir.value = server.ngramCacheDir || "";
  let basaltTimer = null;
  const showBasalt = async () => {
    clearTimeout(basaltTimer);
    const chosen = engine.value;
    const isBasalt = chosen === "basalt";
    const isStrata = chosen === "strata";
    const isQengine = chosen === "qengine";
    const extra = isBasalt || isStrata || isQengine;
    basaltRow.hidden = !extra;
    panel.querySelector("#instance-strata-fields").hidden = !isStrata;
    panel.querySelector("#instance-qengine-fields").hidden = !isQengine;
    const tpFieldNow = panel.querySelector("#instance-strata-tp-field");
    if (tpFieldNow) tpFieldNow.hidden = !isStrata;
    if (isStrata) applyStrataReserveLock(panel, true, "q4-lite takes one VRAM reserve. Per-card values are not passed to this engine.");
    box.querySelectorAll("#instance-op-offload, #instance-override-tensor, #instance-ngram").forEach((el) => { el.disabled = extra; });
    engineHint.textContent = isBasalt ? "Basalt runs .basalt model packs only; cluster splitting, MoE and template options are llama.cpp only."
      : isStrata ? "Strata runs supported MoE families. Prepare the model before the first start."
      : isQengine ? "QEngine needs compute capability 8.6 or newer and binds to loopback; Anvil enforces API keys."
      : "";
    applyEngineOptionVisibility(panel, chosen);
    if (!extra) return;
    if (isStrata || isQengine) {
      try {
        const statusQuery = chosen === "strata"
          ? `?server_id=${encodeURIComponent(server.id || "")}&model=${encodeURIComponent(server.model || "")}`
          : "";
        const st = await api(`/api/engines/${chosen}/status${statusQuery}`);
        const job = st.job || {};
        const engineName = chosen === "qengine" ? "QEngine" : "Strata";
        if (chosen === "strata" && st.engine_choice === "build") {
          basaltBtn.textContent = "Build Strata for this machine";
          basaltBtn.dataset.build = "1";
        } else {
          basaltBtn.textContent = st.installed ? `Reinstall / update ${engineName}` : `Install ${engineName}`;
          basaltBtn.dataset.build = "";
        }
        basaltBtn.disabled = job.state === "running" || st.engine_choice === "unsupported" || !(st.can_install ?? st.ok);
        if (chosen === "strata" && st.engine_reason) engineHint.textContent = st.engine_reason;
        const advancedVisible = chosen === "strata" && st.engine_choice === "prebuilt" && st.source_build;
        if (chosen === "strata" && (st.engine_choice === "build" || advancedVisible) && (st.missing_tools || []).length) {
          engineHint.textContent = `${st.engine_reason || engineHint.textContent} Missing: ${st.missing_tools.join(", ")}.`.trim();
        }
        const advanced = panel.querySelector("#instance-strata-build");
        if (advanced) advanced.hidden = !(chosen === "strata" && st.engine_choice === "prebuilt" && st.source_build);
        const cancelBtn = panel.querySelector("#instance-engine-cancel");
        if (cancelBtn) cancelBtn.hidden = !(chosen === "strata" && job.state === "running");
        const uninstall = panel.querySelector("#instance-engine-uninstall");
        if (uninstall) uninstall.hidden = !st.installed;
        const cards = (st.gpus || []).map((g) => `${g.name} (sm_${Math.round(Number(g.compute_cap || 0) * 10)})`).join(", ");
        if (isQengine && cards) engineHint.textContent = `QEngine needs compute capability 8.6 or newer. This host has ${cards}.`;
        if (isStrata && cards) engineHint.textContent = `Strata runs supported MoE families on ${cards}. Prepare the model before the first start.`;
        if (isStrata && !(st.gpus || []).length) engineHint.textContent = (st.problems || []).join(" ") || "No NVIDIA GPU was found.";
        if (isStrata && st.prepare_again) engineHint.textContent = `${engineHint.textContent} ${st.prepare_again}`.trim();
        if (isStrata && st.cuda_tools_note && (st.engine_choice === "build" || advancedVisible)) {
          engineHint.textContent = `${engineHint.textContent} ${st.cuda_tools_note}`.trim();
        }
        const logEl = panel.querySelector("#instance-engine-log");
        if (logEl) {
          logEl.hidden = !(job.log || []).length;
          logEl.textContent = (job.log || []).slice(-20).join("\n");
        }
        if (job.state === "running") {
          basaltStatus.textContent = `${job.stage || "Installing"}… ${job.progress || 0}% · needs about ${Math.round((st.disk_needed_bytes || 0) / 1e6)} MB`;
          basaltTimer = setTimeout(showBasalt, 1500);
        } else if (job.state === "error") {
          basaltStatus.textContent = `Install failed: ${job.error || "unknown error"}`;
        } else if (!st.ok) {
          basaltStatus.textContent = (st.problems || []).join(" ");
        } else {
          basaltStatus.textContent = st.installed ? `${engineName} ${st.version || ""} installed. Licence: ${st.licence || ""}` : `This host can run ${engineName}. Licence: ${st.licence || ""}. Disk needed about ${Math.round((st.disk_needed_bytes || 0) / 1e6)} MB.`;
        }
        const visionHint = panel.querySelector("#instance-strata-vision-hint");
        const visionBoxNow = panel.querySelector("#instance-strata-vision");
        if (visionHint) {
          const reason = st.vision?.reason || (st.vision_available === false ? "This Strata install has no strata-vision, so Vision cannot read images." : "");
          visionHint.hidden = chosen !== "strata";
          visionHint.textContent = reason
            ? `${reason} Uses extra VRAM. Takes effect after a server restart.`
            : "Uses extra VRAM. Takes effect after a server restart.";
        }
        if (visionBoxNow && chosen === "strata" && st.vision_available === false) {
          visionBoxNow.disabled = true;
        } else if (visionBoxNow) {
          visionBoxNow.disabled = false;
        }
        const later = panel.querySelector("#instance-strata-vram-later")?.closest("label");
        const q4 = chosen === "strata" && strataGeometryIsQ4(st);
        if (later) later.hidden = q4;
        if (chosen === "strata" && Array.isArray(st.gpus) && st.gpus.length >= 2) {
          fillStrataReserveCards(panel, server, st.gpus);
        }
        applyStrataReserveLock(panel, q4, st.vram_reserve_note || "");
        const tpField = panel.querySelector("#instance-strata-tp-field");
        if (tpField) tpField.hidden = chosen !== "strata";
        const tpHint = panel.querySelector("#instance-strata-tp-hint");
        if (tpHint && chosen === "strata" && st.tp_supported === false) {
          tpHint.textContent = "Default Off. This Strata build does not list --tp, so Anvil passes STRATA_TP=1. Auto and 2 stay available for a build that lists --tp.";
        }
        applyEngineOptionVisibility(panel, chosen);
      } catch (error) {
        basaltStatus.textContent = error.message || `Could not read the ${chosen} status.`;
      }
      return;
    }
    try {
      const st = await api("/api/basalt/status");
      const job = st.job || {};
      basaltBtn.textContent = st.installed ? "Reinstall / update Basalt" : "Install Basalt";
      basaltBtn.disabled = job.state === "running";
      if (job.state === "running") {
        basaltStatus.textContent = `${job.stage || "Installing"}… ${job.progress || 0}%`;
        basaltTimer = setTimeout(showBasalt, 1500);
      } else if (job.state === "error") {
        basaltStatus.textContent = `Install failed: ${job.error || "unknown error"}`;
      } else if (!st.ok) {
        basaltStatus.textContent = (st.problems || []).join(" ");
      } else {
        basaltStatus.textContent = st.installed ? `Basalt ${st.version || ""} installed.` : "This host can run Basalt.";
      }
    } catch (error) {
      basaltStatus.textContent = error.message || "Could not read the Basalt status.";
    }
  };
  panel.querySelector("#instance-engine-cancel")?.addEventListener("click", () => {
    api("/api/engines/strata/cancel", { method: "POST" }).then(showBasalt).catch(() => {});
  });
  panel.querySelector("#instance-strata-build")?.addEventListener("click", async () => {
    try {
      await api("/api/engines/strata/install?source_build=true", { method: "POST" });
      showBasalt();
    } catch (error) {
      basaltStatus.textContent = error.message || "Could not start the build.";
    }
  });
  basaltBtn.addEventListener("click", async () => {
    try {
      const chosen = engine.value;
      if (chosen === "strata" || chosen === "qengine") {
        const build = chosen === "strata" && (basaltBtn.dataset.build === "1" || basaltBtn.dataset.advanced === "1");
        await api(`/api/engines/${chosen}/install${build ? "?source_build=true" : ""}`, { method: "POST" });
      } else {
        await api("/api/basalt/install", { method: "POST" });
      }
      showBasalt();
    } catch (error) {
      basaltStatus.textContent = error.message || "Could not start the install.";
    }
  });
  engine.addEventListener("change", () => {
    server.engine = ["basalt", "strata", "qengine"].includes(engine.value) ? engine.value : "llama.cpp";
    persistServers();
    showBasalt();
    panel.dispatchEvent(new Event("anvil:second-slot-sync"));
    renderCustomPresetChips(panel, server);
  });
  panel.querySelector("#instance-engine-uninstall")?.addEventListener("click", async () => {
    const chosen = engine.value;
    if (chosen !== "strata" && chosen !== "qengine") return;
    try {
      let url = `/api/engines/${chosen}/uninstall`;
      if (chosen === "strata") {
        const packs = await api("/api/engines/strata/packs");
        if (packs.bytes) {
          const mb = (packs.bytes / (1024 * 1024)).toFixed(1);
          if (window.confirm(`Prepared Strata model packs use ${mb} MiB in ${packs.path}. Delete those packs too? Cancel keeps the packs and removes only the engine.`)) {
            url += "?delete_packs=true";
          }
        }
      }
      await api(url, { method: "POST" });
      showBasalt();
    } catch (error) {
      basaltStatus.textContent = error.message || "Could not uninstall.";
    }
  });
  panel.querySelector("#instance-strata-prepare")?.addEventListener("click", async () => {
    const status = panel.querySelector("#instance-strata-prepare-status");
    const gb = (bytes) => {
      const n = Number(bytes);
      return Number.isFinite(n) && n > 0 ? `${(n / 1e9).toFixed(1)} GB` : "";
    };
    const watchPrepare = async () => {
      for (let i = 0; i < 400; i += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        let st;
        try {
          st = await api("/api/engines/strata/status");
        } catch {
          continue;
        }
        const job = st?.prepare || {};
        if (!status || !status.isConnected) return;
        if (job.state === "running") {
          status.textContent = `${job.stage || "Preparing model"}…`;
          continue;
        }
        if (job.state === "error") status.textContent = `Prepare failed: ${job.error || "unknown error"}`;
        else if (job.state === "done") status.textContent = "Model prepared. You can start the server.";
        return;
      }
    };
    try {
      const picked = server.model || panel.querySelector("#instance-model")?.value || "";
      const model = modelPathFor(picked) || picked;
      const body = JSON.stringify({
        model, context: server.context, strata_vision: server.strataVision, strata_kv: server.strataKv, strata_spec: server.strataSpec,
      });
      const plan = await api("/api/engines/strata/import-plan", { method: "POST", body });
      if (plan.ok === false) {
        if (status) status.textContent = plan.detail || "Could not prepare this model.";
        return;
      }
      const need = gb(plan.disk_needed_bytes) || "not reported by Strata";
      const free = gb(plan.disk_free_bytes) || "unknown";
      const fileName = String(plan.path || model || "").split(/[\\/]/).pop();
      const about = [fileName, plan.family ? `family ${plan.family}` : "", plan.architecture ? `architecture ${plan.architecture}` : ""].filter(Boolean).join(", ");
      const lines = [];
      if (plan.warning) lines.push(`Warning: ${plan.warning}`);
      if (plan.note) lines.push(plan.note);
      if (about) lines.push(`Model: ${about}`);
      lines.push(`Disk needed: ${need}. Free: ${free}.`);
      const text = lines.join("\n");
      if (status) status.textContent = text;
      if (!window.confirm(`Prepare this model with Strata?\n\n${text}`)) return;
      await api("/api/engines/strata/prepare", { method: "POST", body });
      if (status) status.textContent = "Prepare started.";
      watchPrepare();
    } catch (error) {
      if (status) status.textContent = error.message || "Could not prepare the model.";
    }
  });
  const bindEngineField = (selector, key, read) => {
    const node = panel.querySelector(selector);
    if (!node) return;
    node.value = read();
    node.addEventListener("change", () => {
      server[key] = node.type === "number" ? Number(node.value) : node.value;
      persistServers();
    });
  };
  bindEngineField("#instance-strata-vram", "strataVramReserve", () => String(server.strataVramReserve ?? 700));
  bindEngineField("#instance-strata-vram-later", "strataVramReserveLater", () => String(server.strataVramReserveLater ?? 700));
  const visionBox = panel.querySelector("#instance-strata-vision");
  if (visionBox) {
    visionBox.checked = ["gpu", "cpu", "yes", "on"].includes(String(server.strataVision || "off"));
    visionBox.addEventListener("change", () => {
      server.strataVision = visionBox.checked ? "gpu" : "off";
      persistServers();
    });
  }
  fillStrataReserveCards(panel, server);
  if ((server.engine || "") === "strata") {
    applyStrataReserveLock(panel, true, "q4-lite takes one VRAM reserve. Per-card values are not passed to this engine.");
  }
  bindEngineField("#instance-strata-kv", "strataKv", () => server.strataKv || "int8");
  bindEngineField("#instance-strata-split", "strataLayerSplit", () => server.strataLayerSplit || "");
  bindEngineField("#instance-strata-spec", "strataSpec", () => server.strataSpec || "mtp");
  bindEngineField("#instance-strata-tp", "strataTp", () => server.strataTp || "1");
  bindEngineField("#instance-qengine-seqs", "qengineMaxSeqs", () => String(server.qengineMaxSeqs ?? 4));
  bindEngineField("#instance-qengine-kv", "qengineKvBits", () => String(server.qengineKvBits ?? 8));
  bindEngineField("#instance-qengine-small", "qengineSmallVram", () => server.qengineSmallVram || "auto");
  op.addEventListener("change", () => {
    server.opOffload = op.value;
    persistServers();
  });
  ot.addEventListener("change", () => {
    const value = ot.value.trim();
    const clean = normalizeOverrideTensor(value);
    if (value && !clean) {
      hint.textContent = "Tensor overrides look like PATTERN=BUFFER, e.g. exps=CPU (comma separated, no spaces).";
      return;
    }
    server.overrideTensor = clean;
    ot.value = clean;
    hint.textContent = "Applies on next start.";
    persistServers();
  });
  const syncNgram = () => { ngramDirField.hidden = !ngram.checked; };
  ngram.addEventListener("change", () => {
    server.ngramLookup = ngram.checked;
    syncNgram();
    persistServers();
  });
  ngramDir.addEventListener("change", () => {
    server.ngramCacheDir = ngramDir.value.trim();
    persistServers();
  });
  syncNgram();
  showBasalt();
  if (!speedFlagsPromise) speedFlagsPromise = api("/api/moe/speed-flags").catch(() => null);
  speedFlagsPromise.then((support) => {
    if (!support || !support.known) return;
    const notes = [];
    if (!support.no_op_offload) notes.push("this llama.cpp core has no --no-op-offload");
    if (!support.override_tensor) notes.push("no -ot");
    if (support.ngram && !support.ngram.supported) notes.push("no n-gram lookup (update the core)");
    hint.textContent = notes.length ? `Applies on next start. Note: ${notes.join("; ")}.` : "Applies on next start.";
  });
}

function moeFlagSupport({ refresh = false } = {}) {
  if (!moeFlagsPromise || refresh) moeFlagsPromise = api("/api/moe/flags").catch(() => null);
  return moeFlagsPromise;
}

function isMoeModel(model) {
  if (!model) return false;
  return capabilityList(model).includes("MoE") || Number(model.expert_count) > 1;
}

function moeStartFields(server) {
  if (serverKind(server) !== "llama") return {};
  const share = Number(server.moeCacheCpuShare);
  return {
    cpu_moe: Boolean(server.moeCpu),
    n_cpu_moe: server.moeCpu ? 0 : clampNumber(server.moeNCpu, 0, 4096, 0, true),
    moe_cache_mib: clampNumber(server.moeCacheMib, 0, 1048576, 0, true),
    moe_cache_cpu_share: Number.isFinite(share) && share >= 0 ? Math.min(1, share) : -1,
  };
}

function bindMoeControls(panel, server, { creating = false } = {}) {
  const box = panel.querySelector("#instance-moe-fieldset");
  if (!box) return;
  const cpu = box.querySelector("#instance-cpu-moe");
  const ncpu = box.querySelector("#instance-n-cpu-moe");
  const mib = box.querySelector("#instance-moe-cache-mib");
  const share = box.querySelector("#instance-moe-cache-share");
  const hint = box.querySelector("#instance-moe-hint");
  const tuneBtn = box.querySelector("#moe-tune-btn");
  const cancelBtn = box.querySelector("#moe-tune-cancel");
  const applyBtn = box.querySelector("#moe-tune-apply");
  const status = box.querySelector("#moe-tune-status");
  const log = box.querySelector("#moe-tune-log");
  let support = null;
  let pollTimer = null;
  let recommended = null;

  const fill = () => {
    if (cpu) cpu.checked = Boolean(server.moeCpu);
    if (ncpu) {
      ncpu.value = server.moeNCpu ? String(server.moeNCpu) : "";
      ncpu.disabled = Boolean(server.moeCpu) || support?.flags?.n_cpu_moe?.supported === false;
    }
    if (mib) mib.value = server.moeCacheMib ? String(server.moeCacheMib) : "";
    if (share) share.value = Number(server.moeCacheCpuShare) >= 0 ? String(server.moeCacheCpuShare) : "";
  };

  const applySupport = () => {
    const notes = [];
    Object.entries(support?.flags || {}).forEach(([key, info]) => {
      const field = box.querySelector(`[data-moe-flag="${key}"]`);
      const input = field?.querySelector("input");
      const unsupported = info.supported === false;
      field?.classList.toggle("is-unsupported", unsupported || !info.usable);
      if (input && unsupported) input.disabled = true;
      if (field) field.title = info.hint || "";
      if (info.hint && !notes.includes(info.hint)) notes.push(info.hint);
    });
    if (hint) {
      const base = "Keeps the big expert weights in system RAM so the rest fits on the GPU; the cache keeps the most used experts in VRAM. Applies on next start.";
      const core = support?.version ? ` Core: ${support.version}.` : support && !support.detected ? " Could not read llama-server --help; all options are shown." : "";
      hint.textContent = `${base}${core}${notes.length ? ` ${notes.join(" ")}` : ""}`;
    }
    if (tuneBtn) {
      const reason = creating
        ? "Save this server first."
        : !support?.gpu
          ? "Needs a GPU (the cache lives in VRAM)."
          : support?.flags?.moe_cache_mib?.supported === false
            ? "Update llama.cpp first."
            : "";
      tuneBtn.disabled = Boolean(reason);
      tuneBtn.title = reason || "Runs llama.cpp's scripts/moe-cache-tune.py (6 short llama-server runs, a few minutes) and recommends --moe-cache-mib / --moe-cache-cpu-share.";
      if (status && reason && !pollTimer) status.textContent = `Tune MoE cache: ${reason}`;
    }
  };

  const sync = () => {
    const show = serverKind(server) === "llama" && isMoeModel(modelRecordFor(server));
    box.hidden = !show;
    fill();
  };

  const save = () => {
    persistServers();
    if (!creating) {
      const state = runtimeFor(server.id).status;
      if (state === "running" || state === "loading") showToast(`Restart ${server.name} to apply MoE options.`, "info", "", { notify: false });
    }
  };
  cpu?.addEventListener("change", () => {
    server.moeCpu = Boolean(cpu.checked);
    fill();
    save();
  });
  ncpu?.addEventListener("change", () => {
    server.moeNCpu = clampNumber(ncpu.value, 0, 4096, 0, true);
    fill();
    save();
  });
  mib?.addEventListener("change", () => {
    server.moeCacheMib = clampNumber(mib.value, 0, 1048576, 0, true);
    fill();
    save();
  });
  share?.addEventListener("change", () => {
    server.moeCacheCpuShare = share.value === "" ? -1 : clampNumber(share.value, 0, 1, -1);
    fill();
    save();
  });

  const renderJob = (job) => {
    const state = job?.state || "idle";
    if (log) {
      const lines = Array.isArray(job?.log) ? job.log.slice(-40) : [];
      log.hidden = !lines.length;
      log.textContent = lines.join("\n");
      log.scrollTop = log.scrollHeight;
    }
    if (cancelBtn) cancelBtn.hidden = state !== "running";
    if (tuneBtn && state === "running") tuneBtn.disabled = true;
    recommended = state === "done" && job?.result?.kind === "recommended" ? job.result : null;
    if (applyBtn) applyBtn.hidden = !recommended;
    if (!status) return;
    if (state === "running") status.textContent = "Tuning… llama-server starts 6 times; this takes a few minutes.";
    else if (recommended) status.textContent = `Recommended: --moe-cache-mib ${recommended.moe_cache_mib} --moe-cache-cpu-share ${recommended.moe_cache_cpu_share} (≈${recommended.tokens_per_sec} t/s).`;
    else if (state === "done" && job?.result?.kind === "all-fit") status.textContent = job.result.message;
    else if (state === "error") status.textContent = `Tuning failed: ${job.error || "see the output below"}`;
    else if (state === "cancelled") status.textContent = "Tuning cancelled.";
  };

  const poll = async () => {
    clearTimeout(pollTimer);
    pollTimer = null;
    if (!panel.isConnected) return;
    try {
      const job = await api(`/api/moe/tune/${encodeURIComponent(server.id)}`);
      renderJob(job);
      if (job?.state === "running") pollTimer = setTimeout(poll, 3000);
      else applySupport();
    } catch {
      /* offline: try again later */
      pollTimer = setTimeout(poll, 6000);
    }
  };

  tuneBtn?.addEventListener("click", async () => {
    if (!window.confirm("Tune the MoE cache now? The tuner starts llama-server 6 times with this model (a few minutes) and recommends --moe-cache-mib / --moe-cache-cpu-share. Stop this server first.")) return;
    try {
      const job = await api(`/api/moe/tune/${encodeURIComponent(server.id)}`, {
        method: "POST",
        body: JSON.stringify({
          model: modelPathFor(server.model),
          context: Number(server.context) || 4096,
          threads: Number(server.threads) || 0,
          cpu_moe: Boolean(server.moeCpu) || !Number(server.moeNCpu),
          n_cpu_moe: server.moeCpu ? 0 : clampNumber(server.moeNCpu, 0, 4096, 0, true),
          extra_flags: server.extraFlags || "",
        }),
      });
      renderJob(job);
      pollTimer = setTimeout(poll, 2000);
    } catch (error) {
      if (status) status.textContent = error.message || "Could not start the tuner.";
    }
  });
  cancelBtn?.addEventListener("click", async () => {
    try {
      renderJob(await api(`/api/moe/tune/${encodeURIComponent(server.id)}/cancel`, { method: "POST", body: "{}" }));
    } catch {
      /* ignore */
    }
  });
  applyBtn?.addEventListener("click", () => {
    if (!recommended) return;
    server.moeCacheMib = recommended.moe_cache_mib;
    server.moeCacheCpuShare = recommended.moe_cache_cpu_share;
    if (!server.moeCpu && !server.moeNCpu) server.moeCpu = true;
    fill();
    save();
    showToast("MoE cache settings applied.", "success", `--moe-cache-mib ${server.moeCacheMib} --moe-cache-cpu-share ${server.moeCacheCpuShare}`, { notify: false });
  });

  panel.addEventListener("anvil:context-sync", sync);
  sync();
  moeFlagSupport().then((data) => {
    support = data;
    fill();
    applySupport();
  });
  if (!creating) poll();
}

function diffusionStartFields(server) {
  const fields = normalizeDiffusionFields(server);
  const payload = {
    sd_steps: fields.sdSteps,
    sd_cfg_scale: fields.sdCfgScale,
    sd_width: fields.sdWidth,
    sd_height: fields.sdHeight,
    sd_sampler: fields.sdSampler,
    sd_negative_prompt: fields.sdNegativePrompt,
    sd_seed: fields.sdSeed,
    sd_model_mode: fields.sdModelMode,
    sd_lora_dir: fields.sdLoraDir,
    sd_clip_skip: fields.sdClipSkip,
  };
  SD_COMPANIONS.forEach(([key, apiKey]) => {
    payload[apiKey] = fields[key] || "";
  });
  return payload;
}

const lastRuntimeStatus = {};

function announceRuntimeChange(item) {
  const prev = lastRuntimeStatus[item.id];
  const next = item.status || "stopped";
  lastRuntimeStatus[item.id] = next;
  if (prev === undefined || prev === next) return;
  const name = item.name || item.id;
  if (next === "running") notifyOnly(`${name} started`, "success", item.model_name || "");
  else if (next === "error") notifyOnly(`${name} stopped with an error`, "error", item.error || "");
  else if (next === "stopped" && (prev === "running" || prev === "loading")) notifyOnly(`${name} stopped`, "info");
}

function applyRuntimeMap(payload) {
  const map = {};
  (payload?.servers || []).forEach((item) => {
    if (item?.id) {
      map[item.id] = item;
      announceRuntimeChange(item);
    }
    const local = servers.find((server) => server.id === item.id);
    if (local && item.enabled_capabilities) {
      local.enabledCapabilities = {
        ...enabledCapabilitiesFor(local),
        ...item.enabled_capabilities,
      };
    }
  });
  serverRuntimes = map;
  applyServerLeds(serverRuntimes, servers);
}

/* v1.5.10e: cluster (RPC) load feedback — stage, per-worker upload size, speed and time left. */
function formatLoadBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  return `${Math.round(n / (1024 * 1024)).toLocaleString()} MB`;
}

function formatLoadEta(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  if (s >= 3600) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  if (s >= 60) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  return `${s}s`;
}

function renderLoadDetail(load, runtime) {
  const detail = load?.querySelector(".instance-load-detail");
  if (!detail) return;
  const info = runtime && runtime.load;
  const status = runtime?.status || "stopped";
  const show = status === "loading" && info && info.rpc && Array.isArray(info.workers) && info.workers.length;
  if (!show) {
    detail.hidden = true;
    detail.replaceChildren();
    load.classList.remove("is-stalled");
    return;
  }
  detail.hidden = false;
  load.classList.toggle("is-stalled", !!info.stalled);
  const rows = [];
  if (info.stalled) {
    const warn = document.createElement("div");
    warn.className = "instance-load-warn";
    warn.textContent = "No data has moved to a worker for 30 seconds. The worker may be busy, offline or its network link may have dropped. It will carry on if it recovers.";
    rows.push(warn);
  }
  info.workers.forEach((worker) => {
    const line = document.createElement("div");
    line.className = `instance-load-worker is-${worker.state || "waiting"}`;
    const name = document.createElement("strong");
    name.textContent = worker.name || worker.endpoint;
    const text = document.createElement("span");
    const parts = [];
    if (worker.state === "cached") {
      parts.push("already on the worker (cache) — little to send");
    } else if (worker.state === "waiting") {
      parts.push("waiting to connect");
    } else if (info.tracking === false) {
      parts.push("upload size not available on this host");
    } else {
      const bound = worker.expected_exact ? "" : "up to ";
      parts.push(worker.expected ? `${formatLoadBytes(worker.sent)} of ${bound}${formatLoadBytes(worker.expected)}` : `${formatLoadBytes(worker.sent)} sent`);
      if (worker.rate > 0) parts.push(`${(worker.rate / (1024 * 1024)).toFixed(1)} MB/s`);
      if (worker.eta != null && worker.expected_exact) parts.push(`${formatLoadEta(worker.eta)} left`);
      else if (worker.eta != null) parts.push(`under ${formatLoadEta(worker.eta)} left`);
      if (worker.state === "done") parts.push("sent");
      if (worker.state === "stalled") parts.push("stalled");
    }
    text.textContent = parts.join(" · ");
    line.append(name, text);
    rows.push(line);
  });
  detail.replaceChildren(...rows);
}

function updateServerLoadDom(serverId) {
  const block = document.querySelector(`.instance-block[data-server-id="${CSS.escape(serverId)}"]`);
  if (!block) return false;
  const runtime = runtimeFor(serverId);
  const status = runtime.status || "stopped";
  const load = block.querySelector(".instance-load");
  const fill = block.querySelector(".instance-load-fill");
  const label = block.querySelector(".instance-load-label");
  const pct = Math.max(0, Math.min(100, Number(runtime.progress) || 0));
  if (load) load.hidden = status !== "loading";
  if (fill) fill.style.setProperty("--progress", `${pct}%`);
  if (label) {
    label.textContent = runtime.status_text || (status === "loading" ? `Loading… ${pct}%` : "");
  }
  renderLoadDetail(load, runtime);
  return true;
}

function refreshServerRowCapabilities(serverId) {
  const server = servers.find((item) => item.id === serverId);
  const row = document.querySelector(`.instance-row[data-server-id="${CSS.escape(serverId)}"]`);
  if (!server || !row) return;
  const iconCol = row.querySelector(".instance-icon-col");
  const existing = iconCol?.querySelector(".cap-icons");
  const next = makeCapabilityIcons(capabilitiesForServer(server), server);
  if (existing) existing.replaceWith(next);
  const radarSlot = row.querySelector(".instance-radar-slot");
  if (radarSlot) {
    radarSlot.replaceChildren();
    radarSlot.append(serverRadarBadge(server));
  }
  const kvSlot = row.querySelector(".instance-kv-slot");
  if (kvSlot) {
    kvSlot.replaceChildren();
    const nextKv = makeKvCacheIcon(server);
    if (nextKv) kvSlot.append(nextKv);
  }
}

async function pullServerRuntimes({ render = false } = {}) {
  const payload = await api("/api/servers");
  applyRuntimeMap(payload);
  if (render) {
    renderInstances();
    return payload;
  }
  Object.keys(serverRuntimes).forEach((id) => updateServerLoadDom(id));
  return payload;
}

function anyServerBusy() {
  return Object.values(serverRuntimes).some((item) => item.status === "loading");
}

function beginRuntimePoll() {
  if (runtimePollTimer) return;
  runtimePollTimer = window.setInterval(async () => {
    try {
      const before = JSON.stringify(serverRuntimes);
      await pullServerRuntimes();
      await pullBackendLogs();
      const after = JSON.stringify(serverRuntimes);
      if (before !== after) {
        const onlyProgress = Object.keys(serverRuntimes).every((id) => {
          const prev = JSON.parse(before)[id];
          const next = serverRuntimes[id];
          if (!prev || !next) return false;
          return prev.status === next.status;
        }) && JSON.parse(before) && true;
        const prevObj = JSON.parse(before);
        const statusChanged = Object.keys({ ...prevObj, ...serverRuntimes }).some((id) => (prevObj[id]?.status || "stopped") !== (serverRuntimes[id]?.status || "stopped"));
        if (statusChanged) {
          renderInstances();
          refreshChatModels({ quiet: true }).catch(() => {});
        } else Object.keys(serverRuntimes).forEach((id) => updateServerLoadDom(id));
      }
      if (!anyServerBusy()) {
        window.clearInterval(runtimePollTimer);
        runtimePollTimer = null;
      }
    } catch {
      /* keep trying briefly */
    }
  }, 250);
}

/* v1.5.4: always-on runtime sync. Status, loaded model, memory and loading progress follow the
   backend without a page refresh, including servers started elsewhere or that exit on their own.
   Polls fast while anything is loading/running and slowly when everything is stopped. */
let runtimeSyncTimer = null;
let runtimeSyncBusy = false;

async function runtimeSyncTick() {
  if (runtimeSyncBusy || document.visibilityState !== "visible") return;
  runtimeSyncBusy = true;
  try {
    const before = JSON.parse(JSON.stringify(serverRuntimes));
    await pullServerRuntimes();
    const ids = new Set([...Object.keys(before), ...Object.keys(serverRuntimes)]);
    const changed = [...ids].some((id) => {
      const a = before[id] || {};
      const b = serverRuntimes[id] || {};
      return (a.status || "stopped") !== (b.status || "stopped")
        || a.model_name !== b.model_name
        || a.model !== b.model
        || a.endpoint !== b.endpoint
        || a.error !== b.error;
    });
    if (kvCacheEnabled) {
      try {
        const st = await api("/api/kv-cache");
        kvCacheByServer = st.servers && typeof st.servers === "object" ? st.servers : {};
      } catch { /* label stays on the last reading */ }
    }
    if (changed) {
      renderInstances();
      refreshChatModels({ quiet: true }).catch(() => {});
    } else if (kvCacheEnabled) servers.forEach((server) => refreshServerRowCapabilities(server.id));
    if (anyServerBusy()) beginRuntimePoll();
  } catch {
    /* transient: next tick retries */
  } finally {
    runtimeSyncBusy = false;
  }
  scheduleRuntimeSync();
}

function scheduleRuntimeSync() {
  window.clearTimeout(runtimeSyncTimer);
  const active = Object.values(serverRuntimes).some((item) => item.status === "loading" || item.status === "running");
  runtimeSyncTimer = window.setTimeout(runtimeSyncTick, active ? RUNTIME_SYNC_ACTIVE_MS : RUNTIME_SYNC_IDLE_MS);
}

function startRuntimeSync() {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") runtimeSyncTick();
  });
  runtimeSyncTick();
}

async function pullBackendLogs() {
  try {
    const data = await api("/api/logs");
    const entries = data?.logs || [];
    let added = false;
    entries.forEach((entry) => {
      if (entry.id && seenBackendLogIds.has(entry.id)) return;
      if (entry.id) seenBackendLogIds.add(entry.id);
      logState.lines.push({
        time: entry.time || nowStamp(),
        level: entry.level || "INFO",
        source: entry.source || "system",
        instance: entry.instance || "all",
        msg: entry.msg || "",
        id: entry.id,
      });
      added = true;
    });
    if (added) renderLogs();
  } catch {
    /* logs are best-effort */
  }
}

/* === v1.5.1: one-click Test Server (health, latency, pp tok/s, tg tok/s) === */
const serverTestState = {};

function makeServerTestPill(result) {
  const pill = document.createElement("span");
  pill.className = `pill server-test-pill${result.ok ? " is-ok" : " is-fail"}`;
  pill.dataset.serverTestResult = "1";
  if (result.ok && result.kind === "diffusion") {
    pill.textContent = `✓ image ${result.size || ""} · ${Number(result.elapsed_seconds || 0).toFixed(1)} s`;
    pill.title = "stable-diffusion.cpp rendered the test image. Click to view it.";
    pill.style.cursor = "pointer";
    pill.addEventListener("click", (event) => {
      event.stopPropagation();
      showDiffusionTestImage(result);
    });
  } else if (result.ok) {
    const full = `✓ ${Math.round(Number(result.latency_ms) || 0)} ms · pp ${formatTps(result.pp_tps)} · tg ${formatTps(result.tg_tps)} tok/s`;
    pill.textContent = `✓ ${Math.round(Number(result.latency_ms) || 0)} ms, ${formatTps(result.tg_tps)} tok/s`;
    pill.title = `${full} · ${result.prompt_tokens || 0} prompt / ${result.completion_tokens || 0} completion tokens${result.reply ? ` · reply: ${result.reply}` : ""}`;
  } else {
    pill.textContent = "✕ Test failed";
    pill.title = result.error || "Test failed";
  }
  return pill;
}

function showDiffusionTestImage(result) {
  document.getElementById("diffusion-test-preview")?.remove();
  const wrap = document.createElement("div");
  wrap.id = "diffusion-test-preview";
  wrap.className = "diffusion-test-preview";
  wrap.setAttribute("role", "dialog");
  wrap.setAttribute("aria-label", "Diffusion test image");
  const card = document.createElement("div");
  card.className = "diffusion-test-card";
  const img = document.createElement("img");
  img.src = result.image;
  img.alt = "Test image rendered by stable-diffusion.cpp";
  const meta = document.createElement("p");
  meta.className = "hint";
  meta.textContent = `${result.model || "model"} · ${result.size} · ${result.steps} steps · ${Number(result.elapsed_seconds || 0).toFixed(1)} s`;
  const close = document.createElement("button");
  close.type = "button";
  close.className = "btn btn-ghost btn-compact";
  close.textContent = "Close";
  close.addEventListener("click", () => wrap.remove());
  wrap.addEventListener("click", (event) => { if (event.target === wrap) wrap.remove(); });
  card.append(img, meta, close);
  wrap.append(card);
  document.body.append(wrap);
}

async function testDiffusionServer(server) {
  const state = { busy: true, startedAt: Date.now() };
  serverTestState[server.id] = state;
  renderInstances();
  const ticker = setInterval(() => {
    const btn = document.querySelector(`[data-test-server="${CSS.escape(server.id)}"]`);
    if (btn) btn.textContent = `Rendering… ${Math.round((Date.now() - state.startedAt) / 1000)} s`;
  }, 1000);
  showToast(`${server.name}: rendering a 256×256 test image…`, "info", "This can take a few minutes on CPU.", { notify: false });
  try {
    const result = await api(`/api/servers/${encodeURIComponent(server.id)}/test`, { method: "POST" });
    serverTestState[server.id] = { busy: false, result: { ...result, ok: true } };
    showToast(`${server.name}: test image rendered in ${Number(result.elapsed_seconds || 0).toFixed(1)} s`, "success", "", { notify: false });
    if (result.notice) showToast(`${server.name}: ${result.notice}`, "warning", "", { notify: false }); // v1.5.9b
    showDiffusionTestImage(result);
  } catch (error) {
    const missing = error?.data?.detail?.missing;
    serverTestState[server.id] = { busy: false, result: { ok: false, error: error.message || "Test failed" } };
    showToast(error.message || "Diffusion test failed.", "error", "", { notify: false });
    if (Array.isArray(missing) && missing.length) {
      // Open this server's settings so the Download buttons are right there.
      settingsOpenServerId = server.id;
      selectedServerId = server.id;
    }
  } finally {
    clearInterval(ticker);
    renderInstances();
    if (settingsOpenServerId === server.id) document.querySelector("#sd-requirements")?.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}

async function testServerInstance(server) {
  if (!server || serverTestState[server.id]?.busy) return;
  if (serverKind(server) === "diffusion") {
    await testDiffusionServer(server);
    return;
  }
  serverTestState[server.id] = { ...(serverTestState[server.id] || {}), busy: true };
  renderInstances();
  try {
    const result = await api(`/api/servers/${encodeURIComponent(server.id)}/test`, { method: "POST" });
    serverTestState[server.id] = { busy: false, result: { ...result, ok: true } };
    showToast(
      `${server.name}: ${Math.round(Number(result.latency_ms) || 0)} ms · pp ${formatTps(result.pp_tps)} tok/s · tg ${formatTps(result.tg_tps)} tok/s`,
      "success",
      result.reply ? `Reply: ${String(result.reply).slice(0, 80)}${String(result.reply).length > 80 ? "…" : ""}` : "",
      { notify: false },
    );
  } catch (error) {
    serverTestState[server.id] = { busy: false, result: { ok: false, error: error.message || "Test failed" } };
    showToast(error.message || "Server test failed.", "error", "", { notify: false });
  } finally {
    renderInstances();
  }
}

async function startServerInstance(server) {
  if (!server.model) {
    showToast("Select a model before starting this server.", "error");
    return;
  }
  try {
    const started = await api(`/api/servers/${encodeURIComponent(server.id)}/start`, {
      method: "POST",
      body: JSON.stringify(serverStartPayload(server)),
    });
    if (started?.server) {
      serverRuntimes[server.id] = started.server;
      renderInstances();
    }
    beginRuntimePoll();
    pullBackendLogs();
    refreshChatModels({ quiet: true }).catch(() => {});
  } catch (error) {
    showToast(error.message || "Could not start the server.", "error");
  }
}

async function stopServerInstance(server) {
  try {
    const stopped = await api(`/api/servers/${encodeURIComponent(server.id)}/stop`, { method: "POST" });
    if (stopped?.server) serverRuntimes[server.id] = stopped.server;
    renderInstances();
    pullBackendLogs();
    refreshChatModels({ quiet: true }).catch(() => {});
  } catch (error) {
    showToast(error.message || "Could not stop the server.", "error");
  }
}

async function restartServerInstance(server) {
  try {
    const restarted = await api(`/api/servers/${encodeURIComponent(server.id)}/restart`, {
      method: "POST",
      body: JSON.stringify(serverStartPayload(server)),
    });
    if (restarted?.server) serverRuntimes[server.id] = restarted.server;
    renderInstances();
    beginRuntimePoll();
    pullBackendLogs();
    refreshChatModels({ quiet: true }).catch(() => {});
  } catch (error) {
    showToast(error.message || "Could not restart the server.", "error");
  }
}

/* === DELETE SERVER === */
let pendingDeleteServerId = null;

function closeDeleteServerModal() {
  const modal = document.getElementById("delete-server-modal");
  if (modal) modal.hidden = true;
  pendingDeleteServerId = null;
}

function openDeleteServerModal(serverId) {
  const server = servers.find((item) => item.id === serverId);
  if (!server || servers.length <= 1) return;
  pendingDeleteServerId = server.id;
  const status = runtimeFor(server.id).status;
  const running = status === "running" || status === "loading";
  const summary = document.getElementById("delete-server-summary");
  const hint = document.getElementById("delete-server-hint");
  const confirmBtn = document.getElementById("delete-server-confirm");
  if (summary) summary.textContent = `${server.name} (Port ${server.port})`;
  if (hint) {
    hint.textContent = running
      ? "This server is running. It will be stopped first, then removed from the dashboard. Your model files are not touched."
      : "This removes the server from the dashboard. Your model files are not touched.";
  }
  const modal = document.getElementById("delete-server-modal");
  if (modal) {
    modal.hidden = false;
    confirmBtn?.focus();
  }
}

async function confirmDeleteServer() {
  const id = pendingDeleteServerId;
  const server = servers.find((item) => item.id === id);
  if (!server) {
    closeDeleteServerModal();
    return;
  }
  const confirmBtn = document.getElementById("delete-server-confirm");
  if (confirmBtn) confirmBtn.disabled = true;
  try {
    await api(`/api/servers/${encodeURIComponent(id)}?configured=${servers.length}`, { method: "DELETE" });
    servers = servers.filter((item) => item.id !== id);
    delete serverRuntimes[id];
    if (settingsOpenServerId === id) settingsOpenServerId = null;
    if (selectedServerId === id) selectedServerId = servers[0]?.id || null;
    persistServers();
    closeDeleteServerModal();
    renderInstances();
    pullBackendLogs();
  } catch (error) {
    showToast(error.message || "Could not delete the server.", "error");
  } finally {
    if (confirmBtn) confirmBtn.disabled = false;
  }
}

/* === INFERENCE API KEY === */
const inferenceKey = { enabled: false, hasKey: false, masked: "", revealed: false, value: "" };

function renderInferenceKeyUi(note) {
  setSwitch("toggle-inference-key", inferenceKey.enabled);
  const badge = document.getElementById("inference-key-badge");
  if (badge) {
    badge.textContent = inferenceKey.enabled ? "On" : "Off";
    badge.classList.toggle("is-live", inferenceKey.enabled);
  }
  const input = document.getElementById("inference-key-value");
  if (input) {
    input.type = inferenceKey.revealed ? "text" : "password";
    input.value = inferenceKey.hasKey ? (inferenceKey.revealed ? inferenceKey.value : inferenceKey.masked) : "";
  }
  const show = document.getElementById("inference-key-show");
  if (show) {
    show.disabled = !inferenceKey.hasKey;
    show.textContent = inferenceKey.revealed ? "Hide" : "Show";
  }
  const copy = document.getElementById("inference-key-copy");
  if (copy) copy.disabled = !inferenceKey.hasKey;
  const regen = document.getElementById("inference-key-regenerate");
  if (regen) regen.textContent = inferenceKey.hasKey ? "Regenerate" : "Generate";
  const hint = document.getElementById("inference-key-hint");
  if (hint) {
    hint.replaceChildren();
    const lead = document.createTextNode(note ? `${note} ` : "Clients connect with ");
    hint.append(lead);
    if (!note) {
      const code = document.createElement("code");
      code.textContent = "Authorization: Bearer <key>";
      hint.append(code, document.createTextNode(". Restart a running server to apply a rotated key to its direct llama-server port."));
    }
  }
}

async function loadInferenceKey() {
  const data = await api("/api/inference-key");
  applyInferenceKeyState(data);
}

function applyInferenceKeyState(data) {
  inferenceKey.enabled = Boolean(data?.enabled);
  inferenceKey.hasKey = Boolean(data?.has_key);
  inferenceKey.masked = String(data?.masked || "");
  if (!inferenceKey.hasKey) {
    inferenceKey.revealed = false;
    inferenceKey.value = "";
  }
}

async function updateInferenceKey(patch, note) {
  try {
    const data = await api("/api/inference-key", { method: "POST", body: JSON.stringify(patch) });
    const rotated = Boolean(data?.rotated);
    applyInferenceKeyState(data);
    if (rotated) {
      inferenceKey.value = "";
      if (inferenceKey.revealed) await revealInferenceKey();
    }
    let message = note;
    if (data?.restart_required) message = `${note} Restart running servers to apply it to their direct ports.`;
    renderInferenceKeyUi(message);
    window.clearTimeout(updateInferenceKey._timer);
    updateInferenceKey._timer = window.setTimeout(() => renderInferenceKeyUi(), 8000);
  } catch (error) {
    showToast(error.message || "Could not update the API key.", "error");
  }
}

async function revealInferenceKey() {
  const data = await api("/api/inference-key/reveal");
  inferenceKey.value = String(data?.key || "");
  inferenceKey.revealed = true;
}

async function toggleInferenceKeyReveal() {
  try {
    if (inferenceKey.revealed) {
      inferenceKey.revealed = false;
      inferenceKey.value = "";
    } else {
      await revealInferenceKey();
    }
    renderInferenceKeyUi();
  } catch (error) {
    showToast(error.message || "Could not show the API key.", "error");
  }
}

async function copyInferenceKey() {
  try {
    const data = await api("/api/inference-key/reveal");
    const key = String(data?.key || "");
    if (navigator.clipboard?.writeText && window.isSecureContext) {
      await navigator.clipboard.writeText(key);
    } else {
      const input = document.getElementById("inference-key-value");
      const wasPassword = input.type === "password";
      input.type = "text";
      input.value = key;
      input.select();
      document.execCommand("copy");
      input.setSelectionRange(0, 0);
      if (wasPassword && !inferenceKey.revealed) {
        input.type = "password";
        input.value = inferenceKey.masked;
      }
    }
    renderInferenceKeyUi("Copied to clipboard.");
    window.setTimeout(() => renderInferenceKeyUi(), 2500);
  } catch (error) {
    showToast(error.message || "Could not copy the API key.", "error");
  }
}

function bindInferenceKeyCard() {
  document.getElementById("toggle-inference-key")?.addEventListener("click", (event) => {
    event.preventDefault();
    const want = !inferenceKey.enabled;
    updateInferenceKey(
      { enabled: want },
      want ? "API key required for /v1 and direct instance ports." : "API key no longer required.",
    );
  });
  document.getElementById("inference-key-show")?.addEventListener("click", (event) => {
    event.preventDefault();
    toggleInferenceKeyReveal();
  });
  document.getElementById("inference-key-copy")?.addEventListener("click", (event) => {
    event.preventDefault();
    copyInferenceKey();
  });
  document.getElementById("inference-key-regenerate")?.addEventListener("click", (event) => {
    event.preventDefault();
    const button = event.currentTarget;
    if (inferenceKey.hasKey && button.dataset.armed !== "1") {
      button.dataset.armed = "1";
      button.textContent = "Click again to confirm";
      window.setTimeout(() => {
        button.dataset.armed = "";
        button.textContent = inferenceKey.hasKey ? "Regenerate" : "Generate";
      }, 4000);
      return;
    }
    button.dataset.armed = "";
    updateInferenceKey({ regenerate: true }, "New API key generated. Old key stopped working for /v1 clients.");
  });
  document.getElementById("delete-server-confirm")?.addEventListener("click", (event) => {
    event.preventDefault();
    confirmDeleteServer();
  });
}

/* === STATUS KEY (read-only) === */
const statusKey = { enabled: false, hasKey: false, masked: "", revealed: false, value: "" };

function renderStatusKeyUi(note) {
  setSwitch("toggle-status-key", statusKey.enabled);
  const badge = document.getElementById("status-key-badge");
  if (badge) {
    badge.textContent = statusKey.enabled ? "On" : "Off";
    badge.classList.toggle("is-live", statusKey.enabled);
  }
  const input = document.getElementById("status-key-value");
  if (input) {
    input.type = statusKey.revealed ? "text" : "password";
    input.value = statusKey.hasKey ? (statusKey.revealed ? statusKey.value : statusKey.masked) : "";
  }
  const show = document.getElementById("status-key-show");
  if (show) {
    show.disabled = !statusKey.hasKey;
    show.textContent = statusKey.revealed ? "Hide" : "Reveal";
  }
  const copy = document.getElementById("status-key-copy");
  if (copy) copy.disabled = !statusKey.hasKey;
  const regen = document.getElementById("status-key-regenerate");
  if (regen) regen.textContent = statusKey.hasKey ? "Regenerate" : "Generate";
  const hint = document.getElementById("status-key-hint");
  if (hint) {
    hint.replaceChildren();
    if (note) {
      hint.append(document.createTextNode(note));
    } else {
      hint.append(
        document.createTextNode("Clients send "),
      );
      const auth = document.createElement("code");
      auth.textContent = "Authorization: Bearer <key>";
      hint.append(auth, document.createTextNode(". It only allows GET on "));
      const paths = ["/api/servers", "/api/cluster", "/api/updates/status", "/api/updates/anvil/status", "/api/updates/overview"];
      paths.forEach((path, index) => {
        const code = document.createElement("code");
        code.textContent = path;
        hint.append(code);
        if (index < paths.length - 2) hint.append(document.createTextNode(", "));
        else if (index === paths.length - 2) hint.append(document.createTextNode(" and "));
      });
      hint.append(document.createTextNode("."));
    }
  }
}

async function loadStatusKey() {
  const data = await api("/api/status-key");
  applyStatusKeyState(data);
}

function applyStatusKeyState(data) {
  statusKey.enabled = Boolean(data?.enabled);
  statusKey.hasKey = Boolean(data?.has_key);
  statusKey.masked = String(data?.masked || "");
  if (!statusKey.hasKey) {
    statusKey.revealed = false;
    statusKey.value = "";
  }
}

async function updateStatusKey(patch, note) {
  try {
    const data = await api("/api/status-key", { method: "POST", body: JSON.stringify(patch) });
    const rotated = Boolean(data?.rotated);
    applyStatusKeyState(data);
    if (rotated) {
      statusKey.value = "";
      if (statusKey.revealed) await revealStatusKey();
    }
    renderStatusKeyUi(note);
    window.clearTimeout(updateStatusKey._timer);
    updateStatusKey._timer = window.setTimeout(() => renderStatusKeyUi(), 8000);
  } catch (error) {
    showToast(error.message || "Could not update the status key.", "error");
  }
}

async function revealStatusKey() {
  const data = await api("/api/status-key/reveal");
  statusKey.value = String(data?.key || "");
  statusKey.revealed = true;
}

async function toggleStatusKeyReveal() {
  try {
    if (statusKey.revealed) {
      statusKey.revealed = false;
      statusKey.value = "";
    } else {
      await revealStatusKey();
    }
    renderStatusKeyUi();
  } catch (error) {
    showToast(error.message || "Could not show the status key.", "error");
  }
}

async function copyStatusKey() {
  try {
    const data = await api("/api/status-key/reveal");
    const key = String(data?.key || "");
    if (navigator.clipboard?.writeText && window.isSecureContext) {
      await navigator.clipboard.writeText(key);
    } else {
      const input = document.getElementById("status-key-value");
      const wasPassword = input.type === "password";
      input.type = "text";
      input.value = key;
      input.select();
      document.execCommand("copy");
      input.setSelectionRange(0, 0);
      if (wasPassword && !statusKey.revealed) {
        input.type = "password";
        input.value = statusKey.masked;
      }
    }
    renderStatusKeyUi("Copied to clipboard.");
    window.setTimeout(() => renderStatusKeyUi(), 2500);
  } catch (error) {
    showToast(error.message || "Could not copy the status key.", "error");
  }
}

function bindStatusKeyCard() {
  document.getElementById("toggle-status-key")?.addEventListener("click", (event) => {
    event.preventDefault();
    const want = !statusKey.enabled;
    updateStatusKey(
      { enabled: want },
      want ? "Status key enabled for read-only server, cluster and update status." : "Status key disabled.",
    );
  });
  document.getElementById("status-key-show")?.addEventListener("click", (event) => {
    event.preventDefault();
    toggleStatusKeyReveal();
  });
  document.getElementById("status-key-copy")?.addEventListener("click", (event) => {
    event.preventDefault();
    copyStatusKey();
  });
  document.getElementById("status-key-regenerate")?.addEventListener("click", (event) => {
    event.preventDefault();
    const button = event.currentTarget;
    if (statusKey.hasKey && button.dataset.armed !== "1") {
      button.dataset.armed = "1";
      button.textContent = "Click again to confirm";
      window.setTimeout(() => {
        button.dataset.armed = "";
        button.textContent = statusKey.hasKey ? "Regenerate" : "Generate";
      }, 4000);
      return;
    }
    button.dataset.armed = "";
    updateStatusKey({ regenerate: true }, "New status key generated. The old key stopped working.");
  });
}

/* === INFERENCE MODE (Settings card removed in v1.5.4e; production stays Live) ===
   The /api/dev-emulator hook remains for tests. All DOM lookups are optional so
   a missing Settings card cannot throw. The dashboard instances-mode-pill still
   reflects Live vs Emulated if the API is toggled. */
let devEmulatorEnabled = false;
let llamaInstalled = false;

function syncDevEmulatorUi() {
  const mode = devEmulatorEnabled ? "emulated" : "live";
  const label = devEmulatorEnabled ? "Emulated" : "Live";
  document.querySelectorAll("#inference-mode-switch [data-mode]").forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });
  ["inference-mode-badge", "instances-mode-pill"].forEach((id) => {
    const pill = document.getElementById(id);
    if (!pill) return;
    pill.textContent = label;
    pill.classList.toggle("is-live", !devEmulatorEnabled);
    pill.classList.toggle("is-emulated", devEmulatorEnabled);
  });
  const hint = document.getElementById("inference-mode-hint");
  if (hint) {
    if (devEmulatorEnabled) {
      hint.textContent = "Emulated mode streams mock startup logs and OpenAI-compatible replies without loading a model.";
    } else if (llamaInstalled) {
      hint.textContent = "Live mode starts the real llama-server on this host. Defaults are CPU-safe when no GPU is detected.";
    } else {
      hint.textContent = "Live mode needs llama-server. Install the llama.cpp core in Updates & Core Sync below.";
    }
  }
}

async function loadDevEmulatorSetting() {
  const [data, defaults] = await Promise.all([
    api("/api/dev-emulator"),
    api("/api/servers/defaults").catch(() => null),
  ]);
  devEmulatorEnabled = Boolean(data?.enabled);
  llamaInstalled = Boolean(defaults?.llama_server_installed);
  syncDevEmulatorUi();
}

async function setDevEmulatorEnabled(enabled) {
  const data = await api("/api/dev-emulator", {
    method: "POST",
    body: JSON.stringify({ enabled: Boolean(enabled) }),
  });
  devEmulatorEnabled = Boolean(data?.enabled);
  syncDevEmulatorUi();
  showToast(devEmulatorEnabled ? "Inference mode: Emulated." : "Inference mode: Live.", "success", "", { notify: false });
}

function bindDevEmulatorCard() {
  document.querySelectorAll("#inference-mode-switch [data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const wantEmulated = btn.dataset.mode === "emulated";
      if (wantEmulated === devEmulatorEnabled) return;
      setDevEmulatorEnabled(wantEmulated).catch((error) => {
        syncDevEmulatorUi();
        showToast(error.message || "Could not change the inference mode.", "error");
      });
    });
  });
}
/* === end INFERENCE MODE === */

function formatBytesLabel(value) {
  const n = Number(value) || 0;
  if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(1).replace(/\.0$/, "")} GB`;
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1).replace(/\.0$/, "")} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${n} B`;
}

function applyUpdatesStatus(payload) {
  if (!payload) return;
  const core = payload.llama_server || {};
  const coreEl = document.getElementById("updates-core-status");
  if (coreEl) coreEl.textContent = core.label || "Not installed";
  const release = payload.release || {};
  const relEl = document.getElementById("updates-release");
  if (relEl) {
    if (release.tag) {
      const asset = release.asset ? ` · ${release.asset.name}` : "";
      const size = release.asset?.size ? ` (${formatBytesLabel(release.asset.size)})` : "";
      relEl.textContent = `${release.tag}${asset}${size}`;
    } else {
      relEl.textContent = "No matching Linux release asset yet";
    }
  }
  // v1.5.2: release notes moved into the "What's Changed" popup (Info button).
  if (payload.anvil || payload.llama_update || payload.schedule) applyOverview(payload);
  const rollback = document.getElementById("updates-rollback");
  if (rollback) rollback.disabled = !payload.backup_available;
  const hint = document.getElementById("updates-status-hint");
  if (hint) {
    if (payload.last_check) hint.textContent = `Last checked ${formatCheckedAt(payload.last_check)}.`;
    else hint.textContent = "Check GitHub for the latest official llama.cpp release for this GPU backend.";
  }
}

async function loadUpdatesStatus() {
  const data = await api("/api/updates/status");
  applyUpdatesStatus(data);
  return data;
}

async function checkUpdates() {
  const btn = document.getElementById("updates-check");
  if (btn) btn.disabled = true;
  try {
    // v1.5.2: checks llama.cpp core AND Anvil-LLM (GitHub / git) in one go.
    const data = await checkAllUpdates();
    applyUpdatesStatus(data);
    const tag = data.release?.tag;
    const anvil = data.anvil || {};
    const parts = [];
    if (tag) parts.push(`llama.cpp ${tag}${data.llama_update?.update_available ? " (update available)" : " (up to date)"}`);
    else if (data.llama_error) parts.push(`llama.cpp: ${data.llama_error}`);
    else parts.push("llama.cpp: check failed");
    if (anvil.update_available) parts.push(`Anvil-LLM v${anvil.latest_version} available`);
    else if (anvil.status === "error" || anvil.error) parts.push(`Anvil-LLM: ${anvil.message || anvil.error || "check failed"}`);
    else if (anvil.latest_version) parts.push(`Anvil-LLM v${anvil.latest_version} (up to date)`);
    else if (anvil.message) parts.push(`Anvil-LLM: ${anvil.message}`);
    const radar = data.radar || {};
    if (data.radar_error) parts.push(`GGUF-Radar: ${data.radar_error}`);
    else if (radar.update_available) parts.push(`GGUF-Radar ${radar.latest?.version || radar.latest?.tag || ""} available`.trim());
    else if (radar.latest || radar.installed) parts.push("GGUF-Radar (up to date)");
    else parts.push("GGUF-Radar: not checked");
    (data.engines || []).forEach((row) => {
      if (!row) return;
      if (row.error) parts.push(`${row.name}: ${row.error}`);
      else if (!row.is_installed && !row.installed) parts.push(`${row.name}: Not installed`);
      else if (row.update_available) parts.push(`${row.name} ${row.latest} available`);
      else if (row.latest) parts.push(`${row.name} (up to date)`);
      else parts.push(`${row.name}: not checked`);
    });
    if (data.engine_error) parts.push(`Engines: ${data.engine_error}`);
    const found = Boolean(data.llama_update?.update_available || anvil.update_available || radar.update_available || (data.engines || []).some((row) => row?.update_available));
    showToast(found ? "Updates available." : "Checked for updates.", found ? "success" : "info", parts.join(" · "), { notify: found });
  } catch (error) {
    showToast(error.message || "Could not check for updates.", "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function rollbackCore() {
  const btn = document.getElementById("updates-rollback");
  if (btn) btn.disabled = true;
  try {
    const data = await api("/api/updates/rollback", { method: "POST", body: "{}" });
    applyUpdatesStatus(data);
    showToast("Rolled back to the previous llama.cpp core.", "success", "", { notify: true });
  } catch (error) {
    showToast(error.message || "Could not roll back the core.", "error");
    if (btn) btn.disabled = false;
  }
}


function bindUserKeys() {
  const list = document.getElementById("user-key-list");
  const once = document.getElementById("user-key-once");
  if (!list) return;
  const paint = (keys) => {
    list.replaceChildren(...(keys || []).map((key) => {
      const row = document.createElement("div");
      row.className = "btn-row";
      const label = document.createElement("span");
      label.textContent = `${key.label} · ${key.prefix}… · read ${key.tokens_read} · written ${key.tokens_written} · ${key.requests_used} requests${key.disabled ? " · disabled" : ""}`;
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "btn btn-ghost btn-compact";
      toggle.textContent = key.disabled ? "Enable" : "Disable";
      toggle.addEventListener("click", async () => {
        const data = await api(`/api/user-keys/${encodeURIComponent(key.id)}`, { method: "PATCH", body: JSON.stringify({ disabled: !key.disabled }) });
        paint(data.keys);
      });
      row.append(label, toggle);
      return row;
    }));
  };
  api("/api/user-keys").then((data) => paint(data.keys)).catch(() => {});
  document.getElementById("user-key-create")?.addEventListener("click", async () => {
    const body = {
      label: document.getElementById("user-key-label")?.value || "",
      token_limit: Number(document.getElementById("user-key-token-limit")?.value || 0),
      request_limit: Number(document.getElementById("user-key-request-limit")?.value || 0),
      period: document.getElementById("user-key-period")?.value || "day",
    };
    try {
      const data = await api("/api/user-keys", { method: "POST", body: JSON.stringify(body) });
      if (once) {
        once.hidden = false;
        once.textContent = `Copy this key now. It is not shown again: ${data.key?.key || ""}`;
      }
      paint(data.keys);
    } catch (error) {
      showToast(error.message || "Could not create the key.", "error");
    }
  });
}

function init() {

  applyTheme(localStorage.getItem(THEME_KEY) || "copper");
  servers = loadServers();
  selectedServerId = localStorage.getItem(SELECTED_KEY) || servers[0]?.id;
  persistServers();

  initChat({ api, showToast });
  const initialHash = window.location.hash.replace("#", "").split("/");
  const initial = initialHash[0] || "dashboard";
  switchTab(initial, { updateHash: false });
  initSettingsTabs({ goToServers: () => switchTab("dashboard") });
  window.addEventListener("anvil:goto-view", (event) => switchTab(event.detail?.view || "dashboard"));
  window.addEventListener("anvil:plugin-tabs", () => {
    const view = window.location.hash.replace("#", "").split("/")[0] || "dashboard";
    const current = document.querySelector("[data-tab][aria-selected='true']")?.dataset.tab || "";
    if (view.startsWith("plugin:") || current.startsWith("plugin:")) switchTab(view.startsWith("plugin:") ? view : current, { updateHash: true });
  });
  window.addEventListener("anvil:settings-tab", (event) => {
    if (event.detail?.tab === "engines") {
      ensureEngineInstallButtons();
      refreshEngines().catch(() => {});
    }
  });
  if (initial === "settings" && initialHash[1]) openSettingsCard(initialHash[1]);

  document.querySelector(".tabs")?.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-tab]");
    if (btn) switchTab(btn.dataset.tab);
  });
  document.getElementById("tab-menu-toggle")?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    toggleTabMenu();
  });

  window.addEventListener("hashchange", () => {
    const [view, card] = window.location.hash.replace("#", "").split("/");
    switchTab(view || "dashboard", {
      updateHash: false,
    });
    if (view === "settings" && card) openSettingsCard(card);
  });

  document.body.addEventListener("click", (event) => {
    const rename = event.target.closest("[data-rename-server]");
    if (rename) {
      event.preventDefault();
      event.stopPropagation();
      beginRename(rename.dataset.renameServer);
      return;
    }

    const load = event.target.closest("[data-open-load-menu]");
    if (load) {
      event.preventDefault();
      event.stopPropagation();
      openLoadMenu(load);
      return;
    }

    if (!event.target.closest("#app-menu")) closeMenu();
    if (!event.target.closest("#tab-nav")) closeTabMenu();
    if (!event.target.closest(".help-tip, #float-tip")) hideTip();

    const closeAdd = event.target.closest("[data-close-add]");
    if (closeAdd) {
      event.preventDefault();
      closeAddDrawer();
    }

    const closeBrowse = event.target.closest("[data-close-browse]");
    if (closeBrowse) {
      event.preventDefault();
      closeBrowseModal();
    }

    const closeDeleteServer = event.target.closest("[data-close-delete-server]");
    if (closeDeleteServer) {
      event.preventDefault();
      closeDeleteServerModal();
    }

    const closeDelete = event.target.closest("[data-close-delete]");
    if (closeDelete) {
      event.preventDefault();
      closeDeleteModal();
    }

    const browseDelete = event.target.closest("[data-delete-browse]");
    if (browseDelete) {
      event.preventDefault();
      event.stopPropagation();
      requestBrowseDelete(browseDelete.dataset.deleteBrowse, browseDelete.dataset.deleteBrowseName || "folder");
      return;
    }

    const browseItem = event.target.closest("[data-browse-path]");
    if (browseItem) {
      event.preventDefault();
      loadBrowse(browseItem.dataset.browsePath);
    }

    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn) {
      event.preventDefault();
      event.stopPropagation();
      if (tipAnchor === tipBtn && !document.getElementById("float-tip")?.hidden) hideTip();
      else {
        hideTip();
        placeTip(tipBtn);
      }
      return;
    }

    const trigger = event.target.closest("[data-toast]");
    if (trigger) {
      event.preventDefault();
      showToast(trigger.dataset.toast);
    }
  });

  document.body.addEventListener("mouseover", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn && window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      placeTip(tipBtn);
    }
  });
  document.body.addEventListener("mouseout", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (!tipBtn) return;
    if (window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      const next = event.relatedTarget;
      if (next && (tipBtn.contains(next) || next.closest?.("#float-tip"))) return;
      hideTip();
    }
  });
  document.body.addEventListener("focusin", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn) placeTip(tipBtn);
  });
  document.body.addEventListener("focusout", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn && !event.relatedTarget?.closest?.(".help-tip, #float-tip")) hideTip();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!document.getElementById("toast")?.hidden) {
      event.preventDefault();
      hideToast();
      return;
    }
    hideTip();
    closeMenu();
    closeTabMenu();
    closeNotifications();
    if (isAddDrawerOpen()) closeAddDrawer();
    if (settingsOpenServerId) {
      settingsOpenServerId = null;
      renderInstances();
    }
    if (!document.getElementById("browse-folder-modal")?.hidden) closeBrowseModal();
    if (!document.getElementById("delete-models-modal")?.hidden) closeDeleteModal();
    if (!document.getElementById("delete-server-modal")?.hidden) closeDeleteServerModal();
  });

  window.addEventListener("resize", () => {
    if (tipAnchor && !document.getElementById("float-tip")?.hidden) placeTip(tipAnchor);
    if (!isMobileNav()) closeTabMenu();
    paintIdleCharts();
  });

  document.querySelectorAll("form").forEach((form) => {
    form.addEventListener("submit", (event) => event.preventDefault());
  });

  document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
  });
  bindExtraRingColors();

  document.getElementById("backend-switch")?.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-backend]");
    if (!btn) return;
    saveSettings({ gpu_backend: btn.dataset.backend }, "GPU backend saved.").catch((error) => {
      showToast(error.message || "Could not save the GPU backend.");
    });
  });
  document.getElementById("web-protocol-switch")?.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-protocol]");
    if (!btn) return;
    const protocol = btn.dataset.protocol;
    const current = Number(document.getElementById("web-port")?.value);
    const patch = { web_protocol: protocol };
    if (protocol === "https" && current === 80) patch.web_port = 443;
    if (protocol === "http" && current === 443) patch.web_port = 80;
    saveSettings(patch, `Web interface set to ${protocol.toUpperCase()}.`).catch((error) => {
      showToast(error.message || "Could not save the web interface protocol.");
    });
  });
  document.getElementById("web-port")?.addEventListener("change", (event) => {
    const port = Number(event.target.value);
    if (!Number.isFinite(port) || port < 1 || port > 65535) {
      event.target.value = String(appSettings.web_port || 443);
      return;
    }
    saveSettings({ web_port: port }, "Web interface port saved.").catch((error) => {
      showToast(error.message || "Could not save the web interface port.");
    });
  });
  document.getElementById("primary-gpu")?.addEventListener("change", (event) => {
    setPrimaryGpu(event.target.value).catch((error) => {
      showToast(error.message || "Could not save the primary GPU.");
    });
  });

  document.querySelector(".market-toolbar .chip-row")?.addEventListener("click", (event) => {
    const chip = event.target.closest(".chip");
    if (!chip) return;
    chip.parentElement.querySelectorAll(".chip").forEach((other) => {
      const active = other === chip;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-pressed", active ? "true" : "false");
    });
  });

  document.querySelector(".chip-row-levels")?.addEventListener("click", (event) => {
    const chip = event.target.closest("[data-level]");
    if (!chip) return;
    logState.level = chip.dataset.level;
    chip.parentElement.querySelectorAll("[data-level]").forEach((other) => {
      const active = other === chip;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-pressed", active ? "true" : "false");
    });
    renderLogs();
  });

  document.getElementById("log-filter")?.addEventListener("change", (event) => {
    logState.instance = event.target.value;
    renderLogs();
  });

  document.getElementById("log-search")?.addEventListener("input", (event) => {
    logState.query = event.target.value;
    renderLogs();
  });

  document.getElementById("log-pause")?.addEventListener("click", (event) => {
    event.preventDefault();
    logState.paused = !logState.paused;
    event.currentTarget.textContent = logState.paused ? "Resume" : "Pause";
    showToast(logState.paused ? "Log viewer paused." : "Log viewer resumed.");
  });

  document.getElementById("log-clear")?.addEventListener("click", () => clearLogs());
  document.getElementById("dashboard-log-clear")?.addEventListener("click", () => clearLogs());
  document.getElementById("settings-clear-logs")?.addEventListener("click", () => clearLogs());

  document.getElementById("log-copy")?.addEventListener("click", async () => {
    try {
      await copyText(logPlainText());
      showToast("Log copied to clipboard.");
    } catch {
      showToast("Unable to copy the log.");
    }
  });

  const onDownload = () => {
    downloadLogs();
    showToast("Downloaded the current log.");
  };
  document.getElementById("log-download")?.addEventListener("click", onDownload);
  document.getElementById("settings-download-logs")?.addEventListener("click", onDownload);

  document.getElementById("log-retention")?.addEventListener("change", persistLogSettings);

  document.getElementById("stop-all-jobs-btn")?.addEventListener("click", () => stopAllJobs());
  document.getElementById("add-server-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    if (!featureAllowed("multi_server")) {
      const nudge = document.getElementById("pro-nudge");
      if (nudge) nudge.hidden = false;
      return;
    }
    document.getElementById("pro-nudge")?.setAttribute("hidden", "");
    toggleAddDrawer();
  });
  document.body.addEventListener("click", (event) => {
    const licenseLink = event.target.closest("[data-open-license]");
    if (licenseLink) {
      event.preventDefault();
      goToLicenseSettings();
    }
  });
  bindLicencePanel();
  bindLicenceBanner();
  initPlugins({ showToast });
  document.getElementById("telemetry-plugin-stats")?.addEventListener("click", (event) => {
    const pill = event.target.closest("[data-plugin-id]");
    if (!pill) return;
    event.preventDefault();
    switchTab("plugins");
    openPlugin(pill.dataset.pluginId);
  });
  bindUserKeys();
  document.getElementById("add-server-submit")?.addEventListener("click", addServer);
  document.getElementById("new-server-name")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") addServer(event);
  });
  document.getElementById("toast")?.addEventListener("click", (event) => {
    if (event.target.closest("#toast-card") || event.target.id === "toast") hideToast();
  });

  document.getElementById("scan-now-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    scanNow();
  });
  document.getElementById("browse-folder-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    openBrowseModal({ mode: "library" });
  });
  document.getElementById("upload-browse-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    openBrowseModal({ mode: "upload" });
  });
  document.getElementById("upload-folder")?.addEventListener("change", (event) => {
    handleUploadFolderChange(event.currentTarget);
  });
  document.getElementById("browse-mkdir-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    showBrowseMkdirForm();
  });
  document.getElementById("browse-mkdir-cancel")?.addEventListener("click", (event) => {
    event.preventDefault();
    hideBrowseMkdirForm();
  });
  document.getElementById("browse-mkdir-create")?.addEventListener("click", (event) => {
    event.preventDefault();
    createBrowsedFolder();
  });
  document.getElementById("browse-mkdir-name")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      createBrowsedFolder();
    } else if (event.key === "Escape") {
      event.preventDefault();
      hideBrowseMkdirForm();
    }
  });
  document.getElementById("browse-delete-cancel-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    const box = document.getElementById("browse-delete-confirm");
    if (box) box.hidden = true;
    pendingBrowseDelete = null;
  });
  document.getElementById("browse-delete-confirm-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    confirmBrowseDelete();
  });
  document.getElementById("browse-up-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    const parent = event.currentTarget.dataset.parent;
    if (parent) loadBrowse(parent);
  });
  document.getElementById("browse-select-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    selectBrowsedFolder();
  });
  document.getElementById("folder-table-body")?.addEventListener("change", (event) => {
    const box = event.target.closest("[data-toggle-recursive]");
    if (!box) return;
    toggleFolderRecursive(box.dataset.toggleRecursive, box.checked);
  });
  document.getElementById("folder-table-body")?.addEventListener("click", (event) => {
    const remove = event.target.closest("[data-remove-folder]");
    if (remove) {
      event.preventDefault();
      removeFolder(remove.dataset.removeFolder);
    }
  });
  document.getElementById("library-table-body")?.addEventListener("click", (event) => {
    const remove = event.target.closest("[data-remove-model]");
    if (remove) {
      event.preventDefault();
      if (!remove.disabled) removeModel(remove.dataset.removeModel);
    }
  });
  document.getElementById("library-table-body")?.addEventListener("change", (event) => {
    const box = event.target.closest("[data-select-model]");
    if (!box) return;
    if (box.checked) selectedModelIds.add(box.dataset.selectModel);
    else selectedModelIds.delete(box.dataset.selectModel);
    renderLibraryBulkBar();
  });
  document.getElementById("library-select-all")?.addEventListener("change", (event) => {
    toggleVisibleWritableSelection(event.currentTarget.checked);
    renderLibraryTable();
  });
  document.getElementById("library-delete-selected")?.addEventListener("click", (event) => {
    event.preventDefault();
    openDeleteModal([...selectedModelIds]);
  });
  document.getElementById("library-clear-selection")?.addEventListener("click", (event) => {
    event.preventDefault();
    clearLibrarySelection();
  });
  document.getElementById("delete-models-confirm")?.addEventListener("click", (event) => {
    event.preventDefault();
    confirmDeleteModels();
  });
  document.getElementById("library-filter")?.addEventListener("input", (event) => {
    libraryFilter = event.target.value || "";
    resetLibraryPager();
    renderLibraryTable();
  });
  document.getElementById("library-show-more")?.addEventListener("click", (event) => {
    event.preventDefault();
    libraryVisible += LIBRARY_PAGE_SIZE;
    renderLibraryTable();
  });
  document.getElementById("library-show-all")?.addEventListener("click", (event) => {
    event.preventDefault();
    libraryVisible = Math.max(LIBRARY_PAGE_SIZE, filteredLibraryModels().length);
    renderLibraryTable();
  });
  document.getElementById("library-show-less")?.addEventListener("click", (event) => {
    event.preventDefault();
    resetLibraryPager();
    renderLibraryTable();
  });
  document.getElementById("telemetry-gpu")?.addEventListener("change", (event) => {
    if (!featureAllowed("multi_gpu")) {
      fillTelemetryGpuSelect();
      if (latestTelemetry) applyTelemetrySnapshot(latestTelemetry, { record: false });
      return;
    }
    selectedTelemetryGpu = event.target.value || "all";
    localStorage.setItem(TELEMETRY_GPU_KEY, selectedTelemetryGpu);
    if (latestTelemetry) applyTelemetrySnapshot(latestTelemetry, { record: false });
    else paintIdleCharts();
  });

  document.getElementById("toggle-kv-cache")?.addEventListener("click", async (event) => {
    event.preventDefault();
    const on = document.getElementById("toggle-kv-cache")?.getAttribute("aria-checked") !== "true";
    try {
      await api("/api/kv-cache", { method: "POST", body: JSON.stringify({ enabled: on }) });
      showToast(on ? "KV cache on. Restart llama.cpp servers to apply." : "KV cache off. Restart llama.cpp servers to apply.");
      refreshKvCacheUi();
    } catch (error) {
      showToast(error.message || "Could not update the KV cache setting.", "error");
    }
  });
  ["kv-cache-dir", "kv-cache-max-files", "kv-cache-max-mb", "kv-cache-idle", "kv-cache-slot-wait"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", async (event) => {
      const body = {
        dir: document.getElementById("kv-cache-dir")?.value || "",
        max_files: Number(document.getElementById("kv-cache-max-files")?.value) || 32,
        max_mb: Number(document.getElementById("kv-cache-max-mb")?.value) || 2048,
        idle_seconds: Number(document.getElementById("kv-cache-idle")?.value) || 8,
        slot_wait_seconds: Number(document.getElementById("kv-cache-slot-wait")?.value) || 120,
      };
      try {
        await api("/api/kv-cache", { method: "POST", body: JSON.stringify(body) });
        refreshKvCacheUi();
      } catch (error) {
        showToast(error.message || "Could not save KV cache settings.", "error");
      }
    });
  });
  document.getElementById("kv-cache-clear")?.addEventListener("click", async () => {
    try {
      await api("/api/kv-cache/clear", { method: "POST" });
      showToast("KV cache cleared.");
      refreshKvCacheUi();
    } catch (error) {
      showToast(error.message || "Could not clear the KV cache.", "error");
    }
  });
  document.getElementById("toggle-unified-router")?.addEventListener("click", (event) => {
    event.preventDefault();
    const want = !appSettings.unified_router_enabled;
    saveSettings({ unified_router_enabled: want }, want ? "Unified /v1 router enabled." : "Unified /v1 router disabled.").catch((error) => {
      showToast(error.message || "Could not update the /v1 router.", "error");
    });
  });
  [
    ["toggle-chat-time", "chat_time_context_enabled", "Chat time"],
    ["toggle-auto-restore", "auto_restore_enabled", "Auto-restore on startup"],
    ["toggle-auto-restart", "auto_restart_enabled", "Auto-restart crashed servers"],
    ["toggle-radar-predownload", "radar_predownload_enabled", "GGUF-Radar pre-download check"],
  ].forEach(([id, key, label]) => {
    document.getElementById(id)?.addEventListener("click", (event) => {
      event.preventDefault();
      const want = appSettings[key] === false;
      saveSettings({ [key]: want }, `${label} ${want ? "on" : "off"}.`).catch((error) => {
        showToast(error.message || "Could not update settings.", "error");
      });
    });
  });
  document.getElementById("chat-timezone-save")?.addEventListener("click", () => {
    const input = document.getElementById("chat-timezone");
    const value = String(input?.value || "").trim();
    saveSettings({ chat_timezone: value }, value ? `Chat time zone set to ${value}.` : "Chat time zone set to the server zone.").catch((error) => {
      showToast(error.message || "Could not save the time zone.", "error");
    });
  });
  document.getElementById("chat-timezone-browser")?.addEventListener("click", () => {
    const zone = browserTimeZone();
    const input = document.getElementById("chat-timezone");
    if (!zone || !input) return;
    input.value = zone;
    saveSettings({ chat_timezone: zone }, `Chat time zone set to ${zone}.`).catch((error) => {
      showToast(error.message || "Could not save the time zone.", "error");
    });
  });
  document.getElementById("market-connections")?.addEventListener("change", (event) => {
    const value = Math.max(1, Math.min(16, Math.round(Number(event.target.value) || 8)));
    saveSettings({ download_connections: value }, `Downloads use ${value} connection${value === 1 ? "" : "s"}.`).catch((error) => {
      showToast(error.message || "Could not update settings.", "error");
    });
  });
  document.getElementById("before-chat-timeout")?.addEventListener("change", (event) => {
    const value = Math.round(Number(event.target.value));
    if (!Number.isFinite(value) || value < 5 || value > 900) {
      showToast("Plugin chat command limit must be between 5 and 900 seconds.", "error");
      event.target.value = String(Number(appSettings.before_chat_timeout_seconds) || 45);
      return;
    }
    saveSettings({ before_chat_timeout_seconds: value }, "Plugin chat command limit set to " + value + " s.").catch((error) => {
      showToast(error.message || "Could not update settings.", "error");
      event.target.value = String(Number(appSettings.before_chat_timeout_seconds) || 45);
    });
  });
  document.getElementById("strata-gpu-release-wait")?.addEventListener("change", (event) => {
    const value = Math.round(Number(event.target.value));
    if (!Number.isFinite(value) || value < 5 || value > 120) {
      showToast("Strata GPU release wait must be between 5 and 120 seconds.", "error");
      event.target.value = String(Number(appSettings.strata_gpu_release_wait_seconds) || 30);
      return;
    }
    saveSettings({ strata_gpu_release_wait_seconds: value }, "Strata GPU release wait set to " + value + " s.").catch((error) => {
      showToast(error.message || "Could not update settings.", "error");
      event.target.value = String(Number(appSettings.strata_gpu_release_wait_seconds) || 30);
    });
  });
  document.getElementById("preset-start-timeout")?.addEventListener("change", (event) => {
    const value = Math.round(Number(event.target.value));
    if (!Number.isFinite(value) || value < 30 || value > 3600) {
      showToast("Preset start timeout must be between 30 and 3600 seconds.", "error");
      event.target.value = String(Number(appSettings.preset_start_timeout_seconds) || 600);
      return;
    }
    saveSettings({ preset_start_timeout_seconds: value }, "Preset start timeout set to " + value + " s.").catch((error) => {
      showToast(error.message || "Could not update settings.", "error");
      event.target.value = String(Number(appSettings.preset_start_timeout_seconds) || 600);
    });
  });
  document.getElementById("nonstream-timeout")?.addEventListener("change", (event) => {
    const value = Math.round(Number(event.target.value));
    if (!Number.isFinite(value) || value < 30 || value > 86400) {
      showToast("Non-streamed request timeout must be between 30 and 86400 seconds.", "error");
      event.target.value = String(Number(appSettings.nonstream_timeout_seconds) || 600);
      return;
    }
    saveSettings({ nonstream_timeout_seconds: value }, "Non-streamed request timeout set to " + value + " s.").catch((error) => {
      showToast(error.message || "Could not update settings.", "error");
      event.target.value = String(Number(appSettings.nonstream_timeout_seconds) || 600);
    });
  });
  document.getElementById("max-auto-restarts")?.addEventListener("change", (event) => {
    const value = Math.max(0, Math.min(20, Math.round(Number(event.target.value) || 0)));
    event.target.value = String(value);
    saveSettings({ max_auto_restarts: value }, `Max auto-restarts set to ${value}.`).catch((error) => {
      showToast(error.message || "Could not update settings.", "error");
    });
  });
  document.getElementById("library-radar-scan")?.addEventListener("click", (event) => {
    event.preventDefault();
    radarScanLibrary();
  });
  document.getElementById("radar-show-results")?.addEventListener("click", () => {
    const list = document.getElementById("radar-results-list");
    const btn = document.getElementById("radar-show-results");
    if (!list) return;
    const open = list.hidden;
    list.hidden = !open;
    btn?.setAttribute("aria-expanded", open ? "true" : "false");
    if (btn) btn.textContent = open ? "Hide results" : "Show results";
    if (!open) return;
    const rows = libraryModels.filter((model) => model.radar);
    list.replaceChildren(...(rows.length ? rows : [{ name: "Nothing scanned yet", radar: { verdict: "" } }]).map((model) => {
      const li = document.createElement("li");
      const verdict = model.radar?.verdict || "—";
      li.textContent = `${model.name || "Model"} — ${verdict === "CLEAN" ? "Clean" : verdict === "WARNING" ? "Warning" : verdict === "MALICIOUS" ? "Malicious" : verdict || "Not scanned"}`;
      return li;
    }));
  });
  document.getElementById("radar-settings-scan")?.addEventListener("click", (event) => {
    event.preventDefault();
    radarScanLibrary();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") refreshServersFromBackend();
  });
  window.setInterval(() => {
    if (document.visibilityState === "visible") refreshServersFromBackend();
  }, 20000);
  startRuntimeSync();
  document.getElementById("updates-check")?.addEventListener("click", (event) => {
    event.preventDefault();
    checkUpdates();
  });
  document.getElementById("updates-rollback")?.addEventListener("click", (event) => {
    event.preventDefault();
    rollbackCore();
  });

  initUploadShell();
  initMarketplace({
    api,
    showToast,
    showBusy,
    hideBusy,
    refreshLibrary,
    formatDataSize,
    notify: notifyOnly,
    isMarketplaceVisible: () => document.getElementById("view-marketplace")?.hidden === false,
  });
  initLoraMarket({ api, toast: (msg, kind = "info") => showToast(msg, kind) });
  initNotifications({
    formatDataSize,
    getUploadJob: () => uploadJob,
    cancelUpload: cancelActiveUpload,
    closeUserMenu,
  });
  initCopyLocal({
    api,
    formatDataSize,
    showToast,
    refreshLibrary,
    pushNotification,
  });
  applyLogSettings();
  bindSliders(document);
  logState.lines.push({
    time: nowStamp(),
    level: "INFO",
    source: servers[0].name,
    instance: servers[0].id,
    msg: `status=stopped · ${serverLabel(servers[0])}`,
  });
  renderInstances();
  paintIdleCharts();
  bindDevEmulatorCard();
  bindInferenceKeyCard();
  bindStatusKeyCard();
  startAuthenticatedApp();
}

async function startAuthenticatedApp() {
  const status = await initAuth({
    api,
    showToast,
    closeNotifications,
    onAuthenticated: () => loadDashboardData(),
  });
  if (status.login_required && !status.authenticated) return;
  loadDashboardData();
}

function loadDashboardData() {
  loadVersion();
  Promise.all([
    loadServersFromBackend().catch(() => {
      serverSyncReady = false;
    }),
    pullServerRuntimes({ render: true }).catch(() => {}),
  ]).then(() => {
    renderInstances();
  });
  refreshLibrary().catch((error) => {
    showToast(error.message || "Could not load the model library.");
  });
  loadLicense().catch((error) => {
    showToast(error.message || "Could not load the license state.");
  });
  loadGpus().catch((error) => {
    showToast(error.message || "Could not load the GPU list.");
  });
  loadSettings().catch((error) => {
    showToast(error.message || "Could not load settings.");
  });
  startTelemetry().catch(() => {
    setTelemetryStatus("reconnect");
  });
  loadDevEmulatorSetting().catch(() => {});
  loadServerDefaults().catch(() => {});
  loadInferenceKey().then(() => renderInferenceKeyUi()).catch(() => {});
  loadStatusKey().then(() => renderStatusKeyUi()).catch(() => {});
  pullBackendLogs().catch(() => {});
  loadUpdatesStatus().catch(() => {});
  initStage3({
    api,
    showToast,
    refreshLibrary: () => refreshLibrary(),
    reloadAll: () => window.location.reload(),
  });
  initCluster({
    api,
    showToast,
    featureAllowed: (name) => featureAllowed(name),
    setGauge,
    drawSparkline,
    chartStyles,
    paintHostCharts: () => paintIdleCharts(),
    gpuSelection: () => telemetryGpuSelection(),
    setGaugeRings,
    gpuRingColor,
    formatGb,
    formatWatts,
  });
  initTokenUsage({ api, showToast });
  document.getElementById("temp-history-save")?.addEventListener("click", async () => {
    try {
      showTempHistorySettings(await api("/api/temps/settings", { method: "POST", body: JSON.stringify({
        interval_s: Number(document.getElementById("temp-history-interval")?.value),
        hours: Number(document.getElementById("temp-history-hours")?.value),
      }) }));
      showToast("Temperature history settings saved.");
    } catch (error) {
      showToast(error.message || "Could not save temperature history settings.", "error");
    }
  });
  document.getElementById("temp-history-close")?.addEventListener("click", () => {
    const modal = document.getElementById("temp-history-modal");
    if (modal) modal.hidden = true;
  });
  document.querySelector("[data-close-temp-history]")?.addEventListener("click", () => {
    const modal = document.getElementById("temp-history-modal");
    if (modal) modal.hidden = true;
  });
  document.querySelectorAll("#temp-history-range [data-hours]").forEach((btn) => {
    btn.addEventListener("click", () => {
      tempHistoryRangeHours = Number(btn.dataset.hours) || 72;
      document.querySelectorAll("#temp-history-range [data-hours]").forEach((other) => {
        const active = other === btn;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-checked", active ? "true" : "false");
      });
      if (tempHistoryCache) drawTempHistory(tempHistoryCache);
    });
  });
  document.getElementById("topbar-temps")?.addEventListener("click", () => openTempHistory());
  document.getElementById("topbar-tg")?.addEventListener("click", () => openTelemetryHistory("tg"));
  document.getElementById("topbar-pp")?.addEventListener("click", () => openTelemetryHistory("pp"));
  initUsageCard({ api, showToast, isDashboardVisible: dashboardVisible });
  initStage4({
    api,
    showToast,
    getServers: () => servers,
    getModels: () => libraryModels,
    isPro: () => isPro(),
    refreshEngines: () => refreshEngines(),
  });
  initMedia({ api, showToast, refreshEngines: () => refreshEngines() }); // v1.5.7 Stage 4c-4
  window.addEventListener("anvil:reload-overview", () => reloadOverview().catch(() => {}));
  loadCustomPresets().catch(() => {});
}

init();
