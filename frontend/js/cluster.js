/* Stage 4c-5: Cluster Control (master side UI).
 * Pro feature (v1.5.9): shown only when featureAllowed("cluster_control") (from GET /api/license);
 * on Free the tab shows a "Pro feature" notice and the API is never called. */

import { TELEMETRY_CLUSTER_POLL_MS } from "./telemetry_config.js";

let ctx = { api: null, showToast: () => {}, featureAllowed: () => false };
let visible = false;

function clusterAllowed() {
  try {
    return Boolean(ctx.featureAllowed("cluster_control"));
  } catch {
    return false;
  }
}

/** Show the Cluster panel on Pro, or the "Pro feature" notice on Free. Called on every licence change. */
export function applyClusterGate() {
  const allowed = clusterAllowed();
  const notice = document.getElementById("cluster-pro-notice");
  const root = document.getElementById("cluster-root");
  const badge = document.getElementById("cluster-tab-pro");
  if (notice) notice.hidden = allowed;
  if (root) root.hidden = !allowed;
  if (badge) badge.hidden = allowed;
  if (!allowed) {
    lastState = null;
    revealedToken = "";
    joinCommands = { command: "", windows_command: "", windows_cmd_command: "" };
    const commandBox = document.getElementById("cluster-command");
    if (commandBox) commandBox.value = "";
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  } else if (visible && !pollTimer) {
    setClusterVisible(true);
  } else if (!lastState) {
    loadCluster();
  }
  window.dispatchEvent(new CustomEvent("anvil:cluster", { detail: lastState }));
}
let bound = false;
let pollTimer = null;
let lastState = null;
let revealedToken = "";
const JOIN_PLATFORM_KEY = "anvil.cluster.joinPlatform";
const JOIN_PLATFORMS = {
  linux: { key: "command", hint: "Paste into a terminal as a user with sudo." },
  "windows-ps": { key: "windows_command", hint: "Paste into PowerShell 5.1 or 7. Not Command Prompt." },
  "windows-cmd": { key: "windows_cmd_command", hint: "Paste into Command Prompt (cmd.exe). Not PowerShell." },
};
let joinCommands = { command: "", windows_command: "", windows_cmd_command: "" };
let joinPlatform = "linux";

const STATUS_LABEL = {
  online: "Online",
  degraded: "RPC down",
  mismatch: "RPC version mismatch",
  stale: "Late",
  offline: "Offline",
  disabled: "Disabled",
};

function mismatchLabel(worker) {
  if (!worker?.build_mismatch) return "";
  const master = lastState?.llama_build || "?";
  const workerBuild = (worker.rpc || {}).build || "?";
  return `RPC version mismatch: master ${master}, worker ${workerBuild}`;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("data-")) node.setAttribute(key, value);
    else if (key === "hidden") node.hidden = Boolean(value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function gb(bytes) {
  const num = Number(bytes);
  if (!Number.isFinite(num) || num <= 0) return "–";
  return `${(num / 1024 ** 3).toFixed(1)} GB`;
}

function cacheSize(bytes) {
  const num = Number(bytes);
  if (!Number.isFinite(num) || num <= 0) return "0 B";
  if (num < 1024 ** 2) return `${(num / 1024).toFixed(0)} KB`;
  if (num < 1024 ** 3) return `${(num / 1024 ** 2).toFixed(0)} MB`;
  return `${(num / 1024 ** 3).toFixed(1)} GB`;
}

function ago(seconds) {
  if (seconds === null || seconds === undefined) return "never";
  const s = Math.max(0, Math.round(Number(seconds)));
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  return `${Math.round(s / 3600)}h ago`;
}

export function clusterWorkers() {
  return lastState?.workers || [];
}

function masterAddress() {
  return window.location.origin;
}

async function loadCluster({ quiet = true } = {}) {
  if (!ctx.api || !clusterAllowed()) return null;
  try {
    lastState = await ctx.api("/api/cluster");
    renderCluster();
    window.dispatchEvent(new CustomEvent("anvil:cluster", { detail: lastState }));
  } catch (error) {
    if (!quiet) ctx.showToast(`Cluster: ${error.message}`, "error");
  }
  return lastState;
}


function hostedModelCells(worker) {
  const hosted = (worker.endpoints || []).filter((entry) => entry && entry.model && entry.url);
  if (!hosted.length) return [el("span", { class: "hint", text: "—" })];
  return hosted.map((entry) =>
    el("div", { class: "cluster-hosted" }, el("strong", { text: entry.model }), el("br"), el("small", { class: "hint", text: entry.url })),
  );
}

function fmtCount(value) {
  const n = Math.max(0, Math.round(Number(value) || 0));
  return n.toLocaleString();
}

function fmtTps(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return "0";
  return n >= 100 ? String(Math.round(n)) : n.toFixed(1);
}

const SERVER_STATE_LABEL = { loading: "Loading", running: "Running" };

/* v1.5.10i: live request stats of the server using this worker (same numbers as the Servers card). */
function liveStatsBlock(item) {
  const live = item.live;
  if (item.status !== "running" || !live || !live.available) return null;
  const stat = (key, label, value, unit) =>
    el("div", { class: "cluster-live-stat", "data-stat": key },
      el("dt", { text: label }),
      el("dd", {}, el("span", { class: "cluster-live-value", text: value }), unit ? el("span", { class: "cluster-live-unit", text: ` ${unit}` }) : null));
  const grid = el("dl", { class: "cluster-live-grid" },
    stat("pp", "Prompt", fmtTps(live.prompt_tokens_per_sec), "tok/s"),
    stat("tg", "Generate", fmtTps(live.tokens_per_sec), "tok/s"),
    stat("reply", "Reply", fmtCount(live.tokens_generated), "tokens"));
  const nodes = [grid];
  const progress = live.prompt_progress_percent;
  if (progress != null && Number.isFinite(Number(progress))) {
    const pct = Math.max(0, Math.min(100, Number(progress)));
    nodes.push(el("div", { class: "cluster-live-line hint", text: `Prompt read ${Math.round(pct)}%` }));
  }
  if (live.context_total != null && Number(live.context_total) > 0) {
    const used = Math.max(0, Number(live.context_used) || 0);
    const total = Number(live.context_total);
    const track = el("div", { class: "cluster-live-bar", "aria-hidden": "true" }, el("div", { class: "cluster-live-bar-fill" }));
    track.firstChild.style.setProperty("--progress", `${Math.max(0, Math.min(100, (used / total) * 100))}%`);
    nodes.push(el("div", { class: "cluster-live-line" }, el("span", { class: "hint", text: "Context " }), `${fmtCount(used)} / ${fmtCount(total)}`), track);
  } else {
    nodes.push(el("div", { class: "cluster-live-line hint", text: "Context: not reported (/slots off)" }));
  }
  return el("div", { class: `cluster-live${live.busy ? " is-busy" : ""}`, "aria-label": "Live server stats" }, ...nodes);
}

function usedByCells(worker) {
  const servers = (worker.servers || []).filter((item) => item && (item.name || item.id));
  if (!servers.length) return [el("span", { class: "hint", text: "—" })];
  return servers.map((item) => {
    const name = item.name || item.id;
    const model = String(item.model || "").trim();
    const state = String(item.status || "").toLowerCase();
    const stateLabel = SERVER_STATE_LABEL[state] || (state ? state[0].toUpperCase() + state.slice(1) : "");
    const box = el("div", { class: "cluster-hosted cluster-usedby" },
      el("div", {}, el("span", { text: name }), stateLabel ? el("span", { class: `pill cluster-server-state is-${state}`, text: stateLabel }) : null),
      model ? el("strong", { class: "cluster-usedby-model", text: model, title: model }) : null,
      state === "loading" && item.load_stage ? el("small", { class: "hint", text: item.load_stage }) : null,
      liveStatsBlock(item));
    return box;
  });
}

/* v1.5.10i: per-worker "Clear cache" (RPC tensor cache on the worker). */
function cacheClearStatus(worker) {
  const cc = worker.cache_clear || {};
  const state = cc.state || "";
  if (!state) {
    if (cc.supported === false) return el("div", { class: "hint cluster-cache-state", text: "Clear cache: update the worker to use this" });
    return null;
  }
  let text = "";
  let cls = "";
  if (state === "pending") text = cc.message || "Cache clear: pending (sent on the next heartbeat)";
  else if (state === "clearing") text = "Cache clear: clearing…";
  else if (state === "done") text = `Cache cleared · freed ${cacheSize(cc.freed_bytes)}`;
  else if (state === "failed") { text = `Cache clear failed${cc.message ? `: ${cc.message}` : ""}`; cls = " cluster-warn"; }
  else if (state === "unsupported") { text = "Clear cache: update the worker to use this"; cls = " cluster-warn"; }
  if (!text) return null;
  if (state === "pending" && cc.message) text = `Cache clear: pending — ${cc.message}`;
  return el("div", { class: `hint cluster-cache-state is-${state}${cls}`, text });
}

function cacheClearButton(worker) {
  const cc = worker.cache_clear || {};
  const busy = cc.state === "pending" || cc.state === "clearing";
  const unsupported = cc.supported === false;
  return el("button", {
    type: "button",
    class: "btn btn-ghost btn-compact",
    "data-cluster-action": "clear-cache",
    "data-worker": worker.id,
    disabled: busy || unsupported,
    title: unsupported ? "Update the worker to use this (re-run worker setup, option 1)." : "Stop rpc-server on this worker, empty its RPC tensor cache and start rpc-server again.",
    text: busy ? "Clearing…" : "Clear cache",
  });
}

/* v1.6.1: master → worker model copy and rpc-server auto-update status. */
function modelCopyStatus(worker) {
  const mc = worker.model_copy || {};
  if (!mc.state) return null;
  const name = mc.name || "model";
  if (mc.state === "pending") return el("div", { class: "hint cluster-copy-state", text: `Copy ${name}: waiting for the worker…` });
  if (mc.state === "copying" || mc.state === "cancelling") {
    const bar = el("progress", { class: "cluster-copy-bar", max: "100", value: String(mc.percent || 0) });
    return el("div", { class: "hint cluster-copy-state" },
      `${mc.state === "cancelling" ? "Cancelling" : "Copying"} ${name}: ${cacheSize(mc.bytes)} / ${cacheSize(mc.total)} (${mc.percent || 0}%) `, bar);
  }
  if (mc.state === "done") return el("div", { class: "hint cluster-copy-state", text: `Copied ${name}${mc.path ? ` to ${mc.path}` : ""}` });
  if (mc.state === "cancelled") return el("div", { class: "hint cluster-copy-state", text: `Copy of ${name} cancelled` });
  return el("div", { class: "hint cluster-copy-state cluster-warn", text: `Copy of ${name} failed${mc.error ? `: ${mc.error}` : ""}` });
}

function rpcUpdateStatus(worker) {
  const up = worker.rpc_update || {};
  if (!up.state || (up.state === "done" && Date.now() / 1000 - Number(up.ts || 0) > 600)) return null;
  const text = {
    updating: `Updating rpc-server to ${up.build}…`,
    waiting: `rpc-server update to ${up.build} waits until it is not in use`,
    done: up.message || `rpc-server updated to ${up.build}`,
    failed: `rpc-server update to ${up.build} failed${up.message ? `: ${up.message}` : ""}`,
  }[up.state];
  return text ? el("div", { class: `hint${up.state === "failed" ? " cluster-warn" : ""}`, text }) : null;
}

function modelCopyButton(worker) {
  const mc = worker.model_copy || {};
  const busy = ["pending", "copying", "cancelling"].includes(mc.state);
  if (busy) {
    return el("button", { type: "button", class: "btn btn-ghost btn-compact", "data-cluster-action": "cancel-copy", "data-worker": worker.id, text: "Cancel copy" });
  }
  return el("button", {
    type: "button",
    class: "btn btn-ghost btn-compact",
    "data-cluster-action": "copy-model",
    "data-worker": worker.id,
    disabled: worker.can_copy_model === false,
    title: worker.can_copy_model === false ? "Update the worker to use this (re-run worker setup, option 1)." : "Copy a GGUF model from this master to the worker's models folder.",
    text: "Copy model",
  });
}

let copyDialog = null;

async function openCopyDialog(worker) {
  if (!copyDialog) {
    copyDialog = el("dialog", { class: "cluster-copy-dialog", "aria-label": "Copy a model to a worker" });
    document.body.append(copyDialog);
  }
  let models = [];
  try {
    const payload = await ctx.api("/api/models");
    models = (payload.models || []).filter((m) => String(m.filename || "").toLowerCase().endsWith(".gguf") && !m.is_projector && !m.diffusion_role && !m.split_missing);
  } catch (error) {
    ctx.showToast(error.message, "error");
    return;
  }
  const select = el("select", { "aria-label": "Model" }, ...models.map((m) => el("option", { value: m.path, text: `${m.name} · ${m.size_human || ""}` })));
  const note = el("p", { class: "hint", text: `The file goes to the worker's models folder (data folder / models). Copies resume if interrupted.` });
  const go = el("button", { type: "button", class: "btn btn-accent btn-compact", text: "Copy", disabled: !models.length });
  const cancel = el("button", { type: "button", class: "btn btn-ghost btn-compact", text: "Close" });
  copyDialog.replaceChildren(
    el("h3", { text: `Copy a model to ${worker.name || worker.id}` }),
    models.length ? el("label", { class: "field" }, el("span", { text: "Model" }), select) : el("p", { class: "hint", text: "No GGUF models in the Library." }),
    note,
    el("div", { class: "btn-row" }, cancel, go),
  );
  cancel.addEventListener("click", () => copyDialog.close());
  go.addEventListener("click", async () => {
    go.disabled = true;
    try {
      await ctx.api(`/api/cluster/workers/${encodeURIComponent(worker.id)}/copy-model`, { method: "POST", body: JSON.stringify({ model: select.value }) });
      ctx.showToast(`Copying to ${worker.name || worker.id}…`, "info");
      copyDialog.close();
      loadCluster();
    } catch (error) {
      ctx.showToast(error.message, "error");
      go.disabled = false;
    }
  });
  copyDialog.showModal();
}

/* v1.6.1: Telemetry card "Source" dropdown — this host or one cluster worker. */
let telemetrySource = "host";
let telemetryTimer = null;

function fillTelemetrySources(state) {
  const field = document.getElementById("telemetry-source-field");
  const select = document.getElementById("telemetry-source");
  if (!field || !select) return;
  const workers = clusterAllowed() ? state?.workers || [] : [];
  field.hidden = workers.length === 0;
  if (select.matches(":focus")) return;
  const options = [el("option", { value: "host", text: "This host" }), ...workers.map((w) => el("option", { value: w.id, text: `Worker: ${w.name || w.id}` }))];
  select.replaceChildren(...options);
  if (!workers.some((w) => w.id === telemetrySource)) telemetrySource = "host";
  select.value = telemetrySource;
  applyTelemetrySource(state);
}

/* v1.6.2e: a picked worker gets the SAME gauges + sparklines as the host. We clone the host's
 * .metrics markup once, so it always looks identical, and fill the copy from the worker's heartbeat
 * (gauges) and its short history (sparklines). The copy uses .worker-chart canvases and its own
 * ids, so the host's websocket repaint never touches it and it never touches the host's elements. */
let workerHistory = { id: "", data: null };
let workerHistoryBusy = false;

function buildWorkerMetrics() {
  const host = document.querySelector(".telemetry-card > .metrics");
  if (!host) return null;
  const copy = host.cloneNode(true);
  copy.hidden = false;
  copy.classList.add("worker-metrics");
  copy.removeAttribute("id");
  copy.querySelectorAll("[id]").forEach((node) => node.removeAttribute("id"));
  copy.querySelectorAll("canvas.idle-chart").forEach((canvas) => canvas.classList.replace("idle-chart", "worker-chart"));
  copy.querySelectorAll(".chart-wrap").forEach((wrap) => {
    wrap.classList.remove("is-history-link");
    ["tabindex", "role", "aria-label", "title", "data-history-bound"].forEach((name) => wrap.removeAttribute(name));
  });
  /* Keep Used / Available from the memory breakdown; Cached and mmap are host-only. */
  copy.querySelectorAll(".ram-breakdown > div").forEach((row) => {
    const label = row.querySelector("dt")?.textContent.trim();
    if (label !== "Used" && label !== "Available") row.remove();
    else row.dataset.ramRow = label.toLowerCase();
  });
  return copy;
}

function finiteOr(value, fallback = null) {
  const num = Number(value);
  return value !== null && value !== undefined && value !== "" && Number.isFinite(num) ? num : fallback;
}

/* The GPU the worker view shows: the Telemetry GPU dropdown's choice when the worker has that index,
 * "all" (or no match) → all of the worker's GPUs combined, like the host. */
function pickWorkerGpu(gpus) {
  if (!gpus.length) return null;
  let choice = "all";
  try { choice = String(ctx.gpuSelection ? ctx.gpuSelection() : "all"); } catch { choice = "all"; }
  if (choice !== "all") {
    const match = gpus.find((gpu) => String(gpu.index ?? "") === choice);
    if (match) return { ...match, count: 1, key: String(match.index) };
  }
  const withPower = (gpu, count, key) => {
    const powers = (count === 1 ? [gpu] : gpus).map((item) => finiteOr(item.power_w)).filter((value) => value !== null);
    const limits = (count === 1 ? [gpu] : gpus).map((item) => finiteOr(item.power_limit_w)).filter((value) => value !== null);
    return {
      ...gpu,
      count,
      key,
      power_w: powers.length ? powers.reduce((sum, value) => sum + value, 0) : null,
      power_limit_w: limits.length ? limits.reduce((sum, value) => sum + value, 0) : null,
    };
  };
  if (gpus.length === 1) return withPower(gpus[0], 1, String(gpus[0].index ?? 0));
  const used = gpus.reduce((sum, gpu) => sum + (finiteOr(gpu.vram_used, 0)), 0);
  const total = gpus.reduce((sum, gpu) => sum + (finiteOr(gpu.vram_total, 0)), 0);
  const temps = gpus.map((gpu) => finiteOr(gpu.temp)).filter((value) => value !== null);
  return withPower({
    name: `${gpus.length} GPUs`,
    util: gpus.reduce((sum, gpu) => sum + (finiteOr(gpu.util, 0)), 0) / gpus.length,
    vram_used: used,
    vram_total: total,
    temp: temps.length ? Math.max(...temps) : null,
  }, gpus.length, "all");
}

function workerSeries(history, gpu, count) {
  const cpu = history?.cpu || [];
  const ram = history?.ram || [];
  const zeros = new Array(Math.max(cpu.length, 1)).fill(0);
  const out = { cpu, ram, gpu: zeros, vram: zeros };
  const all = history?.gpus || {};
  const keys = Object.keys(all);
  if (!gpu || !keys.length) return out;
  const chosen = gpu.key !== "all" && all[gpu.key] ? [all[gpu.key]] : keys.map((key) => all[key]);
  const mean = (field) => cpu.map((_, i) => chosen.reduce((sum, entry) => sum + (finiteOr(entry[field]?.[i], 0)), 0) / chosen.length);
  out.gpu = mean("util");
  out.vram = mean("vram");
  return out;
}

function paintWorkerMetrics(worker, scope) {
  const tele = worker.telemetry || {};
  const info = worker.info || {};
  const setGauge = ctx.setGauge;
  if (!scope || !setGauge) return;
  const fmt = (bytes) => (ctx.formatGb ? ctx.formatGb(Number(bytes) / 1024 ** 3) : gb(bytes));
  const seen = Object.keys(tele).length > 0;
  const percent = (value) => (finiteOr(value) === null ? null : Number(value));

  const cpu = percent(tele.cpu_percent);
  const cores = info.cpu_count ? `${info.cpu_count} cores` : "CPU";
  const load = (tele.load || []).length ? `Load ${tele.load.map((n) => Number(n).toFixed(2)).join(" ")}` : "CPU";
  setGauge("cpu", cpu ?? 0, cpu === null ? "–" : `${cpu.toFixed(1)}%`, seen ? cores : "no data", load, `CPU utilisation ${cpu ?? 0} percent`, scope);

  const total = finiteOr(tele.ram_total) ?? finiteOr(info.ram_total);
  const used = finiteOr(tele.ram_used);
  const ramPct = total && used !== null ? (used / total) * 100 : null;
  const ramSub = total && used !== null ? `${fmt(used)} / ${fmt(total)}` : (seen ? "–" : "no data");
  setGauge("ram", ramPct ?? 0, ramPct === null ? "–" : `${ramPct.toFixed(1)}%`, ramSub, "System memory", `System memory ${ramPct === null ? 0 : ramPct.toFixed(1)} percent`, scope);
  const available = finiteOr(tele.ram_available);
  scope.querySelector('[data-ram-row="used"] dd')?.replaceChildren(used === null ? "—" : fmt(used));
  scope.querySelector('[data-ram-row="available"] dd')?.replaceChildren(available !== null ? fmt(available) : (total && used !== null ? fmt(Math.max(0, total - used)) : "—"));

  const gpu = pickWorkerGpu((tele.gpus || []).filter((item) => item && typeof item === "object"));
  const workerGpuList = (tele.gpus || []).filter((item) => item && typeof item === "object")
    .slice().sort((a, b) => Number(a.index ?? 0) - Number(b.index ?? 0));
  const workerRings = ctx.setGaugeRings && gpu && gpu.key === "all" && workerGpuList.length >= 2 ? workerGpuList : null;
  if (!seen) {
    setGauge("gpu", 0, "–", "–", "no data", "GPU utilisation not reported", scope);
    setGauge("vram", 0, "–", "–", "no data", "VRAM usage not reported", scope);
  } else if (!gpu) {
    setGauge("gpu", 0, "0%", "No GPU", "No GPU detected", "GPU utilisation 0 percent, no GPU detected", scope);
    setGauge("vram", 0, "0%", "No GPU", "No GPU detected", "VRAM usage 0 percent, no GPU detected", scope);
  } else {
    const util = finiteOr(gpu.util, 0);
    const temp = finiteOr(gpu.temp) !== null ? `${Math.round(gpu.temp)}°C` : "live";
    const name = gpu.name || "GPU";
    const power = ctx.formatWatts && gpu.power_w != null
      ? (gpu.power_limit_w != null ? `${ctx.formatWatts(gpu.power_w)} W / ${ctx.formatWatts(gpu.power_limit_w)} W` : `${ctx.formatWatts(gpu.power_w)} W`)
      : name;
    setGauge("gpu", util, `${Math.round(util)}%`, temp, power, `GPU utilisation ${Math.round(util)} percent`, scope);
    const vtotal = finiteOr(gpu.vram_total, 0);
    const vused = finiteOr(gpu.vram_used, 0);
    const vpct = vtotal > 0 ? (vused / vtotal) * 100 : 0;
    setGauge("vram", vpct, `${Math.round(vpct)}%`, vtotal > 0 ? `${fmt(vused)} / ${fmt(vtotal)}` : "–", name, `VRAM usage ${Math.round(vpct)} percent`, scope);
  }

  if (ctx.setGaugeRings) {
    const shown = seen ? workerRings : null;
    const lbl = (g, i) => `GPU${g.index ?? i}`;
    ctx.setGaugeRings("gpu", shown && shown.map((g, i) => ({ percent: finiteOr(g.util, 0), label: lbl(g, i) })), scope);
    ctx.setGaugeRings("vram", shown && shown.map((g, i) => {
      const vt = finiteOr(g.vram_total, 0);
      return { percent: vt > 0 ? (finiteOr(g.vram_used, 0) / vt) * 100 : 0, label: lbl(g, i) };
    }), scope);
  }
  if (!ctx.drawSparkline) return;
  const history = workerHistory.id === worker.id ? workerHistory.data : null;
  const series = workerSeries(history, gpu, gpu?.count || 0);
  const look = ctx.chartStyles ? ctx.chartStyles() : undefined;
  const histGpus = history?.gpus || {};
  const histKeys = Object.keys(histGpus).sort((a, b) => Number(a) - Number(b));
  scope.querySelectorAll("canvas.worker-chart").forEach((canvas) => {
    const key = canvas.dataset.series || "";
    canvas._gpuLines = workerRings && histKeys.length >= 2 && (key === "gpu" || key === "vram")
      ? histKeys.map((k, i) => ({ color: ctx.gpuRingColor ? ctx.gpuRingColor(i) : "#2bb5a8", values: (histGpus[k][key === "gpu" ? "util" : "vram"] || []).map((v) => finiteOr(v, 0)) }))
      : null;
    ctx.drawSparkline(canvas, series[key] || [], key, look);
  });
}

function workerStatusLine(worker) {
  const rpc = worker.rpc || {};
  return `${worker.name || worker.id} · ${STATUS_LABEL[worker.status] || worker.status} · seen ${ago(worker.last_seen_ago)} · rpc ${rpc.label || rpc.state || "?"}`;
}

function applyTelemetrySource(state = lastState) {
  const panel = document.getElementById("worker-telemetry");
  const card = panel?.closest(".telemetry-card");
  const metrics = card?.querySelector(":scope > .metrics:not(.worker-metrics)");
  if (!panel || !metrics) return;
  const worker = telemetrySource === "host" ? null : (state?.workers || []).find((w) => w.id === telemetrySource);
  const kicker = document.getElementById("telemetry-kicker");
  if (!worker) {
    const wasWorker = card.classList.contains("is-worker-source");
    panel.hidden = true;
    panel.replaceChildren();
    delete panel.dataset.workerId;
    metrics.hidden = false;
    card.classList.remove("is-worker-source");
    if (kicker && kicker.dataset.hostText) kicker.textContent = kicker.dataset.hostText;
    if (wasWorker && ctx.paintHostCharts) ctx.paintHostCharts();
    return;
  }
  if (kicker) {
    if (!kicker.dataset.hostText && !card.classList.contains("is-worker-source")) kicker.dataset.hostText = kicker.textContent;
    kicker.textContent = `Cluster worker ${worker.name || worker.id}`;
  }
  card.classList.add("is-worker-source");
  const strip = document.getElementById("worker-gpu-strip");
  if (strip) strip.hidden = true;
  metrics.hidden = true;
  panel.hidden = false;
  if (panel.dataset.workerId !== worker.id || !panel.querySelector(".worker-metrics")) {
    const copy = buildWorkerMetrics();
    panel.replaceChildren(el("p", { class: "hint worker-status-line" }), ...(copy ? [copy] : []));
    panel.dataset.workerId = worker.id;
  }
  const line = panel.querySelector(".worker-status-line");
  if (line) line.textContent = workerStatusLine(worker);
  const scope = panel.querySelector(".worker-metrics");
  if (scope) paintWorkerMetrics(worker, scope);
}

async function refreshWorkerHistory() {
  const id = telemetrySource;
  if (id === "host" || !ctx.api || workerHistoryBusy) return;
  workerHistoryBusy = true;
  try {
    const data = await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}/history`);
    if (telemetrySource === id) {
      workerHistory = { id, data };
      applyTelemetrySource();
    }
  } catch {
    /* the gauges still work from the heartbeat; the charts just stay as they were */
  } finally {
    workerHistoryBusy = false;
  }
}

function bindTelemetrySource() {
  const select = document.getElementById("telemetry-source");
  if (!select) return;
  select.addEventListener("change", () => {
    telemetrySource = select.value || "host";
    workerHistory = { id: "", data: null };
    applyTelemetrySource();
    if (telemetryTimer) clearInterval(telemetryTimer);
    telemetryTimer = null;
    if (telemetrySource !== "host") {
      loadCluster();
      refreshWorkerHistory();
      telemetryTimer = setInterval(() => {
        if (!document.hidden && !visible) {
          loadCluster();
          refreshWorkerHistory();
        }
      }, TELEMETRY_CLUSTER_POLL_MS);
    }
  });
  window.addEventListener("anvil:cluster", (event) => fillTelemetrySources(event.detail));
  /* The host GPU dropdown also picks which worker GPU is shown (applied after its own handler runs). */
  document.getElementById("telemetry-gpu")?.addEventListener("change", () => {
    if (telemetrySource !== "host") setTimeout(() => applyTelemetrySource(), 0);
  });
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    if (telemetrySource === "host") return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => applyTelemetrySource(), 150);
  });
}

function workerRow(worker) {
  const tele = worker.telemetry || {};
  const info = worker.info || {};
  const gpus = (tele.gpus && tele.gpus.length ? tele.gpus : info.gpus || []).map((gpu) => {
    const used = gpu.vram_used !== undefined ? `${gb(gpu.vram_used)} / ` : "";
    const util = gpu.util !== undefined && gpu.util !== null ? ` · ${gpu.util}%` : "";
    return `${gpu.name || "GPU"} ${used}${gb(gpu.vram_total)}${util}`;
  });
  const rpc = worker.rpc || {};
  const probe = worker.probe || {};
  const status = worker.status || "offline";
  const dot = el("span", { class: `status-dot cluster-dot is-${status}`, "aria-hidden": "true" });
  const inUse = Boolean(rpc.in_use || probe.in_use);
  const rpcUp = Boolean(rpc.running || inUse);
  const rpcPeer = rpc.peer || probe.peer || "";
  const rpcText = rpcUp
    ? `rpc ${worker.rpc_endpoint}${inUse ? (rpcPeer ? ` · in use (${rpcPeer})` : " · in use") : (probe.latency_ms !== undefined && probe.ok ? ` · ${probe.latency_ms} ms` : "")}`
    : `rpc down${rpc.error ? ` — ${rpc.error}` : ""}`;
  const actions = el(
    "div",
    { class: "btn-row cluster-actions" },
    el("button", { type: "button", class: "btn btn-ghost btn-compact", "data-cluster-action": "probe", "data-worker": worker.id, text: "Test" }),
    el("button", { type: "button", class: "btn btn-ghost btn-compact", "data-cluster-action": worker.enabled ? "disable" : "enable", "data-worker": worker.id, text: worker.enabled ? "Disable" : "Enable" }),
    el("button", { type: "button", class: "btn btn-ghost btn-compact", "data-cluster-action": "rename", "data-worker": worker.id, text: "Rename" }),
    cacheClearButton(worker),
    modelCopyButton(worker),
    el("button", { type: "button", class: "btn btn-ghost btn-compact btn-danger", "data-cluster-action": "remove", "data-worker": worker.id, text: "Remove" }),
  );
  return el(
    "tr",
    { "data-worker-row": worker.id },
    el("td", {}, el("div", { class: "cluster-name" }, dot, el("strong", { text: worker.name || worker.id })), el("small", { class: "hint", text: `${info.hostname || ""} ${info.arch || ""}`.trim() })),
    el("td", {}, el("span", { class: `pill cluster-pill is-${status}`, text: mismatchLabel(worker) || STATUS_LABEL[status] || status }), el("br"), el("small", { class: "hint", text: `seen ${ago(worker.last_seen_ago)}` })),
    el("td", {}, `${tele.cpu_percent ?? "–"}%`, el("br"), el("small", { class: "hint", text: `${info.cpu_count || "?"} threads` })),
    el("td", {}, `${gb(tele.ram_used)} / ${gb(tele.ram_total || info.ram_total)}`),
    el("td", {}, gpus.length ? gpus.join("; ") : "CPU only"),
    el(
      "td",
      {},
      rpcText,
      rpc.cache_dir
        ? el("div", { class: "hint", text: `cache ${rpc.cache_dir} · ${cacheSize(rpc.cache_bytes)}`, title: `RPC tensor cache on the worker: ${rpc.cache_dir}` })
        : null,
      cacheClearStatus(worker),
      rpcUpdateStatus(worker),
      modelCopyStatus(worker),
      worker.build_mismatch ? el("div", { class: "hint cluster-warn", text: mismatchLabel(worker) }) : null,
      !rpcUp ? null : el("div", {}, el("a", { href: worker.status_page, target: "_blank", rel: "noopener", text: "Status page" })),
    ),
    el("td", {}, ...hostedModelCells(worker)),
    el("td", {}, ...usedByCells(worker)),
    el("td", {}, actions),
  );
}

function renderCluster() {
  const root = document.getElementById("cluster-root");
  if (!root || !lastState) return;
  const counts = lastState.counts || {};
  const summary = document.getElementById("cluster-summary");
  if (summary) {
    const total = (lastState.workers || []).length;
    summary.textContent = total
      ? `${total} worker${total === 1 ? "" : "s"} · ${counts.online || 0} online${counts.offline ? ` · ${counts.offline} offline` : ""}${counts.degraded ? ` · ${counts.degraded} RPC down` : ""}${counts.mismatch ? ` · ${counts.mismatch} RPC version mismatch` : ""}`
      : "No workers yet";
  }
  const tokenBox = document.getElementById("cluster-token");
  if (tokenBox) tokenBox.value = revealedToken || lastState.join_token_masked || "";
  const expiry = document.getElementById("cluster-token-expiry");
  if (expiry) {
    const at = Number(lastState.join_token_expires_at || 0);
    expiry.textContent = at ? `Join token expires ${new Date(at * 1000).toLocaleString()}.` : "";
  }
  const ttl = document.getElementById("cluster-token-ttl");
  if (ttl && document.activeElement !== ttl) ttl.value = String(lastState.join_token_ttl_hours || 168);
  const fp = document.getElementById("cluster-tls-fingerprint");
  if (fp) fp.textContent = lastState.tls_fingerprint ? `Certificate fingerprint: ${lastState.tls_fingerprint}` : "";
  const build = document.getElementById("cluster-build");
  if (build) build.textContent = lastState.llama_build ? `llama.cpp ${lastState.llama_build}` : "llama.cpp core not installed";
  const body = document.getElementById("cluster-workers-body");
  const empty = document.getElementById("cluster-empty");
  if (!body) return;
  body.replaceChildren(...(lastState.workers || []).map(workerRow));
  if (empty) empty.hidden = (lastState.workers || []).length > 0;
  const rpcErrors = document.getElementById("cluster-rpc-errors");
  if (rpcErrors) {
    const items = lastState.rpc_handshake_errors || [];
    const bits = items.flatMap((item) => (item.messages || []).map((msg) => `${item.server_id || item.log}: ${msg}`));
    rpcErrors.hidden = bits.length === 0;
    rpcErrors.textContent = bits.join(" · ");
  }
  const events = document.getElementById("cluster-events");
  if (events) {
    events.replaceChildren(
      ...(lastState.events || []).slice(0, 8).map((evt) =>
        el("li", {}, el("time", { text: new Date(evt.ts * 1000).toLocaleTimeString() }), ` ${evt.worker || ""}: ${evt.message}`),
      ),
    );
  }
}

async function onAction(event) {
  const button = event.target.closest("[data-cluster-action]");
  if (!button) return;
  const action = button.dataset.clusterAction;
  const id = button.dataset.worker;
  const worker = clusterWorkers().find((w) => w.id === id);
  try {
    if (action === "probe") {
      button.disabled = true;
      const result = await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}/probe`, { method: "POST" });
      ctx.showToast(
        result.ok
          ? (result.probe?.in_use
            ? `${worker?.name}: rpc-server is in use${result.probe?.peer ? ` (${result.probe.peer})` : " by the master"}`
            : `${worker?.name}: rpc-server answered in ${result.probe.latency_ms} ms`)
          : `${worker?.name}: rpc-server did not answer (${result.probe.error})`,
        result.ok ? "success" : "error",
      );
    } else if (action === "enable" || action === "disable") {
      await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify({ enabled: action === "enable" }) });
    } else if (action === "rename") {
      const name = window.prompt("Worker name", worker?.name || "");
      if (!name) return;
      await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify({ name }) });
    } else if (action === "clear-cache") {
      const name = worker?.name || id;
      const using = (worker?.servers || []).map((item) => item.name || item.id).filter(Boolean);
      const warn = `Clear the RPC tensor cache on ${name}?\n\nAny model using this worker will stop, and the next load will re-upload the whole model to it.${using.length ? `\n\nCurrently used by: ${using.join(", ")}` : ""}`;
      if (!window.confirm(warn)) return;
      button.disabled = true;
      try {
        await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}/cache-clear`, { method: "POST" });
        ctx.showToast(`${name}: cache clear requested.`, "info");
      } catch (error) {
        ctx.showToast(error.status === 409 ? `${name}: update the worker to use this.` : error.message, "error");
      }
    } else if (action === "copy-model") {
      if (worker) await openCopyDialog(worker);
    } else if (action === "cancel-copy") {
      await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}/copy-model`, { method: "DELETE" });
    } else if (action === "remove") {
      if (!window.confirm(`Remove ${worker?.name || id} from the cluster? Its rpc-server stops being used; run 'anvil-worker' on it to rejoin.`)) return;
      try {
        await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}`, { method: "DELETE" });
      } catch (error) {
        if (error.status !== 409 || !window.confirm(`${error.message}\n\nRemove anyway? Servers using it will restart without it.`)) throw error;
        await ctx.api(`/api/cluster/workers/${encodeURIComponent(id)}?force=1`, { method: "DELETE" });
      }
      ctx.showToast(`${worker?.name || id} removed from the cluster.`, "info");
    }
  } catch (error) {
    ctx.showToast(error.message, "error");
  } finally {
    button.disabled = false;
    loadCluster();
  }
}

async function revealToken() {
  try {
    const data = await ctx.api("/api/cluster/token");
    revealedToken = data.token;
    renderCluster();
  } catch (error) {
    ctx.showToast(error.message, "error");
  }
}

async function rotateToken() {
  if (!window.confirm("Make a new join token? Workers already joined stay joined; the old token stops working for new workers.")) return;
  try {
    const data = await ctx.api("/api/cluster/token/rotate", { method: "POST" });
    revealedToken = data.token;
    await loadCluster();
    await showJoinCommand();
    ctx.showToast("New join token created.", "success");
  } catch (error) {
    ctx.showToast(error.message, "error");
  }
}

function fitCommandBox(el) {
  if (!el) return;
  el.hidden = false;
  el.style.height = "auto";
  el.style.height = `${Math.max(el.scrollHeight + 2, 96)}px`;
}

function looksLikeWindowsHost() {
  const platform = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
  const ua = navigator.userAgent || "";
  return /win/i.test(platform) || /windows/i.test(ua);
}

function detectDefaultJoinPlatform() {
  try {
    const saved = localStorage.getItem(JOIN_PLATFORM_KEY);
    if (saved && JOIN_PLATFORMS[saved]) return saved;
  } catch {
    /* ignore quota / privacy mode */
  }
  return looksLikeWindowsHost() ? "windows-ps" : "linux";
}

function currentJoinPlatform() {
  const selected = document.querySelector('input[name="cluster-command-platform"]:checked');
  if (selected && JOIN_PLATFORMS[selected.value]) return selected.value;
  return JOIN_PLATFORMS[joinPlatform] ? joinPlatform : detectDefaultJoinPlatform();
}

function applyJoinPlatform(platform, { persist = true } = {}) {
  if (!JOIN_PLATFORMS[platform]) platform = detectDefaultJoinPlatform();
  joinPlatform = platform;
  document.querySelectorAll('input[name="cluster-command-platform"]').forEach((input) => {
    input.checked = input.value === platform;
  });
  const hint = document.getElementById("cluster-command-hint");
  if (hint) hint.textContent = JOIN_PLATFORMS[platform].hint;
  const box = document.getElementById("cluster-command");
  if (box) {
    const value = joinCommands[JOIN_PLATFORMS[platform].key] || "";
    box.value = value;
    if (value) fitCommandBox(box);
  }
  if (persist) {
    try {
      localStorage.setItem(JOIN_PLATFORM_KEY, platform);
    } catch {
      /* ignore quota / privacy mode */
    }
  }
}

async function showJoinCommand() {
  const box = document.getElementById("cluster-command");
  if (!box) return;
  try {
    const data = await ctx.api(`/api/cluster/join-command?master=${encodeURIComponent(masterAddress())}`);
    joinCommands = {
      command: data.command || "",
      windows_command: data.windows_command || "",
      windows_cmd_command: data.windows_cmd_command || "",
    };
    applyJoinPlatform(currentJoinPlatform(), { persist: false });
  } catch (error) {
    ctx.showToast(error.message, "error");
  }
}

async function copyField(id) {
  const field = document.getElementById(id);
  if (!field?.value) return;
  try {
    await navigator.clipboard.writeText(field.value);
    ctx.showToast("Copied.", "success", "", { notify: false });
  } catch {
    field.select();
  }
}

function bind() {
  document.getElementById("cluster-workers-body")?.addEventListener("click", onAction);
  document.getElementById("cluster-token-reveal")?.addEventListener("click", revealToken);
  document.getElementById("cluster-token-rotate")?.addEventListener("click", rotateToken);
  document.getElementById("cluster-token-ttl")?.addEventListener("change", async (event) => {
    const hours = Number(event.target.value);
    if (!Number.isFinite(hours)) return;
    try {
      await ctx.api("/api/cluster/token/ttl", { method: "POST", body: JSON.stringify({ hours }) });
      ctx.showToast("Join token lifetime saved. Make a new token to apply it.", "success");
      loadCluster({ quiet: true });
    } catch (error) {
      ctx.showToast(error.message, "error");
    }
  });
  document.getElementById("cluster-token-copy")?.addEventListener("click", async () => {
    if (!revealedToken) await revealToken();
    copyField("cluster-token");
  });
  applyJoinPlatform(detectDefaultJoinPlatform(), { persist: false });
  document.getElementById("cluster-command-platform")?.addEventListener("change", (event) => {
    const value = event.target && event.target.value;
    if (JOIN_PLATFORMS[value]) applyJoinPlatform(value);
  });
  document.getElementById("cluster-command-show")?.addEventListener("click", showJoinCommand);
  document.getElementById("cluster-command-copy")?.addEventListener("click", async () => {
    await showJoinCommand();
    copyField("cluster-command");
  });
  document.getElementById("cluster-refresh")?.addEventListener("click", () => loadCluster({ quiet: false }));
}

export function initCluster(nextCtx) {
  ctx = { ...ctx, ...(nextCtx || {}) };
  if (!bound) {
    bound = true;
    bind();
    bindTelemetrySource();
  }
  applyClusterGate();
}

/** Called when the Cluster tab opens / closes: poll only while it is visible. */
export function setClusterVisible(isVisible) {
  visible = Boolean(isVisible);
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  if (visible && clusterAllowed()) {
    loadCluster();
    pollTimer = setInterval(() => {
      if (!document.hidden) loadCluster();
    }, TELEMETRY_CLUSTER_POLL_MS);
  }
}

/* ---- server settings: "Cluster (RPC)" section --------------------------------------- */
export function clusterFieldset() {
  return `
        <fieldset class="field-full cluster-fieldset" id="instance-cluster-fieldset" hidden>
          <legend>Cluster workers <span class="pill" title="Pro feature">PRO</span></legend>
          <div class="cluster-pick field-full" id="instance-cluster-workers"></div>
          <label class="check-field field-full">
            <input type="checkbox" id="instance-rpc-worker-only" />
            <span>Worker only (don't use host GPUs) <button type="button" class="help-tip" data-tip="With workers up, this host's GPUs are hidden from llama-server so all GPU layers run on the ticked workers. If none of the ticked workers can be used, host GPUs stay enabled and the unreachable-worker setting applies." aria-label="About worker only" aria-expanded="false">?</button></span>
          </label>
          <label class="field field-full">
            <span>If a worker is unreachable</span>
            <select id="instance-rpc-policy">
              <option value="skip">Leave it out and start anyway</option>
              <option value="fail">Don't start (show an error)</option>
            </select>
          </label>
          <label class="check-field field-full">
            <input type="checkbox" id="instance-rpc-auto-rejoin" />
            <span>Auto-rejoin workers when idle</span>
          </label>
          <small class="hint field-full" id="instance-cluster-hint">Workers only work with llama.cpp servers. Strata, QEngine and Basalt can't use them yet. Layers are spread over this machine and the ticked workers with llama.cpp RPC. <button type="button" class="help-tip" data-tip="Passes --rpc with the ticked workers' addresses." aria-label="About Cluster workers" aria-expanded="false">?</button> If a worker drops out while running, the server restarts without it (or stops, if set to "Don't start"). The worker stays ticked. When it comes back, use the server-row button — or tick Auto-rejoin to restart once there are no active requests. Applies on next start.</small>
        </fieldset>`;
}

export function bindClusterControls(panel, server, { save } = {}) {
  const box = panel.querySelector("#instance-cluster-fieldset");
  if (!box) return;
  const list = box.querySelector("#instance-cluster-workers");
  const policy = box.querySelector("#instance-rpc-policy");
  const autoRejoin = box.querySelector("#instance-rpc-auto-rejoin");
  const workerOnly = box.querySelector("#instance-rpc-worker-only");
  if (!Array.isArray(server.rpcWorkers)) server.rpcWorkers = [];
  if (workerOnly) {
    workerOnly.checked = Boolean(server.rpcWorkerOnly);
    workerOnly.addEventListener("change", () => {
      server.rpcWorkerOnly = Boolean(workerOnly.checked);
      save?.();
    });
  }
  if (policy) {
    policy.value = server.rpcPolicy === "fail" ? "fail" : "skip";
    policy.addEventListener("change", () => {
      server.rpcPolicy = policy.value === "fail" ? "fail" : "skip";
      save?.();
    });
  }
  if (autoRejoin) {
    autoRejoin.checked = Boolean(server.rpcAutoRejoin);
    autoRejoin.addEventListener("change", () => {
      server.rpcAutoRejoin = Boolean(autoRejoin.checked);
      save?.();
    });
  }
  const paint = (state) => {
    const workers = state?.workers || [];
    const kind = server.kind || "llama";
    box.hidden = !clusterAllowed() || kind !== "llama" || (!workers.length && !server.rpcWorkers.length);
    const known = new Set(workers.map((w) => w.id));
    const rows = workers.map((worker) => {
      const input = el("input", { type: "checkbox", value: worker.id, "data-rpc-worker": worker.id });
      input.checked = server.rpcWorkers.includes(worker.id);
      const gpu = (worker.info?.gpus || [])[0];
      const detail = `${worker.rpc_endpoint} · ${STATUS_LABEL[worker.status] || worker.status}${gpu ? ` · ${gpu.name}` : ""} · ${gb(worker.info?.ram_total)} RAM`;
      return el("label", { class: "check-field" }, input, el("span", {}, el("span", { class: `status-dot cluster-dot is-${worker.status}`, "aria-hidden": "true" }), ` ${worker.name} `, el("small", { class: "hint", text: detail })));
    });
    for (const id of server.rpcWorkers.filter((wid) => !known.has(wid))) {
      const input = el("input", { type: "checkbox", value: id, "data-rpc-worker": id });
      input.checked = true;
      rows.push(el("label", { class: "check-field" }, input, el("span", { text: `${id} (removed from the cluster)` })));
    }
    list?.replaceChildren(...rows);
  };
  list?.addEventListener("change", (event) => {
    const input = event.target.closest("[data-rpc-worker]");
    if (!input) return;
    const id = input.dataset.rpcWorker;
    server.rpcWorkers = input.checked ? [...new Set([...server.rpcWorkers, id])] : server.rpcWorkers.filter((wid) => wid !== id);
    save?.();
  });
  paint(lastState);
  if (!lastState) loadCluster().then(paint);
  const onUpdate = (event) => {
    if (!panel.isConnected) {
      window.removeEventListener("anvil:cluster", onUpdate);
      return;
    }
    if (!list?.contains(document.activeElement)) paint(event.detail);
  };
  window.addEventListener("anvil:cluster", onUpdate);
}

export function clusterStartFields(server) {
  if ((server.kind || "llama") !== "llama" || !clusterAllowed()) return {};
  const ids = Array.isArray(server.rpcWorkers) ? server.rpcWorkers.filter((id) => /^[A-Za-z0-9_.-]{1,40}$/.test(String(id))) : [];
  return {
    rpc_workers: ids,
    rpc_policy: server.rpcPolicy === "fail" ? "fail" : "skip",
    rpc_auto_rejoin: Boolean(server.rpcAutoRejoin),
    rpc_worker_only: Boolean(server.rpcWorkerOnly),
  };
}
