/* v1.5.3b: Copy a remote / NAS model (and optional matching mmproj) to local disk. */

let hooks = {};
let jobs = [];
let seenTerminal = new Set();
let pollTimer = 0;
let pollMs = 0;
let pollKeepAlive = false;
let bound = false;
let listeners = [];
let pendingPlan = null;

const ACTIVE = new Set(["copying", "finalising"]);

function api(path, options) {
  if (hooks.api) return hooks.api(path, options);
  return fetch(path, options).then(async (resp) => {
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const error = new Error(data.detail || data.message || resp.statusText);
      error.status = resp.status;
      error.data = data;
      throw error;
    }
    return data;
  });
}

function formatBytes(value) {
  const fn = hooks.formatDataSize;
  if (fn) return fn(Number(value) || 0);
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = Number(value) || 0;
  for (const unit of units) {
    if (size < 1024 || unit === "TB") {
      return unit === "B" ? `${Math.round(size)} B` : `${size.toFixed(size >= 10 ? 1 : 2)} ${unit}`;
    }
    size /= 1024;
  }
  return `${value} B`;
}

function formatSpeed(mb) {
  const value = Number(mb) || 0;
  return `${value.toFixed(value >= 10 ? 1 : 2)} MB/s`;
}

function emit() {
  listeners.forEach((fn) => {
    try { fn(getActiveCopies()); } catch { /* hook */ }
  });
}

function upsertJob(job) {
  if (!job?.id) return;
  const index = jobs.findIndex((item) => item.id === job.id);
  if (index >= 0) jobs[index] = job;
  else jobs.unshift(job);
}

function activeCopies() {
  return jobs.filter((job) => ACTIVE.has(job.status));
}

/* v1.5.9: finished copies are announced once. The job is acknowledged on the server (shared by every
   device) and in localStorage; before this every page load re-announced every finished copy, so
   "Clear" in Notifications never stuck. */
const COPY_ACK_KEY = "llm-dash-copy-acks";

function copyAcks() {
  try {
    const raw = JSON.parse(localStorage.getItem(COPY_ACK_KEY) || "[]");
    return new Set(Array.isArray(raw) ? raw.map(String) : []);
  } catch {
    return new Set();
  }
}

export function isCopyAcknowledged(job) {
  if (!job?.id) return true;
  return Boolean(job.acknowledged) || copyAcks().has(String(job.id));
}

function acknowledgeCopy(job) {
  if (!job?.id) return;
  try {
    const list = [...copyAcks(), String(job.id)].slice(-100);
    localStorage.setItem(COPY_ACK_KEY, JSON.stringify([...new Set(list)]));
  } catch {
    /* private mode */
  }
  api(`/api/models/copy-local/jobs/${encodeURIComponent(job.id)}/ack`, { method: "POST" }).catch(() => {
    /* localStorage still remembers it on this device */
  });
}

function notifyTerminal(job) {
  if (!job || seenTerminal.has(job.id) || ACTIVE.has(job.status)) return;
  seenTerminal.add(job.id);
  if (isCopyAcknowledged(job)) {
    updateModalProgress(job);
    return;
  }
  acknowledgeCopy(job);
  const key = `copy:${job.id}:${job.status}`;
  const name = job.name || job.current_file || "model";
  if (job.status === "done") {
    hooks.pushNotification?.({
      key,
      title: `Copied ${name} to local disk`,
      detail: job.message || "The original file on remote storage was left untouched.",
      kind: "success",
    });
    hooks.showToast?.(`Copied ${name} to local disk.`, "success");
    hooks.refreshLibrary?.();
  } else if (job.status === "error") {
    hooks.pushNotification?.({
      key,
      title: `Copy to Local failed: ${name}`,
      detail: job.error || job.message || "The copy did not finish.",
      kind: "error",
    });
    hooks.showToast?.(job.error || `Could not copy ${name}.`, "error");
  } else if (job.status === "cancelled") {
    hooks.pushNotification?.({
      key,
      title: `Copy cancelled: ${name}`,
      detail: "The original file on remote storage was left untouched.",
      kind: "warning",
    });
  }
  updateModalProgress(job);
}

async function pullCopies() {
  try {
    const data = await api("/api/models/copy-local/jobs");
    const list = data.jobs || data.active || [];
    list.forEach(upsertJob);
    list.forEach(notifyTerminal);
  } catch {
    /* offline / unauthenticated */
  }
  renderModalProgress();
  emit();
  syncPoll();
}

function syncPoll() {
  const interval = activeCopies().length || pollKeepAlive ? 1000 : 0;
  if (!interval) {
    window.clearInterval(pollTimer);
    pollTimer = 0;
    pollMs = 0;
    return;
  }
  if (pollTimer && pollMs === interval) return;
  window.clearInterval(pollTimer);
  pollMs = interval;
  pollTimer = window.setInterval(pullCopies, interval);
}

export function beginCopyPoll() {
  syncPoll();
  pullCopies();
}

export function setCopyPollKeepAlive(on) {
  pollKeepAlive = Boolean(on);
  syncPoll();
}

export function onCopiesChange(fn) {
  if (typeof fn === "function") listeners.push(fn);
}

export function getCopyJobs() {
  return jobs.slice();
}

export function getActiveCopies() {
  return activeCopies();
}

export function cancelCopy(id) {
  if (!id) return Promise.resolve();
  return api(`/api/models/copy-local/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" })
    .then((job) => {
      upsertJob(job);
      emit();
      return job;
    })
    .catch((error) => {
      hooks.showToast?.(error.message || "Could not cancel the copy.", "error");
    });
}

function modal() {
  return document.getElementById("copy-local-modal");
}

function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text ?? "";
}

function showModal() {
  const node = modal();
  if (!node) return;
  node.hidden = false;
  document.getElementById("copy-local-confirm")?.focus();
}

export function closeCopyLocalModal() {
  const node = modal();
  if (node) node.hidden = true;
  pendingPlan = null;
}

function fillPlan(plan) {
  pendingPlan = plan;
  setText("copy-local-name", plan.name || plan.filename || "Model");
  setText("copy-local-size", plan.total_human || formatBytes(plan.total_bytes));
  setText("copy-local-source", plan.source_path || "");
  setText("copy-local-dest", plan.destination_dir || "");
  setText("copy-local-free", plan.free_human || formatBytes(plan.free_bytes));
  const warn = document.getElementById("copy-local-warning");
  if (warn) {
    warn.hidden = !plan.warning;
    warn.textContent = plan.warning || "";
    warn.classList.toggle("is-error", !plan.enough_space || !plan.can_copy);
  }
  const box = document.getElementById("copy-local-mmproj-row");
  const check = document.getElementById("copy-local-mmproj");
  const label = document.getElementById("copy-local-mmproj-label");
  if (box && check) {
    if (plan.mmproj) {
      box.hidden = false;
      check.checked = true;
      check.disabled = false;
      if (label) {
        label.textContent = `Also copy matching vision projector (mmproj) file? ${plan.mmproj.name} (${plan.mmproj.size_human})`;
      }
    } else {
      box.hidden = true;
      check.checked = false;
    }
  }
  const confirm = document.getElementById("copy-local-confirm");
  if (confirm) {
    confirm.disabled = !plan.can_copy;
    confirm.hidden = false;
  }
  const form = document.getElementById("copy-local-form");
  const progress = document.getElementById("copy-local-progress");
  if (form) form.hidden = false;
  if (progress) progress.hidden = true;
}

function renderModalProgress() {
  const progress = document.getElementById("copy-local-progress");
  const form = document.getElementById("copy-local-form");
  const node = modal();
  if (!progress || !node || node.hidden) return;
  const job = jobs.find((item) => pendingPlan && (item.model_id === pendingPlan.model_id || item.id === pendingPlan.job_id))
    || activeCopies()[0];
  updateModalProgress(job);
  if (job && ACTIVE.has(job.status)) {
    if (form) form.hidden = true;
    progress.hidden = false;
  }
}

function updateModalProgress(job) {
  if (!job) return;
  const progress = document.getElementById("copy-local-progress");
  const form = document.getElementById("copy-local-form");
  if (progress && !progress.hidden) {
    const bar = document.getElementById("copy-local-bar");
    if (bar) bar.style.setProperty("--progress", `${Math.max(0, Math.min(100, Number(job.percent) || 0))}%`);
    setText("copy-local-progress-label", `${Number(job.percent) || 0}% · ${formatBytes(job.bytes_copied)} / ${formatBytes(job.total_bytes)} · ${formatSpeed(job.speed_mb_s)}`);
    setText("copy-local-progress-file", job.current_file ? `Copying ${job.current_file}` : (job.message || job.status));
    const cancel = document.getElementById("copy-local-cancel-job");
    if (cancel) cancel.hidden = !ACTIVE.has(job.status);
  }
  if (form && job && ACTIVE.has(job.status)) form.hidden = true;
  if (progress && job && ACTIVE.has(job.status)) progress.hidden = false;
}

export async function openCopyLocalModal(model) {
  if (!model?.id) return;
  try {
    const plan = await api(`/api/models/${encodeURIComponent(model.id)}/copy-local`);
    fillPlan(plan);
    const running = jobs.find((item) => item.model_id === model.id && ACTIVE.has(item.status));
    showModal();
    if (running) {
      pendingPlan = { ...plan, job_id: running.id };
      updateModalProgress(running);
      const form = document.getElementById("copy-local-form");
      const progress = document.getElementById("copy-local-progress");
      if (form) form.hidden = true;
      if (progress) progress.hidden = false;
    }
    beginCopyPoll();
  } catch (error) {
    hooks.showToast?.(error.message || "Could not prepare Copy to Local.", "error");
  }
}

async function replanCopy() {
  if (!pendingPlan?.model_id) return;
  const include = Boolean(document.getElementById("copy-local-mmproj")?.checked);
  try {
    const plan = await api(`/api/models/${encodeURIComponent(pendingPlan.model_id)}/copy-local?include_mmproj=${include ? "true" : "false"}`);
    const was = include;
    fillPlan(plan);
    const check = document.getElementById("copy-local-mmproj");
    if (check) check.checked = was;
  } catch (error) {
    hooks.showToast?.(error.message || "Could not update the copy plan.", "error");
  }
}

async function confirmCopy() {
  if (!pendingPlan?.model_id) return;
  const include = Boolean(document.getElementById("copy-local-mmproj")?.checked);
  const confirm = document.getElementById("copy-local-confirm");
  if (confirm) confirm.disabled = true;
  try {
    const job = await api(`/api/models/${encodeURIComponent(pendingPlan.model_id)}/copy-local`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_mmproj: include }),
    });
    upsertJob(job);
    pendingPlan = { ...pendingPlan, job_id: job.id };
    const form = document.getElementById("copy-local-form");
    const progress = document.getElementById("copy-local-progress");
    if (form) form.hidden = true;
    if (progress) progress.hidden = false;
    updateModalProgress(job);
    hooks.pushNotification?.({
      title: `Copying ${job.name} to local disk`,
      detail: job.destination_dir || "",
      kind: "info",
    });
    beginCopyPoll();
    emit();
  } catch (error) {
    hooks.showToast?.(error.message || "Could not start the copy.", "error");
    if (confirm) confirm.disabled = false;
  }
}

function bindModal() {
  if (bound) return;
  bound = true;
  document.querySelectorAll("[data-close-copy-local]").forEach((el) => {
    el.addEventListener("click", (event) => {
      event.preventDefault();
      closeCopyLocalModal();
    });
  });
  document.getElementById("copy-local-confirm")?.addEventListener("click", (event) => {
    event.preventDefault();
    confirmCopy();
  });
  document.getElementById("copy-local-mmproj")?.addEventListener("change", () => {
    replanCopy();
  });
  document.getElementById("copy-local-cancel-job")?.addEventListener("click", (event) => {
    event.preventDefault();
    const job = jobs.find((item) => pendingPlan && (item.id === pendingPlan.job_id || item.model_id === pendingPlan.model_id) && ACTIVE.has(item.status));
    if (job) cancelCopy(job.id);
  });
}

export function canCopyToLocal(model) {
  if (!model) return false;
  if (model.can_copy_to_local === true) return true;
  if (model.can_copy_to_local === false) return false;
  const where = String(model.location || "").toUpperCase();
  return where === "NAS" || where === "REMOTE";
}

export function initCopyLocal(nextHooks) {
  hooks = nextHooks || {};
  bindModal();
  beginCopyPoll();
}
