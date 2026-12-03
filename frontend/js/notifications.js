import {
  beginDownloadPoll,
  cancelMarketplaceDownload,
  getActiveDownloads,
  getDownloadJobs,
  onDownloadsChange,
  setDownloadPollKeepAlive,
} from "./marketplace.js";
import {
  beginCopyPoll,
  cancelCopy,
  getActiveCopies,
  onCopiesChange,
  setCopyPollKeepAlive,
} from "./copy_local.js";

let hooks = {};
let activity = [];
let unread = 0;
let open = false;
let bound = false;
let nextId = 1;
const MAX_ITEMS = 50;
/* v1.5.2: available llama.cpp / Anvil-LLM updates pinned at the top of the dropdown. */
let updateNotices = [];

function formatBytes(value) {
  const fn = hooks.formatDataSize || ((n) => `${n} B`);
  return fn(Number(value) || 0);
}

function formatSpeed(bps) {
  return `${formatBytes(Number(bps) || 0)}/s`;
}

function nowLabel() {
  return new Date().toLocaleTimeString(undefined, { hour12: false });
}

function isOpen() {
  const pop = document.getElementById("notify-popover");
  return Boolean(pop && !pop.hidden);
}

function mountPopover() {
  const pop = document.getElementById("notify-popover");
  if (pop && pop.parentElement !== document.body) {
    document.body.append(pop);
  }
}

function isMobileNotify() {
  return window.matchMedia("(max-width: 768px)").matches;
}

function positionPopover() {
  const btn = document.getElementById("notify-btn");
  const pop = document.getElementById("notify-popover");
  if (!btn || !pop || pop.hidden) return;
  mountPopover();
  const rect = btn.getBoundingClientRect();
  const topbar = document.querySelector(".topbar");
  const topAnchor = isMobileNotify()
    ? (topbar?.getBoundingClientRect().bottom ?? rect.bottom)
    : rect.bottom;
  pop.style.setProperty("--notify-top", `${Math.round(topAnchor + 8)}px`);
  if (isMobileNotify()) {
    pop.style.removeProperty("--notify-left");
    return;
  }
  const width = Math.min(360, window.innerWidth - 16);
  let left = Math.round(rect.right - width);
  if (left < 8) left = 8;
  if (left + width > window.innerWidth - 8) left = Math.max(8, window.innerWidth - width - 8);
  pop.style.setProperty("--notify-left", `${left}px`);
}

function activeJobs() {
  const downloads = getActiveDownloads();
  const copies = getActiveCopies();
  const upload = hooks.getUploadJob?.();
  return { downloads, copies, upload: upload || null };
}

function activeCount() {
  const jobs = activeJobs();
  return jobs.downloads.length + jobs.copies.length + (jobs.upload ? 1 : 0);
}

function updateBadge() {
  const badge = document.getElementById("notify-badge");
  const btn = document.getElementById("notify-btn");
  if (!badge || !btn) return;
  const running = activeCount();
  btn.classList.toggle("has-update", updateNotices.length > 0);
  badge.classList.toggle("is-active", running > 0);
  if (running > 0) {
    badge.hidden = false;
    badge.textContent = String(running);
    btn.setAttribute("aria-label", `Notifications, ${running} active transfer${running === 1 ? "" : "s"}`);
    return;
  }
  if (unread > 0 || updateNotices.length > 0) {
    const count = unread + updateNotices.length;
    badge.hidden = false;
    badge.textContent = String(count);
    btn.setAttribute("aria-label", `Notifications, ${count} unread${updateNotices.length ? `, ${updateNotices.length} update${updateNotices.length === 1 ? "" : "s"} available` : ""}`);
    return;
  }
  if (unread > 0) {
    badge.hidden = false;
    badge.textContent = String(unread);
    btn.setAttribute("aria-label", `Notifications, ${unread} unread`);
    return;
  }
  badge.hidden = true;
  badge.textContent = "";
  btn.setAttribute("aria-label", "Notifications");
}

function renderActiveList() {
  const section = document.getElementById("notify-active-section");
  const list = document.getElementById("notify-active-list");
  if (!section || !list) return;
  const { downloads, copies, upload } = activeJobs();
  const heading = section.querySelector("h3");
  if (heading) heading.textContent = copies.length && !downloads.length && !upload ? "Active Copies" : "Active Transfers";
  section.hidden = downloads.length === 0 && copies.length === 0 && !upload;
  list.replaceChildren();
  copies.forEach((job) => {
    list.append(renderCopyRow(job));
  });
  downloads.forEach((job) => {
    list.append(renderDownloadRow(job));
  });
  if (upload) list.append(renderUploadRow(upload));
}

function renderCopyRow(job) {
  const row = document.createElement("div");
  row.className = "notify-job notify-copy";
  const head = document.createElement("div");
  head.className = "notify-job-head";
  const title = document.createElement("strong");
  title.textContent = job.name || job.current_file || "Copy to Local";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "btn btn-ghost btn-compact";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    cancelCopy(job.id);
  });
  head.append(title, cancel);
  const meta = document.createElement("div");
  meta.className = "notify-meta";
  const percent = `${Number(job.percent) || 0}%`;
  const copied = formatBytes(job.bytes_copied);
  const total = job.total_bytes ? formatBytes(job.total_bytes) : "unknown size";
  const speed = job.status === "copying" && job.speed_mb_s ? ` · ${Number(job.speed_mb_s).toFixed(Number(job.speed_mb_s) >= 10 ? 1 : 2)} MB/s` : "";
  const current = job.current_file ? ` · ${job.current_file}` : "";
  const status = job.status === "finalising" ? "Finalising" : "Copying to local disk";
  meta.textContent = `${status} · ${percent} · ${copied} / ${total}${speed}${current}`;
  const track = document.createElement("div");
  track.className = "progress-track";
  const bar = document.createElement("div");
  bar.className = "progress-bar";
  bar.style.setProperty("--progress", `${Math.max(0, Math.min(100, Number(job.percent) || 0))}%`);
  track.append(bar);
  row.append(head, meta, track);
  return row;
}

function renderDownloadRow(job) {
  const row = document.createElement("div");
  row.className = "notify-job";
  const head = document.createElement("div");
  head.className = "notify-job-head";
  const title = document.createElement("strong");
  title.textContent = job.basename || job.filename || "Download";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "btn btn-ghost btn-compact";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    cancelMarketplaceDownload(job.id);
  });
  head.append(title, cancel);
  const meta = document.createElement("div");
  meta.className = "notify-meta";
  const total = job.total_bytes ? formatBytes(job.total_bytes) : "unknown size";
  const speed = job.status === "downloading" ? ` · ${formatSpeed(job.speed_bps)}` : "";
  const status = job.status === "finalising" ? "Finalising" : "Downloading";
  const dest = job.target_folder ? ` · ${job.target_folder}` : "";
  const repo = job.repo_id ? `${job.repo_id} · ` : "";
  meta.textContent = `${repo}${status} · ${formatBytes(job.downloaded_bytes)} / ${total}${speed}${dest}`;
  const track = document.createElement("div");
  track.className = "progress-track";
  const bar = document.createElement("div");
  bar.className = "progress-bar";
  bar.style.setProperty("--progress", `${Math.max(0, Math.min(100, Number(job.percent) || 0))}%`);
  track.append(bar);
  row.append(head, meta, track);
  return row;
}

function renderUploadRow(job) {
  const row = document.createElement("div");
  row.className = "notify-job";
  const head = document.createElement("div");
  head.className = "notify-job-head";
  const title = document.createElement("strong");
  title.textContent = job.filename || "Upload";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "btn btn-ghost btn-compact";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    hooks.cancelUpload?.();
  });
  head.append(title, cancel);
  const received = Number(job.received) || 0;
  const total = Number(job.total) || 0;
  const percent = total > 0 ? Math.min(100, Math.round((received / total) * 100)) : 0;
  const meta = document.createElement("div");
  meta.className = "notify-meta";
  const speed = job.speed > 0 ? ` · ${formatSpeed(job.speed)}` : "";
  const dest = job.folder ? ` · ${job.folder}` : "";
  meta.textContent = `Uploading · ${formatBytes(received)} / ${total ? formatBytes(total) : "unknown size"}${speed}${dest}`;
  const track = document.createElement("div");
  track.className = "progress-track";
  const bar = document.createElement("div");
  bar.className = "progress-bar";
  bar.style.setProperty("--progress", `${percent}%`);
  track.append(bar);
  row.append(head, meta, track);
  return row;
}

function renderActivityList() {
  const list = document.getElementById("notify-activity-list");
  if (!list) return;
  list.replaceChildren();
  if (!activity.length) {
    const empty = document.createElement("p");
    empty.className = "notify-empty";
    empty.textContent = "No recent notifications";
    list.append(empty);
    return;
  }
  activity.forEach((item) => {
    const row = document.createElement("div");
    row.className = "notify-item";
    const head = document.createElement("div");
    head.className = "notify-item-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "notify-item-title";
    const dot = document.createElement("span");
    dot.className = `notify-dot is-${item.kind || "info"}`;
    const title = document.createElement("strong");
    title.textContent = item.title;
    titleWrap.append(dot, title);
    const time = document.createElement("span");
    time.className = "notify-time";
    time.textContent = item.time;
    head.append(titleWrap, time);
    row.append(head);
    if (item.detail) {
      const detail = document.createElement("div");
      detail.className = "notify-item-msg";
      detail.textContent = item.detail;
      row.append(detail);
    }
    list.append(row);
  });
}

function renderUpdatesList() {
  const section = document.getElementById("notify-updates-section");
  const list = document.getElementById("notify-updates-list");
  if (!section || !list) return;
  section.hidden = updateNotices.length === 0;
  list.replaceChildren();
  updateNotices.forEach((notice) => {
    const row = document.createElement("div");
    row.className = "notify-job notify-update";
    row.dataset.updateComponent = notice.component || "";
    const head = document.createElement("div");
    head.className = "notify-job-head";
    const title = document.createElement("strong");
    title.textContent = notice.title || "Update available";
    const actions = document.createElement("div");
    actions.className = "notify-update-actions";
    const info = document.createElement("button");
    info.type = "button";
    info.className = "btn btn-ghost btn-compact";
    info.textContent = "Info";
    info.setAttribute("aria-label", `What's changed: ${notice.title || "update"}`);
    info.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      hooks.onUpdateInfo?.(notice);
    });
    const apply = document.createElement("button");
    apply.type = "button";
    apply.className = "btn btn-accent btn-compact";
    apply.textContent = "Update";
    apply.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      hooks.onUpdateApply?.(notice);
    });
    actions.append(info, apply);
    head.append(title, actions);
    const meta = document.createElement("div");
    meta.className = "notify-meta";
    meta.textContent = notice.detail || "";
    row.append(head, meta);
    list.append(row);
  });
}

export function setUpdateNotices(list) {
  updateNotices = Array.isArray(list) ? list.slice(0, 4) : [];
  renderNotifications();
}

export function renderNotifications() {
  updateBadge();
  if (!isOpen()) return;
  renderUpdatesList();
  renderActiveList();
  renderActivityList();
  positionPopover();
}

export function pushNotification({ title, detail = "", kind = "info" } = {}) {
  const text = String(title || "").trim();
  if (!text) return;
  activity.unshift({
    id: `n-${nextId}`,
    time: nowLabel(),
    kind: kind || "info",
    title: text,
    detail: detail ? String(detail) : "",
  });
  nextId += 1;
  if (activity.length > MAX_ITEMS) activity.length = MAX_ITEMS;
  if (!isOpen()) unread += 1;
  renderNotifications();
}

export function closeNotifications() {
  const pop = document.getElementById("notify-popover");
  const btn = document.getElementById("notify-btn");
  if (pop) pop.hidden = true;
  if (btn) {
    btn.setAttribute("aria-expanded", "false");
    if (open) btn.focus();
  }
  open = false;
  setDownloadPollKeepAlive(false);
  setCopyPollKeepAlive(false);
}

export function openNotifications() {
  const pop = document.getElementById("notify-popover");
  const btn = document.getElementById("notify-btn");
  if (!pop || !btn) return;
  mountPopover();
  pop.hidden = false;
  btn.setAttribute("aria-expanded", "true");
  open = true;
  unread = 0;
  setDownloadPollKeepAlive(true);
  beginDownloadPoll();
  setCopyPollKeepAlive(true);
  beginCopyPoll();
  renderNotifications();
  positionPopover();
}

export function toggleNotifications() {
  if (isOpen()) closeNotifications();
  else openNotifications();
}

function clearActivity() {
  activity = [];
  unread = 0;
  renderNotifications();
}

function bindNotifications() {
  if (bound) return;
  bound = true;
  document.getElementById("notify-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    toggleNotifications();
  });
  document.getElementById("notify-clear")?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    clearActivity();
  });
  document.addEventListener("click", (event) => {
    if (!isOpen()) return;
    if (event.target.closest("#notify-wrap, #notify-popover")) return;
    closeNotifications();
  });
  window.addEventListener("resize", () => {
    if (isOpen()) positionPopover();
  });
}

export function initNotifications(nextHooks) {
  hooks = nextHooks || {};
  mountPopover();
  bindNotifications();
  onDownloadsChange(() => {
    if (activeCount()) beginDownloadPoll();
    renderNotifications();
  });
  onCopiesChange(() => {
    if (activeCount()) beginCopyPoll();
    renderNotifications();
  });
  beginDownloadPoll();
  beginCopyPoll();
  renderNotifications();
}

export function refreshNotifications() {
  updateBadge();
  if (isOpen()) {
    renderActiveList();
  }
}

/* v1.5.2: let other modules add hooks (e.g. update Info / Update actions) after init. */
export function setNotificationHooks(extra) {
  hooks = { ...hooks, ...(extra || {}) };
}
