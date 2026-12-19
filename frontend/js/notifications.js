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
/* v1.5.3c: dismissed update notices persist in localStorage, keyed by component + version/tag
   (e.g. anvil:1.5.3c, llama:b12775, radar:1.2.0) so they stay cleared across refreshes and
   background polls, then reappear automatically when a newer version/tag is detected. */
const DISMISSED_UPDATES_KEY = "llm-dash-dismissed-updates";
/* v1.5.9: Recent Activity survives a reload, and Clear is remembered. Before this the list lived only
   in memory and pollers re-announced finished jobs (Copy to Local) on every page load, so cleared
   notifications came straight back. Items pushed with a stable `key` are never re-added once cleared. */
const ACTIVITY_KEY = "llm-dash-notify-activity";
const CLEARED_KEYS_KEY = "llm-dash-notify-cleared";
const MAX_CLEARED_KEYS = 200;
const MAX_DISMISSED_KEYS = 50;
let updateNotices = [];

/* v1.5.10j: per-component snooze for update notices. A snoozed component's update notice stays
   hidden whatever newer version appears, until the snooze ends. Stored in localStorage next to the
   per-version dismissals (DISMISSED_UPDATES_KEY): { "<component slug>": <snooze-until epoch ms> }.
   Only llama.cpp uses it for now (SNOOZE_COMPONENTS); other components can be added to that set. */
const UPDATE_SNOOZE_KEY = "llm-dash-update-snooze";
const UPDATE_SNOOZE_DEFAULT_KEY = "llm-dash-update-snooze-default-hours";
const SNOOZE_COMPONENTS = new Set(["llama"]);
const SNOOZE_PRESETS = [
  { hours: 1, label: "1 hour" },
  { hours: 24, label: "24 hours" },
  { hours: 72, label: "3 days" },
  { hours: 168, label: "7 days" },
];
const SNOOZE_DEFAULT_HOURS = 24;
const SNOOZE_MAX_HOURS = 24 * 365;
let lastUpdateNoticeList = [];
let snoozeTimer = null;

export function snoozeSupported(notice) {
  return SNOOZE_COMPONENTS.has(componentSlug(notice?.component));
}

export function readUpdateSnoozes() {
  const raw = readJson(UPDATE_SNOOZE_KEY, {});
  const out = {};
  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    Object.entries(raw).forEach(([slug, until]) => {
      const n = Number(until);
      if (slug && Number.isFinite(n) && n > 0) out[componentSlug(slug)] = n;
    });
  }
  return out;
}

function writeUpdateSnoozes(map) {
  const now = Date.now();
  const clean = {};
  Object.entries(map || {}).forEach(([slug, until]) => {
    if (Number(until) > now) clean[slug] = Number(until);
  });
  writeJson(UPDATE_SNOOZE_KEY, clean);
  return clean;
}

export function isComponentSnoozed(slug, now = Date.now()) {
  const until = readUpdateSnoozes()[componentSlug(slug)];
  return Boolean(until && until > now);
}

export function snoozeComponent(slug, hours) {
  const h = Number(hours);
  if (!Number.isFinite(h) || h <= 0) return 0;
  const until = Date.now() + Math.min(h, SNOOZE_MAX_HOURS) * 3600 * 1000;
  const map = readUpdateSnoozes();
  map[componentSlug(slug)] = until;
  writeUpdateSnoozes(map);
  return until;
}

export function clearComponentSnooze(slug) {
  const map = readUpdateSnoozes();
  delete map[componentSlug(slug)];
  writeUpdateSnoozes(map);
}

export function readDefaultSnoozeHours() {
  const n = Number(readJson(UPDATE_SNOOZE_DEFAULT_KEY, SNOOZE_DEFAULT_HOURS));
  return Number.isFinite(n) && n > 0 ? Math.min(n, SNOOZE_MAX_HOURS) : SNOOZE_DEFAULT_HOURS;
}

export function writeDefaultSnoozeHours(hours) {
  const n = Number(hours);
  if (!Number.isFinite(n) || n <= 0) return readDefaultSnoozeHours();
  const clean = Math.min(n, SNOOZE_MAX_HOURS);
  writeJson(UPDATE_SNOOZE_DEFAULT_KEY, clean);
  return clean;
}

function scheduleSnoozeRefresh() {
  if (snoozeTimer) {
    clearTimeout(snoozeTimer);
    snoozeTimer = null;
  }
  const now = Date.now();
  const upcoming = Object.values(readUpdateSnoozes()).filter((until) => until > now);
  if (!upcoming.length) return;
  const wait = Math.max(1000, Math.min(...upcoming) - now + 500);
  snoozeTimer = setTimeout(() => {
    snoozeTimer = null;
    updateNotices = filterVisibleUpdateNotices(lastUpdateNoticeList);
    renderNotifications();
    scheduleSnoozeRefresh();
  }, Math.min(wait, 2 ** 31 - 1));
}

function formatSnoozeHours(hours) {
  const h = Number(hours);
  if (h % 24 === 0 && h >= 24) {
    const d = h / 24;
    return `${d} day${d === 1 ? "" : "s"}`;
  }
  return `${h} hour${h === 1 ? "" : "s"}`;
}

function buildSnoozeControl(notice) {
  const slug = componentSlug(notice.component);
  const wrap = document.createElement("span");
  wrap.className = "notify-snooze";
  const select = document.createElement("select");
  select.className = "notify-snooze-select";
  select.setAttribute("aria-label", `Hide ${notice.component || "update"} update notices for…`);
  select.title = "Hide these update notices for a while, even if a newer version comes out";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "Hide for…";
  select.append(placeholder);
  const def = readDefaultSnoozeHours();
  const presets = SNOOZE_PRESETS.map((p) => p.hours);
  const options = [...SNOOZE_PRESETS];
  if (!presets.includes(def)) options.push({ hours: def, label: `${formatSnoozeHours(def)} (default)` });
  options.sort((a, b) => a.hours - b.hours);
  options.forEach((p) => {
    const o = document.createElement("option");
    o.value = String(p.hours);
    o.textContent = p.hours === def && !p.label.includes("default") ? `${p.label} (default)` : p.label;
    select.append(o);
  });
  const custom = document.createElement("option");
  custom.value = "custom";
  custom.textContent = "Custom…";
  select.append(custom);

  const customWrap = document.createElement("span");
  customWrap.className = "notify-snooze-custom";
  customWrap.hidden = true;
  const input = document.createElement("input");
  input.type = "number";
  input.min = "1";
  input.step = "1";
  input.inputMode = "numeric";
  input.placeholder = "hours";
  input.setAttribute("aria-label", "Custom snooze length in hours");
  const unit = document.createElement("span");
  unit.className = "notify-snooze-unit";
  unit.textContent = "h";
  const applyBtn = document.createElement("button");
  applyBtn.type = "button";
  applyBtn.className = "btn btn-accent-outline btn-compact";
  applyBtn.textContent = "Hide";
  customWrap.append(input, unit, applyBtn);
  wrap.append(select, customWrap);

  const stop = (event) => {
    event.stopPropagation();
  };
  wrap.addEventListener("click", stop);
  wrap.addEventListener("mousedown", stop);
  wrap.addEventListener("pointerdown", stop);
  wrap.addEventListener("touchstart", stop, { passive: true });
  /* Mark the list busy while the menu is in use so a poll-driven re-render can't rebuild it. */
  const setBusy = (on) => {
    const list = wrap.closest("#notify-updates-list");
    if (list) list.dataset.snoozeBusy = on ? "1" : "";
  };
  wrap.addEventListener("focusin", () => setBusy(true));
  wrap.addEventListener("pointerdown", () => setBusy(true));
  select.addEventListener("blur", () => setTimeout(() => {
    if (!wrap.contains(document.activeElement) && customWrap.hidden) setBusy(false);
  }, 0));
  wrap.addEventListener("focusout", () => setTimeout(() => {
    if (!wrap.contains(document.activeElement)) setBusy(false);
  }, 0));

  const doSnooze = (hours) => {
    const until = snoozeComponent(slug, hours);
    if (!until) return;
    setBusy(false);
    const list = wrap.closest("#notify-updates-list");
    if (list) list.dataset.signature = "";
    updateNotices = filterVisibleUpdateNotices(lastUpdateNoticeList);
    renderNotifications();
    scheduleSnoozeRefresh();
    const when = new Date(until);
    pushNotification({
      title: `${notice.component || "Update"} update notices hidden for ${formatSnoozeHours(hours)}`,
      detail: `They come back automatically at ${when.toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}.`,
      kind: "info",
    });
  };

  select.addEventListener("change", () => {
    if (select.value === "custom") {
      customWrap.hidden = false;
      input.value = String(def);
      input.focus();
      input.select();
      return;
    }
    customWrap.hidden = true;
    if (select.value) doSnooze(Number(select.value));
  });
  const applyCustom = () => {
    const h = Number(input.value);
    if (!Number.isFinite(h) || h <= 0) {
      input.focus();
      return;
    }
    doSnooze(h);
  };
  applyBtn.addEventListener("click", (event) => {
    event.preventDefault();
    applyCustom();
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      applyCustom();
    }
  });
  return wrap;
}

export function componentSlug(component) {
  const raw = String(component || "").trim().toLowerCase();
  if (!raw) return "update";
  if (raw === "anvil-llm" || raw === "anvil" || raw === "anvil_llm") return "anvil";
  if (raw === "llama.cpp" || raw === "llama" || raw === "llama-cpp" || raw === "llama_cpp") return "llama";
  if (raw === "gguf-radar" || raw === "radar" || raw === "gguf_radar") return "radar";
  return raw.replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "update";
}

export function noticeDismissKey(notice) {
  if (!notice || typeof notice !== "object") return "";
  const slug = componentSlug(notice.component);
  const fromFields = String(
    notice.latest_version || notice.latest || notice.version || notice.tag || "",
  ).trim().replace(/^v/i, "");
  if (fromFields) return `${slug}:${fromFields}`;
  const rawKey = String(notice.key || "").trim();
  if (rawKey) {
    const parts = rawKey.split(":").filter(Boolean);
    const keySlug = parts.length > 1 ? componentSlug(parts[0]) : slug;
    const version = (parts.length > 1 ? parts[1] : parts[0]).replace(/^v/i, "");
    if (version) return `${keySlug}:${version}`;
  }
  const titleMatch = String(notice.title || "").match(/\b(?:v)?(\d+\.\d+\.\d+[a-z]?|b\d+)\b/i);
  if (titleMatch) return `${slug}:${titleMatch[1].replace(/^v/i, "")}`;
  return slug ? `${slug}:pending` : "";
}

function readDismissedUpdateKeys() {
  try {
    const raw = JSON.parse(localStorage.getItem(DISMISSED_UPDATES_KEY) || "[]");
    if (!Array.isArray(raw)) return [];
    return raw.map((item) => String(item || "").trim()).filter(Boolean);
  } catch {
    return [];
  }
}

function writeDismissedUpdateKeys(keys) {
  const unique = [];
  keys.forEach((key) => {
    const text = String(key || "").trim();
    if (text && !unique.includes(text)) unique.push(text);
  });
  if (unique.length > MAX_DISMISSED_KEYS) unique.splice(0, unique.length - MAX_DISMISSED_KEYS);
  try {
    localStorage.setItem(DISMISSED_UPDATES_KEY, JSON.stringify(unique));
  } catch {
    /* private mode / quota */
  }
  return unique;
}

function isUpdateNoticeDismissed(notice, dismissed = readDismissedUpdateKeys()) {
  const key = noticeDismissKey(notice);
  return Boolean(key) && dismissed.includes(key);
}

function rememberDismissedKey(key, dismissed = readDismissedUpdateKeys()) {
  const text = String(key || "").trim();
  if (!text) return dismissed;
  if (!dismissed.includes(text)) dismissed.push(text);
  return writeDismissedUpdateKeys(dismissed);
}

export function filterVisibleUpdateNotices(list, dismissed = readDismissedUpdateKeys()) {
  const incoming = Array.isArray(list) ? list : [];
  const snoozes = readUpdateSnoozes();
  const now = Date.now();
  return incoming
    .filter((notice) => !isUpdateNoticeDismissed(notice, dismissed))
    .filter((notice) => {
      const until = snoozes[componentSlug(notice?.component)];
      return !(until && until > now);
    })
    .slice(0, 4);
}

function readJson(key, fallback) {
  try {
    const raw = JSON.parse(localStorage.getItem(key) || "null");
    return raw ?? fallback;
  } catch {
    return fallback;
  }
}

function writeJson(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private mode / quota */
  }
}

export function readClearedKeys() {
  const raw = readJson(CLEARED_KEYS_KEY, []);
  return Array.isArray(raw) ? raw.map((k) => String(k || "")).filter(Boolean) : [];
}

function rememberClearedKeys(keys) {
  const merged = readClearedKeys();
  keys.forEach((key) => {
    const text = String(key || "").trim();
    if (text && !merged.includes(text)) merged.push(text);
  });
  if (merged.length > MAX_CLEARED_KEYS) merged.splice(0, merged.length - MAX_CLEARED_KEYS);
  writeJson(CLEARED_KEYS_KEY, merged);
}

function saveActivity() {
  writeJson(ACTIVITY_KEY, { items: activity, unread, nextId });
}

function loadActivity() {
  const saved = readJson(ACTIVITY_KEY, null);
  if (!saved || !Array.isArray(saved.items)) return;
  activity = saved.items
    .filter((item) => item && typeof item.title === "string" && item.title)
    .slice(0, MAX_ITEMS);
  unread = Math.max(0, Math.min(Number(saved.unread) || 0, activity.length));
  nextId = Math.max(nextId, Number(saved.nextId) || 1);
}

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
  const finishing = job.status === "finalising";
  /* v1.5.9a: once every byte is in, say what is happening and drop the (meaningless) speed. */
  const speed = job.status === "downloading" && Number(job.speed_bps) > 0 ? ` · ${formatSpeed(job.speed_bps)}` : "";
  const dest = job.target_folder ? ` · ${job.target_folder}` : "";
  const repo = job.repo_id ? `${job.repo_id} · ` : "";
  meta.textContent = finishing
    ? `${repo}${job.message || "Finishing… (verifying and moving into place)"} · ${total}${dest}`
    : `${repo}Downloading · ${formatBytes(job.downloaded_bytes)} / ${total}${speed}${dest}`;
  if (finishing) row.classList.add("is-finishing");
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
    if (item.count > 1) {
      const count = document.createElement("span");
      count.className = "notify-count";
      count.textContent = `×${item.count}`;
      titleWrap.append(count);
    }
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
  /* v1.6.1 (LDP-108): renderNotifications() runs on every download/copy poll tick while the
     popover is open. Rebuilding this list each time destroyed the open "Hide for…" <select>
     (and the custom-hours box) mid-click, so the menu vanished. Only rebuild when the notices
     actually changed, and never while the user is using a control inside the list. */
  const signature = JSON.stringify(
    updateNotices.map((n) => [noticeDismissKey(n), n.title || "", n.detail || "", readDefaultSnoozeHours()]),
  );
  const focusedSnooze = document.activeElement?.closest?.(".notify-snooze");
  const busy = (focusedSnooze && list.contains(focusedSnooze)) || list.dataset.snoozeBusy === "1";
  if (list.childElementCount && (signature === list.dataset.signature || busy)) {
    ensureSnoozeControls(list);
    return;
  }
  list.dataset.signature = signature;
  list.replaceChildren();
  updateNotices.forEach((notice) => {
    const row = document.createElement("div");
    row.className = "notify-job notify-update";
    row.dataset.updateComponent = notice.component || "";
    const head = document.createElement("div");
    head.className = "notify-job-head";
    const title = document.createElement("strong");
    title.textContent = notice.title || "Update available";
    title.classList.add("notify-update-title");
    title.title = "Open in Settings";
    title.addEventListener("click", () => {
      closeNotifications();
      window.dispatchEvent(new CustomEvent("anvil:open-settings-card", { detail: { card: "updates-card" } }));
    });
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
    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.className = "btn btn-ghost btn-compact notify-update-dismiss";
    dismiss.textContent = "×";
    dismiss.title = "Dismiss";
    dismiss.setAttribute("aria-label", `Dismiss ${notice.title || "update notice"}`);
    dismiss.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      dismissUpdateNotice(notice);
    });
    actions.append(info, apply, dismiss);
    head.append(title, actions);
    row.dataset.dismissKey = noticeDismissKey(notice);
    const meta = document.createElement("div");
    meta.className = "notify-meta";
    meta.textContent = notice.detail || "";
    row.append(head, meta);
    row._anvilNotice = notice;
    if (snoozeSupported(notice)) row.append(buildSnoozeControl(notice));
    list.append(row);
  });
  ensureSnoozeControls(list);
}

/* v1.6.2: the "Hide for…" menu went missing on the llama.cpp notice after the LDP-108
   no-rebuild change (a row kept from an earlier render could be left without it). Make sure
   every llama.cpp row has exactly one menu, without touching a menu that is open. */
function ensureSnoozeControls(list) {
  list.querySelectorAll(".notify-update").forEach((row) => {
    const notice = row._anvilNotice || { component: row.dataset.updateComponent };
    if (!snoozeSupported(notice)) return;
    const controls = row.querySelectorAll(":scope > .notify-snooze");
    if (!controls.length) row.append(buildSnoozeControl(notice));
    else controls.forEach((ctl, i) => { if (i > 0 && !ctl.contains(document.activeElement)) ctl.remove(); });
  });
}

export function setUpdateNotices(list) {
  lastUpdateNoticeList = Array.isArray(list) ? list.slice() : [];
  updateNotices = filterVisibleUpdateNotices(lastUpdateNoticeList);
  renderNotifications();
  scheduleSnoozeRefresh();
}

export function dismissUpdateNotice(notice) {
  const key = noticeDismissKey(notice);
  if (key) rememberDismissedKey(key);
  updateNotices = updateNotices.filter((item) => noticeDismissKey(item) !== key);
  renderNotifications();
}

function dismissVisibleUpdateNotices() {
  const dismissed = readDismissedUpdateKeys();
  updateNotices.forEach((notice) => {
    const key = noticeDismissKey(notice);
    if (key && !dismissed.includes(key)) dismissed.push(key);
  });
  writeDismissedUpdateKeys(dismissed);
  updateNotices = [];
}

export function renderNotifications() {
  updateBadge();
  if (!isOpen()) return;
  renderUpdatesList();
  /* v1.6.2: while the "Hide for…" menu is open, leave the rest of the popover alone too; a
     relayout under an open native <select> can close its option list in some browsers. */
  if (document.getElementById("notify-updates-list")?.dataset.snoozeBusy === "1") return;
  renderActiveList();
  renderActivityList();
  positionPopover();
}

export function pushNotification({ title, detail = "", kind = "info", key = "" } = {}) {
  const text = String(title || "").trim();
  if (!text) return false;
  const stableKey = String(key || "").trim();
  if (stableKey && (readClearedKeys().includes(stableKey) || activity.some((item) => item.key === stableKey))) {
    return false; // already shown, or cleared by the user: never bring it back
  }
  const info = detail ? String(detail) : "";
  const top = activity[0];
  if (!stableKey && top && !top.key && top.title === text && top.detail === info && top.kind === (kind || "info")) {
    // The same message again (e.g. a repeating error): bump a counter instead of flooding the list.
    top.count = (Number(top.count) || 1) + 1;
    top.time = nowLabel();
  } else {
    activity.unshift({
      id: `n-${nextId}`,
      time: nowLabel(),
      kind: kind || "info",
      title: text,
      detail: info,
      ...(stableKey ? { key: stableKey } : {}),
    });
    nextId += 1;
    if (activity.length > MAX_ITEMS) activity.length = MAX_ITEMS;
  }
  if (!isOpen()) unread += 1;
  saveActivity();
  renderNotifications();
  return true;
}

export function closeNotifications() {
  const pop = document.getElementById("notify-popover");
  const btn = document.getElementById("notify-btn");
  if (pop) pop.hidden = true;
  const updatesList = document.getElementById("notify-updates-list");
  if (updatesList) updatesList.dataset.snoozeBusy = "";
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
  hooks.closeUserMenu?.();
  mountPopover();
  pop.hidden = false;
  btn.setAttribute("aria-expanded", "true");
  open = true;
  unread = 0;
  saveActivity();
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

/* v1.5.9: read-only copy of Recent Activity (tests, other modules). */
export function getActivity() {
  return activity.map((item) => ({ ...item }));
}

export function clearActivity() {
  rememberClearedKeys(activity.map((item) => item.key).filter(Boolean));
  activity = [];
  unread = 0;
  saveActivity();
  /* Dismiss currently shown update notices, but never hide or cancel active/running transfers. */
  dismissVisibleUpdateNotices();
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
    closeNotifications();
  });
  document.addEventListener("click", (event) => {
    if (!isOpen()) return;
    if (event.target.closest("#notify-wrap, #notify-popover")) return;
    closeNotifications();
  });
  window.addEventListener("resize", () => {
    if (isOpen()) positionPopover();
  });
  /* Clear (or a new notification) in another tab updates this one too, so a second open tab
     cannot write the old list back. */
  window.addEventListener("storage", (event) => {
    if (event.key !== ACTIVITY_KEY && event.key !== null) return;
    activity = [];
    unread = 0;
    loadActivity();
    renderNotifications();
  });
}

/* v1.5.10j: Settings → Updates & Core Sync → "Update notice snooze" (default Hide for… length). */
function bindSnoozeSettings() {
  const select = document.getElementById("update-snooze-default");
  const customWrap = document.getElementById("update-snooze-custom-wrap");
  const custom = document.getElementById("update-snooze-custom");
  const status = document.getElementById("update-snooze-status");
  if (!select) return;
  const presets = SNOOZE_PRESETS.map((p) => String(p.hours));
  const paint = () => {
    const def = readDefaultSnoozeHours();
    if (presets.includes(String(def))) {
      select.value = String(def);
      if (customWrap) customWrap.hidden = true;
    } else {
      select.value = "custom";
      if (customWrap) customWrap.hidden = false;
      if (custom) custom.value = String(def);
    }
    const until = readUpdateSnoozes().llama;
    if (status) {
      const parts = [`Default: ${formatSnoozeHours(def)}.`];
      if (until && until > Date.now()) {
        parts.push(`llama.cpp update notices are hidden until ${new Date(until).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}.`);
      }
      status.textContent = parts.join(" ");
    }
  };
  select.addEventListener("change", () => {
    if (select.value === "custom") {
      if (customWrap) customWrap.hidden = false;
      if (custom) {
        custom.value = String(readDefaultSnoozeHours());
        custom.focus();
      }
      return;
    }
    writeDefaultSnoozeHours(Number(select.value));
    paint();
  });
  custom?.addEventListener("change", () => {
    const h = Number(custom.value);
    if (Number.isFinite(h) && h > 0) writeDefaultSnoozeHours(h);
    paint();
  });
  paint();
}

export function initNotifications(nextHooks) {
  hooks = nextHooks || {};
  bindSnoozeSettings();
  loadActivity();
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
