const CATEGORY_LABELS = {
  all: "All",
  coding: "Coding",
  vision: "Vision",
  reasoning: "Reasoning",
  small: "Small / Fast",
};

let hooks = {};
let marketState = {
  q: "",
  sort: "downloads",
  category: "all",
  models: [],
  dest: "",
  folders: [],
  downloads: [],
  seenCompleted: new Set(),
  inflight: 0,
  filesCache: new Map(),
  searchTimer: 0,
  pollTimer: 0,
  pollMs: 0,
  pollKeepAlive: false,
  bound: false,
  listeners: [],
};

function api(path, options) {
  return hooks.api(path, options);
}

function formatCount(value) {
  const num = Number(value) || 0;
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(num >= 10_000_000 ? 0 : 1).replace(/\.0$/, "")}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(num >= 10_000 ? 0 : 1).replace(/\.0$/, "")}k`;
  return String(num);
}

function formatSpeed(bps) {
  const fn = hooks.formatDataSize || ((n) => `${n} B`);
  return `${fn(Number(bps) || 0)}/s`;
}

function formatBytes(value) {
  const fn = hooks.formatDataSize || ((n) => `${n} B`);
  return fn(Number(value) || 0);
}

function setStatus(message) {
  const el = document.getElementById("market-status");
  if (el) el.textContent = message;
}

async function loadDestinations() {
  const select = document.getElementById("market-dest");
  if (!select) return;
  try {
    const data = await api("/api/models/folders");
    const folders = data.upload_folders || [];
    marketState.folders = folders;
    const previous = marketState.dest || select.value;
    select.replaceChildren();
    if (!folders.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No writable folders";
      select.append(option);
      select.disabled = true;
      return;
    }
    select.disabled = false;
    folders.forEach((folder) => {
      const option = document.createElement("option");
      option.value = folder.path;
      const free = folder.free_human ? ` · ${folder.free_human} free` : "";
      option.textContent = `${folder.path}${free}`;
      select.append(option);
    });
    const preferred = folders.find((item) => item.path === previous) || folders.find((item) => item.default_upload) || folders[0];
    select.value = preferred.path;
    marketState.dest = select.value;
  } catch (error) {
    select.replaceChildren();
    const option = document.createElement("option");
    option.value = "";
    option.textContent = error.message || "Could not load folders";
    select.append(option);
  }
}

function renderCards() {
  const grid = document.getElementById("market-grid");
  if (!grid) return;
  grid.replaceChildren();
  const models = marketState.models;
  if (!models.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "No Hugging Face GGUF models matched that search.";
    grid.append(empty);
    return;
  }
  models.forEach((model) => {
    const card = document.createElement("article");
    card.className = "market-card";

    const header = document.createElement("header");
    const title = document.createElement("h3");
    title.textContent = model.name || model.repo_id;
    const author = document.createElement("span");
    author.className = "pill";
    author.textContent = model.author || "HF";
    header.append(title, author);

    const meta = document.createElement("p");
    meta.className = "market-meta";
    meta.textContent = `${formatCount(model.downloads)} downloads · ${formatCount(model.likes)} likes`;

    const caps = document.createElement("div");
    caps.className = "market-caps";
    (model.capabilities || []).forEach((cap) => {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = cap;
      caps.append(pill);
    });

    const link = document.createElement("a");
    link.className = "market-hf";
    link.href = model.hf_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "HF ↗";

    const drawer = document.createElement("details");
    drawer.className = "drawer market-files-drawer";
    drawer.dataset.repoId = model.repo_id;
    const summary = document.createElement("summary");
    summary.textContent = "Choose Quant & Download";
    const body = document.createElement("div");
    body.className = "drawer-body market-quant-list";
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "Open to load available .gguf quants.";
    body.append(hint);
    drawer.append(summary, body);
    drawer.addEventListener("toggle", () => {
      if (drawer.open) loadRepoFiles(drawer, model.repo_id);
    });

    card.append(header, meta);
    if (caps.childElementCount) card.append(caps);
    card.append(link, drawer);
    grid.append(card);
  });
}

async function loadRepoFiles(drawer, repoId) {
  const body = drawer.querySelector(".market-quant-list");
  if (!body) return;
  if (marketState.filesCache.has(repoId)) {
    renderFileList(body, repoId, marketState.filesCache.get(repoId));
    return;
  }
  body.replaceChildren();
  const hint = document.createElement("p");
  hint.className = "hint";
  hint.textContent = "Loading quants…";
  body.append(hint);
  try {
    const data = await api(`/api/marketplace/files?repo_id=${encodeURIComponent(repoId)}`);
    marketState.filesCache.set(repoId, data);
    renderFileList(body, repoId, data);
  } catch (error) {
    body.replaceChildren();
    const err = document.createElement("p");
    err.className = "hint";
    err.textContent = error.message || "Could not list files.";
    body.append(err);
  }
}

function renderFileList(body, repoId, data) {
  body.replaceChildren();
  const files = data.files || [];
  if (!files.length) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "No .gguf files were listed for this repo.";
    body.append(hint);
    return;
  }
  files.forEach((file) => {
    const row = document.createElement("div");
    row.className = "market-quant-row";
    const info = document.createElement("div");
    info.className = "market-quant-info";
    const name = document.createElement("strong");
    name.textContent = file.quant ? `${file.quant} · ${file.basename}` : file.basename;
    const size = document.createElement("span");
    size.textContent = file.size_human || formatBytes(file.size_bytes);
    const fit = document.createElement("span");
    fit.className = `fit-badge is-${file.fit_kind || "fit"}`;
    fit.textContent = file.fit || "";
    info.append(name, size, fit);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn btn-accent-outline btn-compact";
    button.textContent = "Download";
    button.addEventListener("click", (event) => {
      event.preventDefault();
      startDownload(repoId, file.filename);
    });
    row.append(info, button);
    body.append(row);
  });
}

async function searchMarketplace({ silent = false } = {}) {
  const q = marketState.q;
  const sort = marketState.sort;
  const category = marketState.category;
  if (!silent) setStatus("Searching Hugging Face…");
  marketState.inflight += 1;
  try {
    const params = new URLSearchParams({
      q,
      sort,
      limit: "12",
    });
    if (category && category !== "all") params.set("category", category);
    const data = await api(`/api/marketplace/search?${params.toString()}`);
    marketState.models = data.models || [];
    const cached = data.cached ? " (cached)" : "";
    const label = CATEGORY_LABELS[category] || "All";
    setStatus(
      marketState.models.length
        ? `Showing ${marketState.models.length} GGUF repo${marketState.models.length === 1 ? "" : "s"} · ${label}${cached}.`
        : "No Hugging Face GGUF models matched that search.",
    );
    renderCards();
  } catch (error) {
    setStatus(error.message || "Could not reach the Hugging Face marketplace.");
    if (!silent) hooks.showToast?.(error.message || "Marketplace search failed.", "error");
  } finally {
    marketState.inflight = Math.max(0, marketState.inflight - 1);
  }
}

function scheduleSearch() {
  window.clearTimeout(marketState.searchTimer);
  marketState.searchTimer = window.setTimeout(() => searchMarketplace(), 250);
}

async function startDownload(repoId, filename) {
  const dest = document.getElementById("market-dest")?.value || marketState.dest;
  if (!dest) {
    hooks.showToast?.("Choose a writable destination folder first.", "error");
    return;
  }
  try {
    const result = await api("/api/marketplace/downloads", {
      method: "POST",
      body: JSON.stringify({ repo_id: repoId, filename, target_folder: dest }),
    });
    if (result?.download) {
      upsertDownload(result.download);
      renderDownloads();
      emitDownloadsChange();
      beginDownloadPoll();
    }
    hooks.showToast?.(`Downloading ${filename.split("/").pop()}…`);
  } catch (error) {
    hooks.showToast?.(error.message || "Could not start the download.", "error");
  }
}

function upsertDownload(job) {
  if (!job?.id) return;
  const index = marketState.downloads.findIndex((item) => item.id === job.id);
  if (index >= 0) marketState.downloads[index] = job;
  else marketState.downloads.unshift(job);
}

function activeDownloads() {
  return marketState.downloads.filter((item) => item.status === "downloading" || item.status === "finalising");
}

function renderDownloads() {
  const card = document.getElementById("market-downloads");
  const list = document.getElementById("market-downloads-list");
  const kicker = document.getElementById("market-downloads-kicker");
  if (!card || !list) return;
  const jobs = marketState.downloads.filter((item) => item.status !== "canceled");
  card.hidden = jobs.length === 0;
  const active = activeDownloads();
  if (kicker) {
    kicker.textContent = active.length
      ? `${active.length} in progress`
      : jobs.length
        ? "Recent downloads"
        : "In progress";
  }
  list.replaceChildren();
  jobs.slice(0, 8).forEach((job) => {
    const row = document.createElement("div");
    row.className = "market-download-row";
    const meta = document.createElement("div");
    meta.className = "market-download-meta";
    const title = document.createElement("strong");
    title.textContent = job.basename || job.filename;
    const stats = document.createElement("span");
    const total = job.total_bytes ? formatBytes(job.total_bytes) : "unknown size";
    const speed = job.status === "downloading" ? ` · ${formatSpeed(job.speed_bps)}` : "";
    stats.textContent = `${formatBytes(job.downloaded_bytes)} / ${total}${speed}`;
    meta.append(title, stats);
    if (job.status === "downloading" || job.status === "finalising") {
      const cancel = document.createElement("button");
      cancel.type = "button";
      cancel.className = "btn btn-ghost btn-compact";
      cancel.textContent = "Cancel";
      cancel.addEventListener("click", (event) => {
        event.preventDefault();
        cancelDownload(job.id);
      });
      meta.append(cancel);
    } else if (job.status === "completed") {
      const done = document.createElement("span");
      done.className = "pill";
      done.textContent = "Completed";
      meta.append(done);
    } else if (job.status === "error") {
      const err = document.createElement("span");
      err.className = "pill";
      err.textContent = "Error";
      meta.append(err);
    }
    const track = document.createElement("div");
    track.className = "progress-track";
    const bar = document.createElement("div");
    bar.className = "progress-bar";
    bar.style.setProperty("--progress", `${Math.max(0, Math.min(100, Number(job.percent) || 0))}%`);
    track.append(bar);
    row.append(meta, track);
    if (job.error) {
      const hint = document.createElement("p");
      hint.className = "hint";
      hint.textContent = job.error;
      row.append(hint);
    }
    list.append(row);
  });
}

async function cancelDownload(id) {
  try {
    const result = await api(`/api/marketplace/downloads/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (result?.download) upsertDownload(result.download);
    renderDownloads();
    emitDownloadsChange();
    hooks.showToast?.("Download cancelled.");
  } catch (error) {
    hooks.showToast?.(error.message || "Could not cancel that download.", "error");
  }
}

async function handleCompleted(job) {
  if (!job || marketState.seenCompleted.has(job.id) || job.status !== "completed") return;
  marketState.seenCompleted.add(job.id);
  hooks.showBusy?.("Please wait — finalising download & updating model list…");
  try {
    await hooks.refreshLibrary?.({ scan: true });
  } catch {
    try {
      await hooks.refreshLibrary?.();
    } catch {
      /* library refresh is best-effort */
    }
  } finally {
    hooks.hideBusy?.();
  }
  hooks.showToast?.("Download finished", "success", job.basename || job.filename);
}

async function pullDownloads() {
  try {
    const data = await api("/api/marketplace/downloads");
    const jobs = data.downloads || [];
    marketState.downloads = jobs;
    renderDownloads();
    emitDownloadsChange();
    for (const job of jobs) {
      if (job.status === "completed") await handleCompleted(job);
      if (job.status === "error" && !marketState.seenCompleted.has(`err-${job.id}`)) {
        marketState.seenCompleted.add(`err-${job.id}`);
        hooks.showToast?.(job.error || "Download failed.", "error");
      }
    }
    syncDownloadPoll();
  } catch {
    /* polling is best-effort */
  }
}

function emitDownloadsChange() {
  marketState.listeners.forEach((fn) => {
    try {
      fn(marketState.downloads);
    } catch {
      /* ignore listener errors */
    }
  });
}

function desiredPollInterval() {
  if (activeDownloads().length) return 1000;
  if (marketState.pollKeepAlive) return 1500;
  return 0;
}

function syncDownloadPoll() {
  const interval = desiredPollInterval();
  if (!interval) {
    window.clearInterval(marketState.pollTimer);
    marketState.pollTimer = 0;
    marketState.pollMs = 0;
    return;
  }
  if (marketState.pollTimer && marketState.pollMs === interval) return;
  window.clearInterval(marketState.pollTimer);
  marketState.pollMs = interval;
  marketState.pollTimer = window.setInterval(pullDownloads, interval);
}

function beginDownloadPoll() {
  syncDownloadPoll();
  pullDownloads();
}

export function setDownloadPollKeepAlive(on) {
  marketState.pollKeepAlive = Boolean(on);
  syncDownloadPoll();
}

export function onDownloadsChange(fn) {
  if (typeof fn === "function") marketState.listeners.push(fn);
}

export function getDownloadJobs() {
  return marketState.downloads.slice();
}

export function getActiveDownloads() {
  return activeDownloads();
}

export function cancelMarketplaceDownload(id) {
  return cancelDownload(id);
}

export { beginDownloadPoll, pullDownloads };

function bindMarketplace() {
  if (marketState.bound) return;
  marketState.bound = true;
  const form = document.getElementById("market-search-form");
  form?.addEventListener("submit", (event) => {
    event.preventDefault();
    marketState.q = document.getElementById("market-search")?.value.trim() || "";
    searchMarketplace();
  });
  document.getElementById("market-search")?.addEventListener("input", (event) => {
    marketState.q = event.target.value.trim();
    scheduleSearch();
  });
  document.getElementById("market-sort")?.addEventListener("change", (event) => {
    marketState.sort = event.target.value || "downloads";
    searchMarketplace();
  });
  document.getElementById("market-dest")?.addEventListener("change", (event) => {
    marketState.dest = event.target.value || "";
  });
  document.getElementById("market-chips")?.addEventListener("click", (event) => {
    const chip = event.target.closest("[data-market-category]");
    if (!chip) return;
    event.preventDefault();
    marketState.category = chip.dataset.marketCategory || "all";
    document.querySelectorAll("[data-market-category]").forEach((item) => {
      const active = item === chip;
      item.classList.toggle("is-active", active);
      item.setAttribute("aria-pressed", active ? "true" : "false");
    });
    searchMarketplace();
  });
}

export function initMarketplace(nextHooks) {
  hooks = nextHooks || {};
  bindMarketplace();
}

export async function refreshMarketplace({ force = false } = {}) {
  bindMarketplace();
  await loadDestinations();
  if (force || !marketState.models.length) {
    await searchMarketplace({ silent: Boolean(marketState.models.length) });
  }
  beginDownloadPoll();
}
