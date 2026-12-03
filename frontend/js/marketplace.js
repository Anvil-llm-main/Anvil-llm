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
  vram: "any",
  source: "all",
  sources: [],
  budget: null,
  warnings: [],
  models: [],
  dest: "",
  folders: [],
  downloads: [],
  seenCompleted: new Set(),
  showAllQuants: new Set(),
  inflight: 0,
  filesCache: new Map(),
  searchTimer: 0,
  searchGen: 0,
  pageSize: 24,
  offset: 0,
  hasMore: false,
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

/* v1.5.1: download bar ETA from the backend's rolling transfer rate. */
function formatEta(seconds) {
  const n = Number(seconds);
  if (seconds === null || seconds === undefined || !Number.isFinite(n) || n < 0) return "";
  if (n < 60) return ` · ${Math.max(1, Math.round(n))}s left`;
  if (n < 3600) {
    const m = Math.floor(n / 60);
    const sec = Math.round(n % 60);
    return ` · ${m}m ${String(sec).padStart(2, "0")}s left`;
  }
  const h = Math.floor(n / 3600);
  const m = Math.round((n % 3600) / 60);
  return ` · ${h}h ${String(m).padStart(2, "0")}m left`;
}

function formatBytes(value) {
  const fn = hooks.formatDataSize || ((n) => `${n} B`);
  return fn(Number(value) || 0);
}

function setStatus(message) {
  const el = document.getElementById("market-status");
  if (el) el.textContent = message;
}

function bytesToGb(bytes) {
  return (Number(bytes) || 0) / (1024 * 1024 * 1024);
}

function formatGb(value) {
  const num = Number(value) || 0;
  const text = num >= 10 ? num.toFixed(0) : num.toFixed(1);
  return `${text.replace(/\.0$/, "")} GB`;
}

function hardwareBudgetGb(budget) {
  if (!budget) return null;
  if (budget.has_gpu && Number(budget.vram_bytes) > 0) return bytesToGb(budget.vram_bytes);
  if (Number(budget.ram_bytes) > 0) return bytesToGb(budget.ram_bytes);
  return null;
}

function hardwareLabel(budget) {
  if (!budget) return "Fits My Hardware";
  if (budget.has_gpu && Number(budget.vram_bytes) > 0) {
    return `Fits My Hardware (${formatGb(bytesToGb(budget.vram_bytes))})`;
  }
  if (Number(budget.ram_bytes) > 0) {
    return `Fits My Hardware (${formatGb(bytesToGb(budget.ram_bytes))} RAM)`;
  }
  return "Fits My Hardware";
}

function updateHardwareOption(budget) {
  if (budget) marketState.budget = budget;
  const option = document.getElementById("market-vram-hardware");
  if (option) option.textContent = hardwareLabel(marketState.budget);
}

function activeVramGb() {
  if (marketState.vram === "any") return null;
  if (marketState.vram === "hardware") return hardwareBudgetGb(marketState.budget);
  const value = Number(marketState.vram);
  return Number.isFinite(value) && value > 0 ? value : null;
}

function vramFilterLabel() {
  if (marketState.vram === "hardware") return hardwareLabel(marketState.budget);
  const option = document.getElementById("market-vram")?.selectedOptions?.[0];
  return option?.textContent || "the selected VRAM limit";
}

function formatVramHint(gb) {
  const num = Number(gb);
  if (!Number.isFinite(num) || num <= 0) return "";
  const text = num >= 10 ? num.toFixed(0) : num.toFixed(1);
  return `~${text.replace(/\.0$/, "")} GB+`;
}

function filesCacheKey(sourceId, repoId) {
  return `${sourceId || "huggingface"}::${repoId}`;
}

function fileFitsCap(file, capGb) {
  if (capGb == null) return true;
  return (Number(file.size_bytes) || 0) * 1.15 <= capGb * 1024 * 1024 * 1024;
}

function badgeForFile(file, capGb) {
  if (capGb == null) {
    return { label: file.fit || "", kind: file.fit_kind || "fit" };
  }
  const size = Number(file.size_bytes) || 0;
  const cap = capGb * 1024 * 1024 * 1024;
  if (size * 1.15 <= cap) return { label: "Fits in VRAM", kind: "fit" };
  if (size <= cap * 1.85) return { label: "Partial Offload", kind: "offload" };
  return { label: "Too Large for VRAM", kind: "large" };
}

function viewingMultipleSources() {
  return marketState.source === "all" && (marketState.sources || []).filter((item) => item.enabled).length > 1;
}

function collectDestinationFolders(data) {
  const seen = new Set();
  const folders = [];
  for (const item of [...(data.folders || []), ...(data.upload_folders || []), ...(data.readonly_folders || [])]) {
    const path = item?.path;
    if (!path || seen.has(path)) continue;
    seen.add(path);
    folders.push(item);
  }
  return folders;
}

function folderOptionLabel(folder) {
  if (!folder.writable) return `${folder.path} (read-only)`;
  const free = folder.free_human ? ` · ${folder.free_human} free` : "";
  return `${folder.path}${free}`;
}

function writableDestinations() {
  return (marketState.folders || []).filter((item) => item.writable);
}

function fillDestinationSelect(select) {
  const folders = marketState.folders || [];
  const previous = marketState.dest || select.value;
  select.replaceChildren();
  if (!folders.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No model folders";
    select.append(option);
    select.disabled = true;
    return;
  }
  select.disabled = false;
  folders.forEach((folder) => {
    const option = document.createElement("option");
    option.value = folder.path;
    option.disabled = !folder.writable;
    option.textContent = folderOptionLabel(folder);
    select.append(option);
  });
  const writables = writableDestinations();
  const preferred = writables.find((item) => item.path === previous) || writables.find((item) => item.default_upload) || writables[0];
  if (preferred) {
    select.value = preferred.path;
    return;
  }
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "No writable folders";
  select.insertBefore(placeholder, select.firstChild);
  select.value = "";
}

function syncDestinationSelects(origin) {
  const next = origin?.value || marketState.dest;
  if (writableDestinations().some((item) => item.path === next)) {
    marketState.dest = next;
  }
  document.querySelectorAll("#market-dest, select[data-market-dest]").forEach((select) => {
    if (select === origin) return;
    if (marketState.dest && [...select.options].some((opt) => opt.value === marketState.dest && !opt.disabled)) {
      select.value = marketState.dest;
    }
  });
}

async function loadDestinations() {
  const select = document.getElementById("market-dest");
  if (!select) return;
  try {
    const data = await api("/api/models/folders");
    marketState.folders = collectDestinationFolders(data);
    fillDestinationSelect(select);
    if (select.value) marketState.dest = select.value;
    syncDestinationSelects(select);
  } catch (error) {
    select.replaceChildren();
    const option = document.createElement("option");
    option.value = "";
    option.textContent = error.message || "Could not load folders";
    select.append(option);
    select.disabled = true;
  }
}

function renderQuantDestination(host) {
  if (!host) return;
  host.replaceChildren();
  const label = document.createElement("label");
  label.className = "field";
  const span = document.createElement("span");
  span.textContent = "SAVE TO";
  const select = document.createElement("select");
  select.dataset.marketDest = "1";
  select.setAttribute("aria-label", "Save to folder");
  fillDestinationSelect(select);
  select.addEventListener("change", () => {
    syncDestinationSelects(select);
  });
  label.append(span, select);
  host.append(label);
}

function quantParts(drawer) {
  return {
    dest: drawer?.querySelector(".market-quant-dest"),
    list: drawer?.querySelector(".market-quant-list"),
  };
}

function renderCards() {
  const grid = document.getElementById("market-grid");
  if (!grid) return;
  grid.replaceChildren();
  const models = marketState.models;
  if (!models.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "No GGUF models matched that search.";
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
    meta.className = "market-meta market-card-meta-row";
    meta.textContent = `${formatCount(model.downloads)} downloads · ${formatCount(model.likes)} likes`;
    if (model.estimated_min_vram_gb != null) {
      const hint = document.createElement("span");
      hint.className = "pill market-vram-hint";
      hint.textContent = formatVramHint(model.estimated_min_vram_gb);
      meta.append(" ", hint);
    } else if (model.size_unknown && activeVramGb() != null) {
      const hint = document.createElement("span");
      hint.className = "pill market-vram-hint";
      hint.textContent = "Size unknown";
      meta.append(" ", hint);
    }
    if (viewingMultipleSources() && model.source_name) {
      const sourcePill = document.createElement("span");
      sourcePill.className = "pill market-source-pill";
      sourcePill.textContent = model.source_name;
      meta.append(" ", sourcePill);
    }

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
    link.href = model.page_url || model.hf_url || "";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const linkLabels = { huggingface: "HF ↗", ollama: "Ollama ↗", modelscope: "ModelScope ↗" };
    link.textContent = linkLabels[model.source_id] || `${model.source_name || "Source"} ↗`;

    const drawer = document.createElement("details");
    drawer.className = "drawer market-files-drawer";
    drawer.dataset.repoId = model.repo_id;
    drawer.dataset.sourceId = model.source_id || "huggingface";
    const summary = document.createElement("summary");
    summary.textContent = "Choose Quant & Download";
    const body = document.createElement("div");
    body.className = "drawer-body market-files-body";
    const dest = document.createElement("div");
    dest.className = "market-quant-dest";
    dest.hidden = true;
    const list = document.createElement("div");
    list.className = "market-quant-list";
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "Open to load available .gguf quants.";
    list.append(hint);
    body.append(dest, list);
    drawer.append(summary, body);
    drawer.addEventListener("toggle", () => {
      if (drawer.open) loadRepoFiles(drawer, model.repo_id, model.source_id || "huggingface");
    });

    card.append(header, meta);
    if (caps.childElementCount) card.append(caps);
    card.append(link, drawer);
    grid.append(card);
  });
}

async function loadRepoFiles(drawer, repoId, sourceId) {
  const { dest, list } = quantParts(drawer);
  if (!list) return;
  const source = sourceId || drawer.dataset.sourceId || "huggingface";
  const cacheKey = filesCacheKey(source, repoId);
  if (marketState.filesCache.has(cacheKey)) {
    renderFileList(drawer, repoId, marketState.filesCache.get(cacheKey), source);
    return;
  }
  if (dest) dest.hidden = true;
  list.replaceChildren();
  const hint = document.createElement("p");
  hint.className = "hint";
  hint.textContent = "Loading quants…";
  list.append(hint);
  try {
    const params = new URLSearchParams({ repo_id: repoId, source });
    const data = await api(`/api/marketplace/files?${params.toString()}`);
    marketState.filesCache.set(cacheKey, data);
    renderFileList(drawer, repoId, data, source);
  } catch (error) {
    renderQuantDestination(dest);
    if (dest) dest.hidden = false;
    list.replaceChildren();
    const detail = error?.data?.detail;
    const message = (detail && typeof detail === "object" && detail.message) || error.message || "Could not list files.";
    const err = document.createElement("p");
    err.className = "hint market-file-error";
    err.textContent = message;
    list.append(err);
    const pageUrl = detail && typeof detail === "object" ? detail.page_url : "";
    if (pageUrl) {
      const link = document.createElement("a");
      link.className = "market-hf";
      link.href = pageUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Open on ModelScope ↗";
      list.append(link);
    }
  }
}

function renderFileList(drawer, repoId, data, sourceId) {
  const { dest, list } = typeof drawer.querySelector === "function"
    ? quantParts(drawer)
    : { dest: null, list: drawer };
  if (!list) return;
  list.replaceChildren();
  renderQuantDestination(dest);
  if (dest) dest.hidden = false;
  const files = data.files || [];
  if (!files.length) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "No .gguf files were listed for this repo.";
    list.append(hint);
    return;
  }
  const capGb = activeVramGb();
  const cacheKey = filesCacheKey(sourceId || data.source_id || "huggingface", repoId);
  const showAll = capGb == null || marketState.showAllQuants.has(cacheKey);
  const visible = showAll ? files : files.filter((file) => fileFitsCap(file, capGb));
  if (capGb != null && visible.length !== files.length) {
    const note = document.createElement("p");
    note.className = "hint market-quant-note";
    if (visible.length) {
      note.textContent = `Showing ${visible.length} of ${files.length} quants fitting ${vramFilterLabel()} `;
    } else {
      note.textContent = `No quants in this repo fit ${vramFilterLabel()} `;
    }
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "btn btn-ghost btn-compact";
    toggle.textContent = "Show all";
    toggle.addEventListener("click", (event) => {
      event.preventDefault();
      marketState.showAllQuants.add(cacheKey);
      renderFileList(drawer, repoId, data, sourceId);
    });
    note.append(toggle);
    list.append(note);
  }
  visible.forEach((file) => {
    const row = document.createElement("div");
    row.className = "market-quant-row";
    const info = document.createElement("div");
    info.className = "market-quant-info";
    const name = document.createElement("strong");
    name.textContent = file.quant ? `${file.quant} · ${file.basename}` : file.basename;
    const size = document.createElement("span");
    size.textContent = file.size_human || formatBytes(file.size_bytes);
    const badge = badgeForFile(file, marketState.vram === "hardware" ? null : capGb);
    const fit = document.createElement("span");
    fit.className = `fit-badge is-${badge.kind}`;
    fit.textContent = badge.label;
    const radarHost = document.createElement("span");
    radarHost.className = "market-radar-slot";
    info.append(name, size, fit, radarHost);
    const check = document.createElement("button");
    check.type = "button";
    check.className = "btn btn-ghost btn-compact";
    check.textContent = "Check";
    check.title = "GGUF-Radar: inspect the header over HTTP Range (no weights downloaded)";
    check.addEventListener("click", (event) => {
      event.preventDefault();
      checkRemoteFile(repoId, file.filename, sourceId || data.source_id || "huggingface", radarHost);
    });
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn btn-accent-outline btn-compact";
    button.textContent = "Download";
    button.addEventListener("click", (event) => {
      event.preventDefault();
      const localDest = row.closest(".market-files-drawer")?.querySelector("select[data-market-dest]")?.value;
      startDownload(repoId, file.filename, sourceId || data.source_id || "huggingface", localDest);
    });
    const rowActions = document.createElement("div");
    rowActions.className = "market-quant-actions";
    rowActions.append(check, button);
    row.append(info, rowActions);
    list.append(row);
  });
}

function rerenderOpenQuantLists() {
  document.querySelectorAll(".market-files-drawer[open]").forEach((drawer) => {
    const repoId = drawer.dataset.repoId;
    const sourceId = drawer.dataset.sourceId || "huggingface";
    const data = marketState.filesCache.get(filesCacheKey(sourceId, repoId));
    if (data) renderFileList(drawer, repoId, data, sourceId);
  });
}

function currentSource() {
  return document.getElementById("market-source")?.value || marketState.source || "all";
}

function updateLoadMore() {
  const wrap = document.getElementById("market-more");
  if (wrap) wrap.hidden = !marketState.hasMore;
}

function searchErrorMessage(error) {
  const detail = error?.data?.detail;
  if (detail && typeof detail === "object" && detail.message) return detail.message;
  return error?.message || "Could not reach the marketplace.";
}

async function searchMarketplace({ silent = false, append = false } = {}) {
  const q = document.getElementById("market-search")?.value.trim() ?? marketState.q;
  marketState.q = q;
  const sort = marketState.sort;
  const category = marketState.category;
  const source = currentSource();
  marketState.source = source;
  if (!append) {
    marketState.offset = 0;
    marketState.hasMore = false;
  }
  const offset = append ? marketState.models.length : 0;
  const gen = (marketState.searchGen += 1);
  if (!silent) setStatus(append ? "Loading more models…" : "Searching models…");
  marketState.inflight += 1;
  try {
    const params = new URLSearchParams({
      q,
      sort,
      limit: String(marketState.pageSize),
      offset: String(offset),
      source,
    });
    if (category && category !== "all") params.set("category", category);
    if (marketState.vram === "hardware") params.set("fit_hardware", "true");
    else if (activeVramGb() != null) params.set("max_vram_gb", String(activeVramGb()));
    const data = await api(`/api/marketplace/search?${params.toString()}`);
    if (gen !== marketState.searchGen) return;
    const incoming = data.models || [];
    marketState.models = append ? marketState.models.concat(incoming) : incoming;
    marketState.warnings = data.warnings || [];
    marketState.hasMore = Boolean(data.has_more);
    marketState.offset = offset;
    updateHardwareOption(data.budget);
    const cached = data.cached ? " (cached)" : "";
    const label = CATEGORY_LABELS[category] || "All";
    const warn = marketState.warnings.length
      ? ` ${marketState.warnings[0].message || "A catalog source could not be reached."}`
      : "";
    const total = data.total != null ? data.total : marketState.models.length;
    setStatus(
      marketState.models.length
        ? `Showing ${marketState.models.length}${total > marketState.models.length ? ` of ${total}` : ""} GGUF repo${marketState.models.length === 1 ? "" : "s"} · ${label}${cached}.${warn}`
        : `No GGUF models matched that search.${warn}`,
    );
    renderCards();
    updateLoadMore();
  } catch (error) {
    if (gen !== marketState.searchGen) return;
    setStatus(searchErrorMessage(error));
    if (!silent) hooks.showToast?.(searchErrorMessage(error), "error");
    if (!append) updateLoadMore();
  } finally {
    marketState.inflight = Math.max(0, marketState.inflight - 1);
  }
}

function scheduleSearch() {
  window.clearTimeout(marketState.searchTimer);
  marketState.searchTimer = window.setTimeout(() => searchMarketplace(), 250);
}

function radarSummaryText(radar) {
  const findings = radar?.findings || [];
  const top = findings.slice(0, 5).map((item) => `• [${item.severity}] ${item.description}${item.key ? ` (${item.key})` : ""}`);
  return top.join("\n") + (findings.length > 5 ? `\n• …and ${findings.length - 5} more` : "");
}

function radarVerdictBadge(radar) {
  const badge = document.createElement("span");
  const verdict = radar?.verdict || "";
  badge.className = `radar-badge is-${verdict ? verdict.toLowerCase() : "unscanned"} is-compact`;
  badge.textContent = verdict || "Not checked";
  const count = (radar?.findings || []).length;
  badge.title = verdict
    ? `GGUF-Radar pre-download check: ${verdict}${count ? ` · ${count} finding${count === 1 ? "" : "s"}` : ""}${radar?.error ? ` · ${radar.error}` : ""}`
    : "GGUF-Radar has not checked this file yet";
  return badge;
}

async function checkRemoteFile(repoId, filename, sourceId, host) {
  if (host) {
    host.replaceChildren();
    const pending = document.createElement("span");
    pending.className = "radar-badge is-unscanned is-compact";
    pending.textContent = "Checking…";
    host.append(pending);
  }
  try {
    const data = await api("/api/radar/remote", {
      method: "POST",
      body: JSON.stringify({ repo_id: repoId, filename, source: sourceId || "huggingface" }),
    });
    if (host) host.replaceChildren(radarVerdictBadge(data?.radar));
    return data?.radar;
  } catch (error) {
    if (host) host.replaceChildren(radarVerdictBadge({ verdict: "ERROR", error: error.message }));
    return null;
  }
}

async function startDownload(repoId, filename, sourceId, destPath, { override = false } = {}) {
  const dest = destPath || marketState.dest || document.getElementById("market-dest")?.value;
  if (!dest) {
    hooks.showToast?.("Choose a writable destination folder first.", "error");
    return;
  }
  try {
    const result = await api("/api/marketplace/downloads", {
      method: "POST",
      body: JSON.stringify({
        repo_id: repoId,
        filename,
        target_folder: dest,
        source: sourceId || "huggingface",
        override_malicious: Boolean(override),
      }),
    });
    if (result?.download) {
      upsertDownload(result.download);
      renderDownloads();
      emitDownloadsChange();
      beginDownloadPoll();
    }
    const verdict = result?.download?.radar?.verdict;
    const note = verdict ? ` GGUF-Radar: ${verdict}.` : "";
    const kind = verdict === "WARNING" || verdict === "MALICIOUS" ? "warning" : "info";
    hooks.showToast?.(`Downloading ${filename.split("/").pop()}…${note}`, kind, verdict === "WARNING" ? radarSummaryText(result.download.radar) : "", { notify: false });
  } catch (error) {
    const detail = error?.data?.detail;
    if (error?.status === 409 && detail && detail.code === "radar_malicious") {
      const message = `${detail.message}\n\n${radarSummaryText(detail.radar)}\n\nThis file looks dangerous. Download it anyway?`;
      if (window.confirm(message)) {
        await startDownload(repoId, filename, sourceId, destPath, { override: true });
      } else {
        hooks.showToast?.(`Blocked ${filename.split("/").pop()} — GGUF-Radar verdict MALICIOUS.`, "error");
      }
      return;
    }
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
  const active = activeDownloads();
  // Only running downloads stay in the strip; finished ones move to the Notifications bell.
  card.hidden = active.length === 0;
  if (kicker) kicker.textContent = `${active.length} in progress`;
  list.replaceChildren();
  active.slice(0, 8).forEach((job) => {
    const row = document.createElement("div");
    row.className = "market-download-row";
    const meta = document.createElement("div");
    meta.className = "market-download-meta";
    const title = document.createElement("strong");
    title.textContent = job.basename || job.filename;
    const stats = document.createElement("span");
    const total = job.total_bytes ? formatBytes(job.total_bytes) : "unknown size";
    const speed = job.status === "downloading" ? ` · ${formatSpeed(job.avg_bps || job.speed_bps)}${formatEta(job.eta_seconds)}` : "";
    stats.textContent = `${formatBytes(job.downloaded_bytes)} / ${total}${speed}`;
    meta.append(title, stats);
    if (job.radar?.verdict) meta.append(radarVerdictBadge(job.radar));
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
    const eta = formatEta(job.status === "downloading" ? job.eta_seconds : null).replace(/^ · /, "");
    track.dataset.eta = eta;
    track.title = `${Number(job.percent || 0).toFixed(1)}%${eta ? ` · ${eta}` : ""}`;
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
    hooks.showToast?.("Download cancelled.", "info", "", { notify: false });
  } catch (error) {
    hooks.showToast?.(error.message || "Could not cancel that download.", "error");
  }
}

async function handleCompleted(job) {
  if (!job || marketState.seenCompleted.has(job.id) || job.status !== "completed") return;
  marketState.seenCompleted.add(job.id);
  const visible = hooks.isMarketplaceVisible ? hooks.isMarketplaceVisible() : true;
  if (visible) hooks.showBusy?.("Please wait — finalising download & updating model list…");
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
  const name = job.basename || String(job.filename || "").split("/").pop();
  if (visible) hooks.showToast?.("Download finished", "success", name, { notify: true });
  else hooks.notify?.("Download finished", "success", name);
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
    syncDestinationSelects(event.target);
  });
  document.getElementById("market-source")?.addEventListener("change", (event) => {
    window.clearTimeout(marketState.searchTimer);
    marketState.source = event.target.value || "all";
    searchMarketplace();
  });
  document.getElementById("market-load-more")?.addEventListener("click", (event) => {
    event.preventDefault();
    searchMarketplace({ append: true });
  });
  document.getElementById("market-vram")?.addEventListener("change", (event) => {
    marketState.vram = event.target.value || "any";
    marketState.showAllQuants.clear();
    searchMarketplace();
    rerenderOpenQuantLists();
  });
  document.getElementById("market-sources-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    const drawer = document.getElementById("market-sources-drawer");
    if (!drawer) return;
    drawer.open = !drawer.open;
    event.currentTarget.setAttribute("aria-expanded", drawer.open ? "true" : "false");
    if (drawer.open) loadSources();
  });
  document.getElementById("market-source-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    addCustomSource();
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

async function loadSources() {
  const select = document.getElementById("market-source");
  try {
    const data = await api("/api/marketplace/sources");
    marketState.sources = data.sources || [];
    const previous = marketState.source || select?.value || "all";
    if (select) {
      select.replaceChildren();
      const all = document.createElement("option");
      all.value = "all";
      all.textContent = "All Sources";
      select.append(all);
      marketState.sources.forEach((source) => {
        if (!source.enabled && source.id !== previous) return;
        const option = document.createElement("option");
        option.value = source.id;
        option.textContent = source.name;
        select.append(option);
      });
      const valid = previous === "all" || marketState.sources.some((item) => item.id === previous);
      select.value = valid ? previous : "all";
      marketState.source = select.value;
    }
    renderSourceManager();
  } catch (error) {
    setSourceStatus(error.message || "Could not load sources.");
  }
}

function setSourceStatus(message) {
  const el = document.getElementById("market-sources-status");
  if (!el) return;
  el.hidden = !message;
  el.textContent = message || "";
}

function renderSourceManager() {
  const list = document.getElementById("market-sources-list");
  if (!list) return;
  list.replaceChildren();
  (marketState.sources || []).forEach((source) => {
    const row = document.createElement("div");
    row.className = "market-source-row";
    const title = document.createElement("strong");
    title.textContent = source.name;
    const url = document.createElement("span");
    url.className = "market-source-url";
    url.textContent = source.builtin ? "Built-in" : source.url || "";
    row.append(title, url);
    if (!source.builtin) {
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "btn btn-ghost btn-compact";
      toggle.textContent = source.enabled ? "Enabled" : "Disabled";
      toggle.addEventListener("click", (event) => {
        event.preventDefault();
        patchCustomSource(source.id, { enabled: !source.enabled });
      });
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "btn btn-danger btn-compact";
      remove.textContent = "Delete";
      remove.addEventListener("click", (event) => {
        event.preventDefault();
        deleteCustomSource(source.id);
      });
      row.append(toggle, remove);
    } else {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = "Always on";
      row.append(pill);
    }
    list.append(row);
  });
}

async function addCustomSource() {
  const name = document.getElementById("market-source-name")?.value.trim() || "";
  const url = document.getElementById("market-source-url")?.value.trim() || "";
  if (!name || !url) {
    setSourceStatus("Enter a name and an http:// or https:// JSON URL.");
    return;
  }
  try {
    const result = await api("/api/marketplace/sources", {
      method: "POST",
      body: JSON.stringify({ name, url }),
    });
    const nameInput = document.getElementById("market-source-name");
    const urlInput = document.getElementById("market-source-url");
    if (nameInput) nameInput.value = "";
    if (urlInput) urlInput.value = "";
    await loadSources();
    setSourceStatus(result.warning ? result.warning : "Source added.");
    searchMarketplace();
  } catch (error) {
    setSourceStatus(error.message || "Could not add that source.");
  }
}

async function patchCustomSource(id, body) {
  try {
    await api(`/api/marketplace/sources/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    });
    await loadSources();
    searchMarketplace();
  } catch (error) {
    setSourceStatus(error.message || "Could not update that source.");
  }
}

async function deleteCustomSource(id) {
  try {
    await api(`/api/marketplace/sources/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (marketState.source === id) marketState.source = "all";
    await loadSources();
    searchMarketplace();
  } catch (error) {
    setSourceStatus(error.message || "Could not delete that source.");
  }
}

export async function refreshMarketplace({ force = false } = {}) {
  bindMarketplace();
  await Promise.all([loadDestinations(), loadSources()]);
  if (force || !marketState.models.length) {
    await searchMarketplace({ silent: Boolean(marketState.models.length) });
  }
  beginDownloadPoll();
}
