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
  format: "gguf",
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
  /* v1.5.5: Download taps waiting for the server, keyed by source|repo|file. */
  starting: new Set(),
  lastSignature: "",
  /* v1.5.5: completed/failed job ids already announced (persisted, see ACK_KEY). */
  acked: null,
};

/* v1.5.5: the Marketplace view can be opened (e.g. reloading on #marketplace) before app.js
   calls initMarketplace(). Calls made that early used to throw "hooks.api is not a function",
   which showed up in the Download To / Save To folder pickers. They now wait for init. */
let resolveHooksReady = () => {};
const hooksReady = new Promise((resolve) => {
  resolveHooksReady = resolve;
});

async function api(path, options) {
  if (typeof hooks.api !== "function") await hooksReady;
  return hooks.api(path, options);
}

const ACK_KEY = "anvil-download-acks";
const MAX_ACKS = 200;

function ackedIds() {
  if (marketState.acked) return marketState.acked;
  let list = [];
  try {
    const raw = JSON.parse(localStorage.getItem(ACK_KEY) || "[]");
    if (Array.isArray(raw)) list = raw.map((item) => String(item || "")).filter(Boolean);
  } catch {
    list = [];
  }
  marketState.acked = new Set(list.slice(-MAX_ACKS));
  return marketState.acked;
}

function rememberAck(id) {
  const set = ackedIds();
  set.add(String(id));
  const list = [...set].slice(-MAX_ACKS);
  marketState.acked = new Set(list);
  try {
    localStorage.setItem(ACK_KEY, JSON.stringify(list));
  } catch {
    /* private mode / quota */
  }
}

export function isDownloadAcknowledged(job) {
  if (!job?.id) return true;
  return Boolean(job.acknowledged) || ackedIds().has(String(job.id));
}

function acknowledgeDownload(job) {
  if (!job?.id) return;
  rememberAck(job.id);
  api(`/api/marketplace/downloads/${encodeURIComponent(job.id)}/ack`, { method: "POST" }).catch(() => {
    /* localStorage still remembers it on this device */
  });
}

export function downloadKey(sourceId, repoId, filename) {
  const source = !sourceId || sourceId === "hf" || sourceId === "all" ? "huggingface" : String(sourceId);
  return `${source}|${String(repoId || "").toLowerCase()}|${filename || ""}`;
}

function jobKey(job) {
  return downloadKey(job?.source, job?.repo_id, job?.filename);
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

function currentFormat() {
  const checked = document.querySelector("#market-format input[name='market-format']:checked");
  const value = checked?.value || marketState.format || "gguf";
  return value === "safetensors" ? "safetensors" : "gguf";
}

/* v1.6.2: "LoRAs" file type is handled by lora_market.js (its own panel and API). */
export function isLoraMode() {
  return document.querySelector("#market-format input[name='market-format']:checked")?.value === "lora";
}

/* v1.6.2b: Image models tab with the Civitai source (Checkpoint search) reuses the LoRA results panel. */
export function isCivitaiImageMode() {
  const fmt = document.querySelector("#market-format input[name='market-format']:checked")?.value;
  return fmt === "safetensors" && document.getElementById("market-image-source")?.value === "civitai";
}

export function marketNsfwOn() {
  return document.getElementById("market-nsfw")?.checked === true;
}

function isSafetensorsMode() {
  return currentFormat() === "safetensors";
}

function isSafetensorsFile(file) {
  const name = String(file?.filename || file?.basename || "").toLowerCase();
  return name.endsWith(".safetensors") || name.endsWith(".sft") || file?.format === "safetensors";
}

function filesCacheKey(sourceId, repoId) {
  return `${sourceId || "huggingface"}::${repoId}::${currentFormat()}`;
}

function syncFormatUi() {
  const fmt = currentFormat();
  marketState.format = fmt;
  const lora = isLoraMode();
  const civImg = isCivitaiImageMode();
  const panelMode = lora || civImg;
  const imageSourceField = document.getElementById("market-image-source-field");
  if (imageSourceField) imageSourceField.hidden = fmt !== "safetensors" || lora;
  const loraSourceField = document.getElementById("market-lora-source-field");
  if (loraSourceField) loraSourceField.hidden = civImg;
  const loraDest = document.getElementById("market-lora-dest");
  if (loraDest) {
    loraDest.textContent = civImg
      ? "Downloads go to the folder chosen in Download to."
      : "Downloads go to the LoRA folder of Image Generation.";
  }
  const search = document.getElementById("market-search");
  if (search) {
    search.placeholder = civImg
      ? "Search Civitai image models (Pony, SDXL, Illustrious, Flux…)"
      : lora
      ? "Search LoRAs (style, character, Pony, SDXL…)"
      : fmt === "safetensors"
        ? "Search image models (LUSTIFY, Pony, Z-Image…)"
        : "Search GGUF models…";
  }
  const chips = document.getElementById("market-chips");
  if (chips) chips.hidden = fmt === "safetensors" || lora;
  const loraPanel = document.getElementById("market-lora-panel");
  if (loraPanel) loraPanel.hidden = !panelMode;
  ["market-grid", "market-status"].forEach((id) => {
    const node = document.getElementById(id);
    if (node) node.hidden = panelMode;
  });
  if (panelMode) {
    const more = document.getElementById("market-more");
    if (more) more.hidden = true;
  }
  const select = document.getElementById("market-source");
  if (select) {
    [...select.options].forEach((option) => {
      const hfOnly = option.value !== "huggingface" && option.value !== "hf";
      option.disabled = fmt === "safetensors" && hfOnly;
    });
    if (fmt === "safetensors" && marketState.source !== "huggingface" && marketState.source !== "hf") {
      marketState.source = "huggingface";
      select.value = "huggingface";
    }
  }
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

/* v1.5.5 (item 15): diffusion repos show their architecture and the companions they need,
   each marked present / missing in this host's models folders. */
export const DIFFUSION_REPO_RE = /stable[-_ ]?diffusion|(?:^|[^a-z0-9])sd[-_]?(?:v?1[-_.]?[45]|v?2[-_.]?[01]|xl|3(?:[-_.]5)?|turbo)(?:[^a-z0-9]|$)|sdxl|flux|qwen[-_]?image|hidream|chroma|wan2|z[-_]image|kontext/i;
const diffusionInfoCache = new Map();
let diffusionQueue = Promise.resolve();

export function looksLikeDiffusionRepo(model) {
  if (isSafetensorsMode()) return true;
  return DIFFUSION_REPO_RE.test(`${model?.repo_id || ""} ${model?.name || ""}`);
}

function primaryImageFilename(files) {
  const list = Array.isArray(files) ? files : [];
  const models = list.filter((file) => !["vae", "text_encoder", "lora"].includes(file.diffusion_role));
  const pool = models.length ? models : list;
  return [...pool].sort((a, b) => (Number(b.size_bytes) || 0) - (Number(a.size_bytes) || 0))[0]?.filename || "";
}

function paintDiffusionForCard(card, name) {
  const host = card?.querySelector(".market-diffusion");
  if (!host || !name) return;
  fetchDiffusionInfo(name)
    .then((info) => renderDiffusionInfo(host, info))
    .catch(() => {});
}

function fetchDiffusionInfo(name) {
  if (diffusionInfoCache.has(name)) return diffusionInfoCache.get(name);
  const promise = (diffusionQueue = diffusionQueue
    .catch(() => {})
    .then(() => api(`/api/models/diffusion/requirements?${new URLSearchParams({ name }).toString()}`)));
  diffusionInfoCache.set(name, promise);
  promise.catch(() => diffusionInfoCache.delete(name));
  return promise;
}

export function renderDiffusionInfo(host, info) {
  host.replaceChildren();
  if (!info?.is_diffusion) {
    host.hidden = true;
    return;
  }
  host.hidden = false;
  const pill = document.createElement("span");
  pill.className = "pill diffusion-pill";
  pill.textContent = "DIFFUSION";
  const arch = document.createElement("strong");
  arch.className = "sd-arch";
  arch.textContent = info.architecture && info.architecture !== "Unknown" ? info.architecture : "Unknown architecture";
  host.append(pill, " ", arch);
  const components = Array.isArray(info.components) ? info.components : [];
  const list = document.createElement("span");
  list.className = "sd-components-inline";
  if (!components.length) {
    list.textContent = "single file — no extra VAE or text encoder needed";
  }
  components.forEach((item) => {
    const chip = document.createElement("span");
    const state = item.present ? "present" : item.required ? "missing" : "optional";
    chip.className = `sd-component-chip is-${state}`;
    chip.dataset.component = item.id;
    chip.textContent = `${state === "present" ? "✓" : state === "missing" ? "✗" : "○"} ${item.label}`;
    chip.title = state === "present" ? `Already in your models folder: ${item.matches?.[0] || ""}` : state === "missing" ? `Also needed: ${item.label} (${item.flag})` : "Optional";
    list.append(chip);
  });
  host.append(list);
}

function renderCards() {
  const grid = document.getElementById("market-grid");
  if (!grid) return;
  // v1.5.5: keep open quant drawers open across a re-render (mobile search / filters).
  const reopen = new Set(
    [...grid.querySelectorAll(".market-files-drawer[open]")].map((drawer) => filesCacheKey(drawer.dataset.sourceId || "huggingface", drawer.dataset.repoId)),
  );
  grid.replaceChildren();
  const models = marketState.models;
  if (!models.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = isSafetensorsMode()
      ? "No image models (safetensors) matched that search."
      : "No GGUF models matched that search.";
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
    summary.textContent = isSafetensorsMode() ? "Choose file & Download" : "Choose Quant & Download";
    const body = document.createElement("div");
    body.className = "drawer-body market-files-body";
    const dest = document.createElement("div");
    dest.className = "market-quant-dest";
    dest.hidden = true;
    const list = document.createElement("div");
    list.className = "market-quant-list";
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = isSafetensorsMode()
      ? "Open to load available .safetensors files."
      : "Open to load available .gguf quants.";
    list.append(hint);
    body.append(dest, list);
    drawer.append(summary, body);
    drawer.addEventListener("toggle", async () => {
      if (!drawer.open) return;
      if (!writableDestinations().length) await loadDestinations();
      loadRepoFiles(drawer, model.repo_id, model.source_id || "huggingface");
    });

    card.append(header, meta);
    if (caps.childElementCount) card.append(caps);
    if (looksLikeDiffusionRepo(model)) {
      const sd = document.createElement("div");
      sd.className = "market-diffusion";
      sd.hidden = true;
      card.append(sd);
      fetchDiffusionInfo(model.repo_id || model.name || "")
        .then((info) => renderDiffusionInfo(sd, info))
        .catch(() => {});
    }
    card.append(link, drawer);
    grid.append(card);
    if (reopen.has(filesCacheKey(model.source_id || "huggingface", model.repo_id))) drawer.open = true;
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
  hint.textContent = isSafetensorsMode() ? "Loading image files…" : "Loading quants…";
  list.append(hint);
  try {
    const params = new URLSearchParams({ repo_id: repoId, source, format: currentFormat() });
    const data = await api(`/api/marketplace/files?${params.toString()}`);
    marketState.filesCache.set(cacheKey, data);
    renderFileList(drawer, repoId, data, source);
    const card = drawer.closest(".market-card");
    const imageName = primaryImageFilename(data.files || []);
    if (card && imageName) paintDiffusionForCard(card, imageName);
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
    hint.textContent = isSafetensorsMode()
      ? "No single-file .safetensors image weights were listed for this repo."
      : "No .gguf files were listed for this repo.";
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
      note.textContent = `Showing ${visible.length} of ${files.length} files fitting ${vramFilterLabel()} `;
    } else {
      note.textContent = `No files in this repo fit ${vramFilterLabel()} `;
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
    const partsLabel = file.parts_label || (file.part_count ? `${file.part_count} parts` : "");
    size.textContent = file.size_human || formatBytes(file.size_bytes);
    if (partsLabel) size.textContent = `${size.textContent} · ${partsLabel}`;
    if (file.is_split) {
      const parts = document.createElement("span");
      parts.className = "pill parts-badge";
      parts.textContent = partsLabel || "Split";
      parts.title = "This quant is split into several GGUF files. One download fetches every part.";
      info.append(name, size, parts);
    }
    const badge = badgeForFile(file, marketState.vram === "hardware" ? null : capGb);
    const fit = document.createElement("span");
    fit.className = `fit-badge is-${badge.kind}`;
    fit.textContent = badge.label;
    const radarHost = document.createElement("span");
    radarHost.className = "market-radar-slot";
    if (file.is_split) info.append(fit, radarHost);
    else info.append(name, size, fit, radarHost);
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
    button.className = "btn btn-accent-outline btn-compact market-download-btn";
    button.textContent = "Download";
    const fileSource = sourceId || data.source_id || "huggingface";
    button.dataset.downloadKey = downloadKey(fileSource, repoId, file.filename);
    button.addEventListener("click", (event) => {
      event.preventDefault();
      const localDest = row.closest(".market-files-drawer")?.querySelector("select[data-market-dest]")?.value;
      requestDownload(repoId, file.filename, fileSource, localDest);
    });
    const rowActions = document.createElement("div");
    rowActions.className = "market-quant-actions";
    if (file.diffusion_role === "lora" && file.download_url) {
      // v1.6.1 (LDP-107): LoRAs go to the Image Generation LoRA folder (Settings → Engines → LoRAs).
      const loraBtn = document.createElement("button");
      loraBtn.type = "button";
      loraBtn.className = "btn btn-accent-outline btn-compact";
      loraBtn.textContent = "Add to LoRAs";
      loraBtn.title = "Download into the LoRA folder of your image server";
      loraBtn.addEventListener("click", async (event) => {
        event.preventDefault();
        loraBtn.disabled = true;
        try {
          const started = await api("/api/loras/download", { method: "POST", body: JSON.stringify({ url: file.download_url }) });
          loraBtn.textContent = "Downloading…";
          trackDownloadJob(started?.download);
          hooks.showToast?.(`${file.basename} is downloading to your LoRAs. Progress shows above and in Image Generation → LoRAs.`, "info", "", { notify: false });
        } catch (error) {
          loraBtn.disabled = false;
          hooks.showToast?.(error.message || "LoRA download failed.", "error", "", { notify: false });
        }
      });
      const tag = document.createElement("span");
      tag.className = "pill";
      tag.textContent = "LoRA";
      info.append(tag);
      rowActions.append(loraBtn);
    } else if (isSafetensorsFile(file)) rowActions.append(button);
    else rowActions.append(check, button);
    row.append(info, rowActions);
    list.append(row);
  });
  syncDownloadButtons();
}

/* v1.5.5: every Download button reflects the file's state: Starting… while the server runs
   its pre-flight checks, then the live percentage while it downloads. Locked buttons cannot
   start a second copy (the server de-duplicates as well). */
function setDownloadButton(button, state, label) {
  button.disabled = state !== "idle";
  button.classList.toggle("is-busy", state !== "idle");
  button.setAttribute("aria-busy", state === "starting" ? "true" : "false");
  if (button.textContent !== label) button.textContent = label;
}

function syncDownloadButtons() {
  const active = new Map(activeDownloads().map((job) => [jobKey(job), job]));
  document.querySelectorAll("button[data-download-key]").forEach((button) => {
    const key = button.dataset.downloadKey;
    if (marketState.starting.has(key)) {
      setDownloadButton(button, "starting", "Starting…");
      return;
    }
    const job = active.get(key);
    if (job) {
      const pct = Math.floor(Number(job.percent) || 0);
      const partBit = job.is_split && job.current_part && job.part_count
        ? ` · ${job.current_part}/${job.part_count}`
        : "";
      setDownloadButton(button, "downloading", job.status === "finalising" ? "Finishing…" : `Downloading ${pct}%${partBit}`);
      return;
    }
    setDownloadButton(button, "idle", "Download");
  });
}

async function requestDownload(repoId, filename, sourceId, destPath) {
  const key = downloadKey(sourceId, repoId, filename);
  if (marketState.starting.has(key)) return;
  if (activeDownloads().some((job) => jobKey(job) === key)) {
    hooks.showToast?.(`${filename.split("/").pop()} is already downloading.`, "info", "", { notify: false });
    return;
  }
  marketState.starting.add(key);
  syncDownloadButtons();
  try {
    await startDownload(repoId, filename, sourceId, destPath);
  } finally {
    marketState.starting.delete(key);
    syncDownloadButtons();
  }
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
  if (wrap) wrap.hidden = !marketState.hasMore || isLoraMode() || isCivitaiImageMode();
}

function searchErrorMessage(error) {
  const detail = error?.data?.detail;
  if (detail && typeof detail === "object" && detail.message) return detail.message;
  return error?.message || "Could not reach the marketplace.";
}

async function searchMarketplace({ silent = false, append = false, typing = false } = {}) {
  if (isLoraMode() || isCivitaiImageMode()) {
    window.dispatchEvent(new CustomEvent("anvil:lora-search", { detail: { typing } }));
    return;
  }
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
  const format = currentFormat();
  marketState.format = format;
  const params = new URLSearchParams({
    q,
    sort,
    limit: String(marketState.pageSize),
    offset: String(offset),
    source,
    format,
  });
  if (category && category !== "all") params.set("category", category);
  if (marketNsfwOn()) params.set("nsfw", "true");
  if (marketState.vram === "hardware") params.set("fit_hardware", "true");
  else if (activeVramGb() != null) params.set("max_vram_gb", String(activeVramGb()));
  const signature = params.toString();
  // v1.5.5: typing on mobile fires input events without a real change (IME, autocorrect);
  // skip a search identical to the last one instead of re-rendering every card.
  if (typing && !append && signature === marketState.lastSignature) return;
  const gen = (marketState.searchGen += 1);
  if (!silent) setStatus(append ? "Loading more models…" : "Searching models…");
  marketState.inflight += 1;
  const grid = document.getElementById("market-grid");
  grid?.classList.add("is-loading");
  grid?.setAttribute("aria-busy", "true");
  try {
    const data = await api(`/api/marketplace/search?${signature}`);
    if (gen !== marketState.searchGen) return;
    if (!append) marketState.lastSignature = signature;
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
    const kind = format === "safetensors" ? "image model" : "GGUF";
    setStatus(
      marketState.models.length
        ? `Showing ${marketState.models.length}${total > marketState.models.length ? ` of ${total}` : ""} ${kind} repo${marketState.models.length === 1 ? "" : "s"} · ${label}${cached}.${warn}`
        : format === "safetensors"
          ? `No image models (safetensors) matched that search.${warn}`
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
    if (gen === marketState.searchGen) {
      grid?.classList.remove("is-loading");
      grid?.setAttribute("aria-busy", "false");
    }
  }
}

const SEARCH_DEBOUNCE_MS = 400;

function scheduleSearch() {
  window.clearTimeout(marketState.searchTimer);
  marketState.searchTimer = window.setTimeout(() => searchMarketplace({ typing: true }), SEARCH_DEBOUNCE_MS);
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

async function startDownload(repoId, filename, sourceId, destPath, { override = false, overrideScanError = false } = {}) {
  const dest = destPath || marketState.dest || document.getElementById("market-dest")?.value;
  if (!dest) {
    if (!writableDestinations().length) await loadDestinations();
    hooks.showToast?.("Choose a writable destination folder first.", "error");
    return;
  }
  const radarPending = !String(filename || "").toLowerCase().endsWith(".safetensors") && !String(filename || "").toLowerCase().endsWith(".sft");
  setStatus(`Starting ${filename.split("/").pop()}…${radarPending ? " (GGUF-Radar check)" : ""}`);
  try {
    const result = await api("/api/marketplace/downloads", {
      method: "POST",
      body: JSON.stringify({
        repo_id: repoId,
        filename,
        target_folder: dest,
        source: sourceId || "huggingface",
        override_malicious: Boolean(override),
        override_scan_error: Boolean(overrideScanError),
      }),
    });
    if (result?.download) {
      upsertDownload(result.download);
      renderDownloads();
      emitDownloadsChange();
      beginDownloadPoll();
    }
    setStatus("");
    if (result?.deduplicated) {
      hooks.showToast?.(`${filename.split("/").pop()} is already downloading.`, "info", "", { notify: false });
      return;
    }
    const verdict = result?.download?.radar?.verdict;
    const note = verdict ? ` GGUF-Radar: ${verdict}.` : "";
    const kind = verdict === "WARNING" || verdict === "MALICIOUS" ? "warning" : "info";
    hooks.showToast?.(`Downloading ${filename.split("/").pop()}…${note}`, kind, verdict === "WARNING" ? radarSummaryText(result.download.radar) : "", { notify: false });
  } catch (error) {
    setStatus("");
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
    if (error?.status === 409 && detail && detail.code === "radar_scan_error") {
      const message = `${detail.message}\n\n${detail.radar?.error || "The scan did not finish."}\n\nDownload anyway?`;
      if (window.confirm(message)) {
        await startDownload(repoId, filename, sourceId, destPath, { override, overrideScanError: true });
      } else {
        hooks.showToast?.(`Blocked ${filename.split("/").pop()} — GGUF-Radar scan failed.`, "error");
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
  return marketState.downloads.filter((item) => item.status === "downloading" || item.status === "finalising" || item.status === "paused");
}

function downloadStatsText(job) {
  const total = job.total_bytes ? formatBytes(job.total_bytes) : "unknown size";
  if (job.status === "paused") return `Paused · ${formatBytes(job.downloaded_bytes)} / ${job.total_bytes ? formatBytes(job.total_bytes) : "size unknown"}`;
  if (job.status === "finalising") return `${job.message || "Finishing… (verifying and moving into place)"} · ${total}`; // v1.5.9a
  const speed = job.status === "downloading" ? ` · ${formatSpeed(job.avg_bps || job.speed_bps)}${formatEta(job.eta_seconds)}` : "";
  const conns = job.status === "downloading" && Number(job.connections) > 1 ? ` · ${job.connections} connections` : "";
  const part = job.is_split && job.current_part && job.part_count ? ` · part ${job.current_part} of ${job.part_count}` : "";
  return `${formatBytes(job.downloaded_bytes)} / ${total}${part}${speed}${conns}`;
}

function buildDownloadRow(job) {
  const row = document.createElement("div");
  row.className = "market-download-row";
  row.dataset.jobId = job.id;
  const meta = document.createElement("div");
  meta.className = "market-download-meta";
  const title = document.createElement("strong");
  title.textContent = job.basename || job.filename;
  const stats = document.createElement("span");
  stats.className = "market-download-stats";
  const radarSlot = document.createElement("span");
  radarSlot.className = "market-download-radar";
  const pause = document.createElement("button");
  pause.type = "button";
  pause.className = "btn btn-ghost btn-compact market-download-pause";
  pause.textContent = "Pause";
  pause.addEventListener("click", (event) => {
    event.preventDefault();
    toggleDownloadPause(row.dataset.jobId, pause);
  });
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "btn btn-ghost btn-compact market-download-cancel";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", (event) => {
    event.preventDefault();
    if (cancel.disabled) return;
    cancel.disabled = true;
    cancel.textContent = "Cancelling…";
    cancelDownload(row.dataset.jobId).finally(() => {
      cancel.disabled = false;
      cancel.textContent = "Cancel";
    });
  });
  meta.append(title, stats, radarSlot, pause, cancel);
  const track = document.createElement("div");
  track.className = "progress-track";
  const bar = document.createElement("div");
  bar.className = "progress-bar";
  track.append(bar);
  const hint = document.createElement("p");
  hint.className = "hint market-download-error";
  hint.hidden = true;
  row.append(meta, track, hint);
  return row;
}

function updateDownloadRow(row, job) {
  const stats = row.querySelector(".market-download-stats");
  if (stats) stats.textContent = downloadStatsText(job);
  const radarSlot = row.querySelector(".market-download-radar");
  const verdict = job.radar?.verdict || "";
  if (radarSlot && radarSlot.dataset.verdict !== verdict) {
    radarSlot.dataset.verdict = verdict;
    radarSlot.replaceChildren(...(verdict ? [radarVerdictBadge(job.radar)] : []));
  }
  const percent = Math.max(0, Math.min(100, Number(job.percent) || 0));
  const bar = row.querySelector(".progress-bar");
  if (bar) bar.style.setProperty("--progress", `${percent}%`);
  const track = row.querySelector(".progress-track");
  if (track) {
    const eta = formatEta(job.status === "downloading" ? job.eta_seconds : null).replace(/^ · /, "");
    track.dataset.eta = eta;
    track.title = `${Number(job.percent || 0).toFixed(1)}%${eta ? ` · ${eta}` : ""}`;
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(Math.round(percent)));
  }
  const pauseBtn = row.querySelector(".market-download-pause");
  if (pauseBtn) {
    const paused = job.status === "paused";
    pauseBtn.hidden = !paused && job.status !== "downloading" && job.status !== "starting";
    pauseBtn.textContent = paused ? "Resume" : "Pause";
  }
  const hint = row.querySelector(".market-download-error");
  if (hint) {
    hint.hidden = !job.error && job.status !== "paused" && !job.message;
    hint.textContent = job.error || (job.status === "paused" ? "Paused" : (job.message || ""));
  }
}

function renderDownloads() {
  const card = document.getElementById("market-downloads");
  const list = document.getElementById("market-downloads-list");
  const kicker = document.getElementById("market-downloads-kicker");
  syncDownloadButtons();
  if (!card || !list) return;
  const active = activeDownloads().slice(0, 8);
  // Only running downloads stay in the strip; finished ones move to the Notifications bell.
  card.hidden = active.length === 0;
  if (kicker) kicker.textContent = `${active.length} in progress`;
  // v1.5.5: rows are updated in place (keyed by job id) instead of rebuilt every poll, so a
  // tap on Cancel is never lost because the button was replaced mid-tap.
  const keep = new Set(active.map((job) => job.id));
  [...list.children].forEach((child) => {
    if (!keep.has(child.dataset?.jobId)) child.remove();
  });
  active.forEach((job, index) => {
    let row = [...list.children].find((child) => child.dataset.jobId === job.id);
    if (!row) row = buildDownloadRow(job);
    updateDownloadRow(row, job);
    if (list.children[index] !== row) list.insertBefore(row, list.children[index] || null);
  });
}

async function toggleDownloadPause(id, button) {
  const job = marketState.downloads.find((item) => item.id === id);
  const resume = job?.status === "paused";
  try {
    const result = await api(`/api/marketplace/downloads/${encodeURIComponent(id)}/${resume ? "resume" : "pause"}`, { method: "POST" });
    if (result?.download) upsertDownload(result.download);
    renderDownloads();
    emitDownloadsChange();
  } catch (error) {
    hooks.showToast?.(error.message || "Could not change that download.", "error");
  }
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
  if (!job || job.status !== "completed") return;
  // v1.5.5: announce each finished download once — the job id is acknowledged on the server
  // (shared by every device) and in localStorage, so reloads never bring the notice back.
  if (marketState.seenCompleted.has(job.id) || isDownloadAcknowledged(job)) {
    marketState.seenCompleted.add(job.id);
    return;
  }
  marketState.seenCompleted.add(job.id);
  acknowledgeDownload(job);
  const visible = hooks.isMarketplaceVisible ? hooks.isMarketplaceVisible() : true;
  const name = job.basename || String(job.filename || "").split("/").pop();
  if (visible) hooks.showToast?.("Download finished", "success", name, { notify: true });
  else hooks.notify?.("Download finished", "success", name);
  try {
    await hooks.refreshLibrary?.({ scan: true });
  } catch {
    try {
      await hooks.refreshLibrary?.();
    } catch {
      /* library refresh is best-effort */
    }
  }
}

function handleFailed(job) {
  if (!job || job.status !== "error") return;
  const seen = `err-${job.id}`;
  if (marketState.seenCompleted.has(seen) || isDownloadAcknowledged(job)) {
    marketState.seenCompleted.add(seen);
    return;
  }
  marketState.seenCompleted.add(seen);
  acknowledgeDownload(job);
  hooks.showToast?.(job.error || "Download failed.", "error");
}

let pulling = false;

async function pullDownloads() {
  if (pulling) return;
  pulling = true;
  try {
    const data = await api("/api/marketplace/downloads");
    const jobs = data.downloads || [];
    marketState.downloads = jobs;
    renderDownloads();
    emitDownloadsChange();
    for (const job of jobs) {
      if (job.status === "completed") await handleCompleted(job);
      if (job.status === "error") handleFailed(job);
    }
    syncDownloadPoll();
  } catch {
    /* polling is best-effort */
  } finally {
    pulling = false;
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

/* v1.6.2b: LoRA / Civitai downloads are marketplace jobs; show a freshly started one straight away. */
export function trackDownloadJob(job) {
  if (!job?.id) return;
  upsertDownload(job);
  renderDownloads();
  emitDownloadsChange();
  beginDownloadPoll();
}

export { beginDownloadPoll, pullDownloads };

function bindMarketplace() {
  if (marketState.bound) return;
  marketState.bound = true;
  const form = document.getElementById("market-search-form");
  form?.addEventListener("submit", (event) => {
    event.preventDefault();
    window.clearTimeout(marketState.searchTimer);
    marketState.q = document.getElementById("market-search")?.value.trim() || "";
    // Close the on-screen keyboard on mobile so the results are visible.
    document.getElementById("market-search")?.blur();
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
  document.getElementById("market-image-source")?.addEventListener("change", (event) => {
    window.clearTimeout(marketState.searchTimer);
    try { localStorage.setItem("anvil-market-image-source", event.target.value); } catch { /* ignore */ }
    syncFormatUi();
    searchMarketplace();
  });
  document.getElementById("market-format")?.addEventListener("change", () => {
    window.clearTimeout(marketState.searchTimer);
    if (isSafetensorsMode()) {
      marketState.category = "all";
      document.querySelectorAll("[data-market-category]").forEach((item) => {
        const active = (item.dataset.marketCategory || "all") === "all";
        item.classList.toggle("is-active", active);
        item.setAttribute("aria-pressed", active ? "true" : "false");
      });
    }
    syncFormatUi();
    searchMarketplace();
  });
  const nsfw = document.getElementById("market-nsfw");
  if (nsfw) {
    nsfw.checked = localStorage.getItem("anvil-market-nsfw") === "1"; // default: hidden
    nsfw.addEventListener("change", () => {
      localStorage.setItem("anvil-market-nsfw", nsfw.checked ? "1" : "0");
      marketState.lastSignature = "";
      searchMarketplace();
    });
  }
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
  const imageSource = document.getElementById("market-image-source");
  if (imageSource) {
    try { imageSource.value = localStorage.getItem("anvil-market-image-source") === "civitai" ? "civitai" : "huggingface"; } catch { /* ignore */ }
  }
  bindMarketplace();
  syncFormatUi();
  if (typeof hooks.api === "function") resolveHooksReady();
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
    syncFormatUi();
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
