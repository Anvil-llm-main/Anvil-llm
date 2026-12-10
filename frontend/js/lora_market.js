/* Anvil-LLM v1.6.2 — Marketplace "LoRAs" search (Hugging Face / Civitai) and the download proxy
   picker (Image Generation → LoRAs → Civitai key and download proxy).
   v1.6.2b: the same panel also lists Civitai image models (Checkpoint) on the Image models tab.
   Results download through POST /api/loras/download as marketplace jobs (progress bar, Cancel).
   Pictures are same-origin thumbnails (/api/loras/preview) because of the page CSP.
   No inline scripts or styles (CSP). */

import { isCivitaiImageMode, isLoraMode, marketNsfwOn, trackDownloadJob } from "./marketplace.js";

let ctx = { api: async () => null, toast: () => {} };
let searchGen = 0;
let proxyState = null;
const COUNTRY_KEY = "anvil-proxy-country";
const LORA_SOURCE_KEY = "anvil-market-lora-source";
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  children.flat().forEach((child) => { if (child != null && child !== false) node.append(child instanceof Node ? child : String(child)); });
  return node;
}

function count(n) {
  const v = Number(n) || 0;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
  return String(v);
}

function sizeText(bytes) {
  const n = Number(bytes) || 0;
  if (!n) return "";
  return n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1024 ** 2))} MB`;
}

function showNote(text) {
  const node = $("market-lora-note");
  if (!node) return;
  node.textContent = text || "";
  node.hidden = !text;
}

/* ------------------------------------------------------------------ LoRA / image model search */
function loraCard(item, checkpoint) {
  const btn = el("button", { type: "button", class: "btn btn-accent-outline btn-compact", text: checkpoint ? "Download to image models" : "Download to LoRAs" });
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      const body = { url: item.download_url, kind: checkpoint ? "checkpoint" : "lora" };
      if (checkpoint) body.target_folder = $("market-dest")?.value || "";
      const started = await ctx.api("/api/loras/download", { method: "POST", body: JSON.stringify(body) });
      btn.textContent = "Downloading…";
      trackDownloadJob(started?.download);
      if (started?.note) showNote(started.note);
      ctx.toast(started?.note || `Downloading ${item.title}. Progress shows at the top of the Marketplace${checkpoint ? "" : " and in Image Generation → LoRAs"}.`, "info");
    } catch (err) {
      btn.disabled = false;
      ctx.toast(err.message, "error");
    }
  });
  const meta = [item.base_model, sizeText(item.size_bytes), `${count(item.downloads)} downloads`].filter(Boolean).join(" · ");
  const picture = item.preview ? el("img", { class: "market-lora-thumb", src: item.preview, alt: "", loading: "lazy", width: "96", height: "96" }) : null;
  picture?.addEventListener("error", () => picture.remove());
  return el("article", { class: "market-card market-lora-card" },
    picture,
    el("div", { class: "market-lora-body" },
      el("strong", { class: "market-lora-title", text: item.title }),
      el("small", { class: "hint", text: meta }),
      item.nsfw ? el("span", { class: "pill market-nsfw-pill", text: "NSFW" }) : null,
      (item.trained_words || []).length ? el("small", { class: "hint", text: `Trigger: ${item.trained_words.join(", ")}` }) : null,
      el("div", { class: "btn-row" }, btn, el("a", { class: "btn btn-ghost btn-compact", href: item.page_url, target: "_blank", rel: "noopener noreferrer", text: "Open page" }))));
}

async function searchLoras() {
  const checkpoint = isCivitaiImageMode();
  if (!isLoraMode() && !checkpoint) return;
  const status = $("market-lora-status");
  const grid = $("market-lora-grid");
  const source = checkpoint ? "civitai" : ($("market-lora-source")?.value || "huggingface");
  const q = $("market-search")?.value.trim() || "";
  const params = new URLSearchParams({ q, source, limit: "24", type: checkpoint ? "checkpoint" : "lora" });
  const nsfw = marketNsfwOn();
  if (nsfw) params.set("nsfw", "true");
  const gen = (searchGen += 1);
  const what = checkpoint ? "image model" : "LoRA";
  const site = source === "civitai" ? (nsfw ? "civitai.red" : "Civitai") : "Hugging Face";
  if (status) status.textContent = `Searching ${site}…`;
  showNote("");
  try {
    const data = await ctx.api(`/api/loras/search?${params}`);
    if (gen !== searchGen) return;
    const rows = data.results || [];
    grid?.replaceChildren(...rows.map((item) => loraCard(item, checkpoint)));
    showNote(data.note || "");
    if (status) status.textContent = rows.length ? `${rows.length} ${what}${rows.length === 1 ? "" : "s"}${nsfw ? "" : " (NSFW hidden)"}.` : `No ${what}s matched that search.`;
  } catch (err) {
    if (gen !== searchGen) return;
    grid?.replaceChildren();
    if (status) status.textContent = err.message || "LoRA search failed.";
  }
}

/* ------------------------------------------------------------------ proxy picker */
function renderProxy(state) {
  proxyState = state || proxyState || {};
  const select = $("lora-proxy-select");
  const status = $("lora-proxy-status");
  const custom = $("lora-proxy-custom");
  if (!select) return;
  if (select.matches(":focus")) return;
  const found = proxyState.found || [];
  const current = proxyState.set ? (proxyState.listed || "__custom") : "";
  const failed = proxyState.failed;
  const options = [el("option", { value: "", text: "No proxy" })];
  found.forEach((p) => {
    const bad = failed && p.url === proxyState.listed;
    options.push(el("option", { value: p.url, text: `${p.url.replace(/^socks5h:/, "socks5:")} · ${p.ms} ms${p.country ? ` · ${p.country}` : ""}${bad ? " · failed" : ""}` }));
  });
  options.push(el("option", { value: "__custom", text: proxyState.set && !proxyState.listed ? `Custom (saved ${proxyState.scheme} proxy)` : "Custom…" }));
  select.replaceChildren(...options);
  select.value = current;
  select.classList.toggle("is-failed", Boolean(failed && proxyState.set));
  if (custom) custom.hidden = select.value !== "__custom";
  if (status) {
    if (failed && proxyState.set) {
      const when = failed.at ? new Date(failed.at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
      status.textContent = `⚠ This proxy failed during a download${when ? ` at ${when}` : ""}. Pick another one, or find new ones.`;
    } else if (!status.dataset.busy) {
      status.textContent = found.length ? `${found.length} working proxies found, fastest first.` : "";
    }
  }
}

async function loadProxy() {
  try { renderProxy(await ctx.api("/api/loras/proxies")); } catch { /* ignore */ }
}

async function chooseProxy(value) {
  const custom = $("lora-proxy-custom");
  if (value === "__custom") {
    if (custom) custom.hidden = false;
    $("lora-proxy")?.focus();
    return;
  }
  if (custom) custom.hidden = true;
  try {
    await ctx.api("/api/loras/settings", { method: "PUT", body: JSON.stringify({ proxy_url: value }) });
    ctx.toast(value ? "Download proxy selected." : "Download proxy turned off.", "success");
  } catch (err) { ctx.toast(err.message, "error"); }
  loadProxy();
}

async function findProxies() {
  const btn = $("lora-proxy-find");
  const status = $("lora-proxy-status");
  const country = $("lora-proxy-country")?.value || "US";
  localStorage.setItem(COUNTRY_KEY, country);
  if (btn) btn.disabled = true;
  if (status) { status.dataset.busy = "1"; status.textContent = `Testing free ${country} proxies against Civitai (up to a minute)…`; }
  try {
    const res = await ctx.api("/api/loras/proxies/find", { method: "POST", body: JSON.stringify({ country }) });
    if (status) delete status.dataset.busy;
    renderProxy(res.state);
    if (status) status.textContent = res.working ? `${res.working} of ${res.tested} proxies work, fastest first. Pick one above.` : `None of the ${res.tested} ${country} proxies reached Civitai. Try another country.`;
  } catch (err) {
    if (status) { delete status.dataset.busy; status.textContent = err.message || "Could not find proxies."; }
  } finally {
    if (btn) btn.disabled = false;
  }
}

export function initLoraMarket(nextCtx) {
  ctx = { ...ctx, ...(nextCtx || {}) };
  window.addEventListener("anvil:lora-search", searchLoras);
  const src = $("market-lora-source");
  if (src) {
    src.value = localStorage.getItem(LORA_SOURCE_KEY) || "huggingface";
    src.addEventListener("change", () => { localStorage.setItem(LORA_SOURCE_KEY, src.value); searchLoras(); });
  }
  const country = $("lora-proxy-country");
  if (country) country.value = localStorage.getItem(COUNTRY_KEY) || "US";
  $("lora-proxy-select")?.addEventListener("change", (event) => chooseProxy(event.target.value));
  $("lora-proxy-find")?.addEventListener("click", findProxies);
  // The settings Save / Clear buttons in loras.js change the proxy too: refresh the picker after them.
  ["lora-settings-save", "lora-proxy-clear"].forEach((id) => $(id)?.addEventListener("click", () => setTimeout(loadProxy, 600)));
  document.querySelector("#lora-box .lora-settings")?.addEventListener("toggle", (event) => { if (event.target.open) loadProxy(); });
  loadProxy();
}
