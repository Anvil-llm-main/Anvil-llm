/* Anvil-LLM v1.6.1 (LDP-107) — LoRA picker for Image Generation (Settings → Engines).
   Up to 6 active LoRAs, each with an on/off switch and its own strength slider (default = the
   LoRA's recommended strength), an editable info card (base model, trigger words, recommended
   strength), base-model mismatch warnings, CLIP skip, chunked .safetensors upload with progress,
   and Civitai / Hugging Face link downloads. Secrets (Civitai key, proxy) are write-only.
   No inline scripts or styles (CSP). */

import { trackDownloadJob } from "./marketplace.js";

const STORE_KEY = "anvil-lora-picks"; // { name: { on: bool, w: number } }
const MAX_ACTIVE_DEFAULT = 6;
const FAMILY_OPTIONS = [
  ["unknown", "Unknown"], ["sd15", "SD 1.5"], ["sd2", "SD 2.x"], ["sdxl", "SDXL"], ["pony", "Pony (SDXL)"],
  ["illustrious", "Illustrious (SDXL)"], ["flux", "FLUX"], ["sd3", "SD3"], ["qwen", "Qwen-Image"], ["zimage", "Z-Image"],
];

let ctx = { api: async () => null, toast: () => {} };
let data = { loras: [], max_active: MAX_ACTIVE_DEFAULT, strength_hint: 2.0 };
let picks = loadPicks();
let upload = null; // { id, cancel }
let jobTimer = 0;
let bound = false;

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value == null ? "" : value)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function loadPicks() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
    return raw && typeof raw === "object" ? raw : {};
  } catch {
    return {};
  }
}

function savePicks() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(picks)); } catch { /* private mode */ }
}

function fmtBytes(n) {
  const v = Number(n) || 0;
  if (v >= 1024 ** 3) return `${(v / 1024 ** 3).toFixed(2)} GB`;
  if (v >= 1024 ** 2) return `${(v / 1024 ** 2).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(v / 1024))} KB`;
}

/* ------------------------------------------------------------------ public API for media.js */
export function activeLoras() {
  const names = new Set((data.loras || []).map((l) => l.name));
  return Object.entries(picks)
    .filter(([name, p]) => p?.on && names.has(name))
    .slice(0, data.max_active || MAX_ACTIVE_DEFAULT)
    .map(([name, p]) => ({ name, weight: Number(p.w ?? 1) }));
}

export function loraClipSkip() {
  const v = Number($("lora-clip-skip")?.value || 0);
  return Number.isFinite(v) && v > 0 ? v : 0;
}

/* ------------------------------------------------------------------ rendering */
function pickFor(lora) {
  if (!picks[lora.name]) picks[lora.name] = { on: false, w: Number(lora.info?.recommended_strength ?? 1) };
  return picks[lora.name];
}

/* v1.6.2d: the LoRA card shows up to 6 trigger words; "+N more" carries the full list as a tooltip. */
const TRIGGER_PREVIEW = 6;
function triggerSummary(words) {
  const list = (words || []).map((w) => String(w)).filter(Boolean);
  return { shown: list.slice(0, TRIGGER_PREVIEW).join(", "), more: Math.max(0, list.length - TRIGGER_PREVIEW) };
}

function loraRow(lora) {
  const p = pickFor(lora);
  const info = lora.info || {};
  const triggers = (info.trigger_words || []).join(", ");
  const summary = triggerSummary(info.trigger_words);
  return `<div class="lora-item${p.on ? " is-on" : ""}" data-lora="${esc(lora.name)}">
    <div class="lora-item-head">
      <input type="checkbox" class="switch-input" role="switch" data-lora-act="toggle" aria-label="Use ${esc(lora.name)}" ${p.on ? "checked" : ""}>
      <strong class="lora-name" title="${esc(lora.file)}">${esc(info.title || lora.name)}</strong>
      <span class="badge lora-base">${esc(info.base_model_label || "Unknown")}</span>
      <span class="hint">${esc(fmtBytes(lora.size_bytes))}</span>
      <span class="lora-item-actions">
        <button type="button" class="btn btn-ghost btn-compact" data-lora-act="info" aria-expanded="false">Info</button>
        <button type="button" class="btn btn-ghost btn-compact" data-lora-act="delete" aria-label="Delete ${esc(lora.name)}">✕</button>
      </span>
    </div>
    <label class="lora-strength">
      <span class="hint">Strength</span>
      <input type="range" min="-1" max="2" step="0.05" value="${esc(p.w)}" data-lora-act="weight" aria-label="${esc(lora.name)} strength">
      <output>${esc(Number(p.w).toFixed(2))}</output>
    </label>
    ${lora.mismatch ? `<p class="hint lora-mismatch">⚠ ${esc(lora.mismatch)}</p>` : ""}
    ${triggers ? `<p class="hint lora-triggers">Trigger words: <code>${esc(summary.shown)}</code>${summary.more ? ` <span class="lora-triggers-more" title="${esc(triggers)}">+${summary.more} more</span>` : ""} <button type="button" class="btn btn-ghost btn-compact" data-lora-act="add-triggers">Add to prompt</button></p>` : ""}
    <form class="lora-info-form" data-lora-form hidden>
      <label class="field"><span>Base model</span><select name="base_model">${FAMILY_OPTIONS.map(([v, l]) => `<option value="${v}"${v === info.base_model ? " selected" : ""}>${l}</option>`).join("")}</select></label>
      <label class="field"><span>Recommended strength</span><input type="number" name="recommended_strength" min="-2" max="3" step="0.05" value="${esc(info.recommended_strength ?? 1)}"></label>
      <label class="field field-full"><span>Trigger words (comma separated)</span><input type="text" name="trigger_words" maxlength="6000" value="${esc(triggers)}"></label>
      <label class="field field-full"><span>Notes</span><input type="text" name="notes" maxlength="1000" value="${esc(info.notes || "")}"></label>
      ${info.source_url ? `<p class="hint field-full">Source: ${esc(info.source_url)}</p>` : ""}
      <div class="btn-row field-full"><button type="submit" class="btn btn-accent-outline btn-compact">Save info</button></div>
    </form>
  </div>`;
}

function render() {
  const list = $("lora-list");
  if (!list) return;
  const status = $("lora-status");
  const loras = data.loras || [];
  if (status) {
    const where = data.server_name ? ` for ${data.server_name}` : "";
    status.textContent = data.dir
      ? `${loras.length} LoRA${loras.length === 1 ? "" : "s"} in ${data.dir}${where}${data.model_family && data.model_family !== "unknown" ? ` · model: ${data.model_family_label}` : ""}.`
      : "LoRAs";
  }
  const pony = $("lora-pony-hint");
  if (pony) pony.hidden = !data.pony_hint;
  list.innerHTML = loras.length ? loras.map(loraRow).join("") : '<p class="hint">No LoRAs yet. Drop a .safetensors file below or paste a link.</p>';
  updateTotals();
  savePicks();
  const key = $("lora-civitai-key");
  if (key) key.placeholder = data.civitai_key_set ? "Saved (hidden). Type to replace." : "Not set";
  const proxy = $("lora-proxy");
  if (proxy) proxy.placeholder = data.proxy?.set ? `Saved ${data.proxy.scheme} proxy (hidden). Type to replace.` : "Not set (e.g. socks5://user:pass@host:1080)";
}

function updateTotals() {
  const active = activeLoras();
  const max = data.max_active || MAX_ACTIVE_DEFAULT;
  const pill = $("lora-active-pill");
  if (pill) pill.textContent = `${active.length} on`;
  document.querySelectorAll("#lora-list .lora-item").forEach((row) => {
    const box = row.querySelector("[data-lora-act=toggle]");
    if (box && !box.checked) box.disabled = active.length >= max;
  });
  const hint = $("lora-strength-hint");
  if (hint) {
    const total = active.reduce((sum, l) => sum + Math.abs(Number(l.weight) || 0), 0);
    const msgs = [];
    if (total > (data.strength_hint || 2)) msgs.push(`Combined strength is ${total.toFixed(2)}. Above about 2.0 pictures often get distorted; try lowering some sliders.`);
    if (active.length >= max) msgs.push(`${max} LoRAs is the most that can be on at once.`);
    hint.hidden = !msgs.length;
    hint.textContent = msgs.join(" ");
  }
}

export async function refreshLoras() {
  try {
    data = await ctx.api("/api/loras");
    render();
  } catch (err) {
    const status = $("lora-status");
    if (status) status.textContent = `Could not load LoRAs: ${err.message}`;
  }
}

/* ------------------------------------------------------------------ actions */
function addToPrompt(words) {
  const box = $("image-test-prompt");
  if (!box || !words.length) return;
  const current = box.value.trim();
  const missing = words.filter((w) => !current.toLowerCase().includes(w.toLowerCase()));
  if (!missing.length) return ctx.toast("Those trigger words are already in the prompt.");
  box.value = current ? `${current}, ${missing.join(", ")}` : missing.join(", ");
  box.dispatchEvent(new Event("input", { bubbles: true }));
}

async function onListClick(event) {
  const btn = event.target.closest("[data-lora-act]");
  const row = event.target.closest("[data-lora]");
  if (!btn || !row || btn.matches("input")) return;
  const lora = (data.loras || []).find((l) => l.name === row.dataset.lora);
  if (!lora) return;
  const act = btn.dataset.loraAct;
  if (act === "info") {
    const form = row.querySelector("[data-lora-form]");
    form.hidden = !form.hidden;
    btn.setAttribute("aria-expanded", String(!form.hidden));
  } else if (act === "add-triggers") {
    addToPrompt(lora.info?.trigger_words || []);
  } else if (act === "delete") {
    if (!window.confirm(`Delete the LoRA file ${lora.file}? This can't be undone.`)) return;
    try {
      await ctx.api(`/api/loras/${encodeURIComponent(lora.name)}`, { method: "DELETE" });
      delete picks[lora.name];
      ctx.toast(`${lora.name} deleted.`, "success");
      refreshLoras();
    } catch (err) { ctx.toast(err.message, "error"); }
  }
}

function onListInput(event) {
  const row = event.target.closest("[data-lora]");
  if (!row) return;
  const name = row.dataset.lora;
  const lora = (data.loras || []).find((l) => l.name === name);
  if (!lora) return;
  const p = pickFor(lora);
  const act = event.target.dataset.loraAct;
  if (act === "weight") {
    p.w = Number(event.target.value);
    const out = row.querySelector(".lora-strength output");
    if (out) out.textContent = p.w.toFixed(2);
  } else if (act === "toggle") {
    if (event.target.checked && activeLoras().length >= (data.max_active || MAX_ACTIVE_DEFAULT)) {
      event.target.checked = false;
      return ctx.toast(`Only ${data.max_active || MAX_ACTIVE_DEFAULT} LoRAs can be on at once.`, "error");
    }
    p.on = event.target.checked;
    row.classList.toggle("is-on", p.on);
    if (p.on && (lora.info?.trigger_words || []).length && !row.dataset.offered) {
      row.dataset.offered = "1";
      const summary = triggerSummary(lora.info.trigger_words);
      const more = summary.more ? ` (+${summary.more} more)` : "";
      ctx.toast(`${lora.info.title || lora.name}: trigger words ${summary.shown}${more}. Use "Add to prompt" to insert them.`);
    }
    if (p.on && lora.mismatch) ctx.toast(lora.mismatch, "error");
  }
  savePicks();
  updateTotals();
}

async function onInfoSubmit(event) {
  const form = event.target.closest("[data-lora-form]");
  if (!form) return;
  event.preventDefault();
  const name = form.closest("[data-lora]").dataset.lora;
  const body = {
    base_model: form.base_model.value,
    recommended_strength: Number(form.recommended_strength.value),
    trigger_words: form.trigger_words.value.split(",").map((s) => s.trim()).filter(Boolean),
    notes: form.notes.value,
  };
  try {
    await ctx.api(`/api/loras/${encodeURIComponent(name)}/info`, { method: "PUT", body: JSON.stringify(body) });
    ctx.toast("LoRA info saved.", "success");
    if (picks[name] && !picks[name].on) picks[name].w = body.recommended_strength;
    refreshLoras();
  } catch (err) { ctx.toast(err.message, "error"); }
}

async function uploadFile(file) {
  if (!file) return;
  if (!/\.safetensors$/i.test(file.name)) return ctx.toast("Only .safetensors LoRA files can be added.", "error");
  if (upload) return ctx.toast("A LoRA upload is already running.", "error");
  const wrap = $("lora-upload-progress");
  const bar = $("lora-upload-bar");
  const text = $("lora-upload-text");
  upload = { id: null, cancelled: false };
  if (wrap) wrap.hidden = false;
  try {
    const start = await ctx.api("/api/loras/uploads/init", { method: "POST", body: JSON.stringify({ filename: file.name, size_bytes: file.size }) });
    upload.id = start.upload_id;
    const chunk = Number(start.chunk_size) || 32 * 1024 * 1024;
    const began = Date.now();
    for (let offset = 0; offset < file.size; offset += chunk) {
      if (upload.cancelled) throw new Error("Upload cancelled.");
      await ctx.api(`/api/loras/uploads/${encodeURIComponent(upload.id)}?offset=${offset}`, {
        method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body: file.slice(offset, Math.min(file.size, offset + chunk)),
      });
      const done = Math.min(file.size, offset + chunk);
      const pct = Math.round((done / file.size) * 100);
      const rate = done / Math.max(1, (Date.now() - began) / 1000);
      if (bar) bar.value = pct;
      if (text) text.textContent = `${start.name}: ${pct}% · ${fmtBytes(done)} of ${fmtBytes(file.size)} · ${fmtBytes(rate)}/s`;
    }
    const result = await ctx.api(`/api/loras/uploads/${encodeURIComponent(upload.id)}/complete`, { method: "POST" });
    ctx.toast(`LoRA ${result.name} added.`, "success");
    refreshLoras();
  } catch (err) {
    if (upload?.id) ctx.api(`/api/loras/uploads/${encodeURIComponent(upload.id)}`, { method: "DELETE" }).catch(() => {});
    ctx.toast(err.message || "Upload failed.", "error");
  } finally {
    upload = null;
    if (wrap) wrap.hidden = true;
    if (bar) bar.value = 0;
  }
}

/* v1.6.2b: LoRA downloads are marketplace jobs (/api/marketplace/downloads, kind "lora"): same progress,
   speed, ETA and Cancel as a GGUF download, and they survive a page refresh. */
function fmtEta(seconds) {
  const n = Number(seconds);
  if (!Number.isFinite(n) || n < 0) return "";
  if (n < 60) return `${Math.max(1, Math.round(n))}s left`;
  if (n < 3600) return `${Math.floor(n / 60)}m ${String(Math.round(n % 60)).padStart(2, "0")}s left`;
  return `${Math.floor(n / 3600)}h ${String(Math.round((n % 3600) / 60)).padStart(2, "0")}m left`;
}

function isRunning(j) {
  return ["downloading", "starting", "finalising"].includes(j.status);
}

function renderJobs(jobs) {
  const box = $("lora-jobs");
  if (!box) return;
  const now = Date.now() / 1000;
  const recent = (jobs || []).filter((j) => j.kind === "lora" && (isRunning(j)
    || (j.status === "completed" && now - (j.completed_at || 0) < 30)
    || (j.status === "error" && now - (j.completed_at || 0) < 600)));
  box.innerHTML = recent.map((j) => {
    const pct = Math.max(0, Math.min(100, Math.floor(Number(j.percent) || 0)));
    const total = j.total_bytes ? fmtBytes(j.total_bytes) : "unknown size";
    let label = j.status;
    if (j.status === "downloading") {
      const eta = fmtEta(j.eta_seconds);
      label = `${pct}% · ${fmtBytes(j.downloaded_bytes)} of ${total} · ${fmtBytes(j.avg_bps || j.speed_bps)}/s${eta ? ` · ${eta}` : ""}`;
    } else if (j.status === "finalising") label = j.message || "Finishing…";
    else if (j.status === "error") label = j.error || "Download failed.";
    else if (j.status === "completed") label = "Done";
    const bar = isRunning(j) ? `<progress max="100" value="${pct}" aria-label="Download progress"></progress>` : "";
    const cancel = isRunning(j) ? `<button type="button" class="btn btn-ghost btn-compact" data-lora-cancel="${esc(j.id)}">Cancel</button>` : "";
    const note = j.note ? `<span class="hint">${esc(j.note)}</span>` : "";
    return `<div class="lora-job lora-job-${esc(j.status)}"><span>${esc(j.title || j.basename)}</span>
      ${bar}<span class="hint">${esc(label)}</span>${note}${cancel}</div>`;
  }).join("");
}

async function pollJobs() {
  clearTimeout(jobTimer);
  try {
    const res = await ctx.api("/api/marketplace/downloads");
    const jobs = res.downloads || [];
    renderJobs(jobs);
    const loraJobs = jobs.filter((j) => j.kind === "lora");
    const running = loraJobs.some(isRunning);
    if (loraJobs.some((j) => j.status === "completed" && Date.now() / 1000 - (j.completed_at || 0) < 4)) refreshLoras();
    if (running) jobTimer = setTimeout(pollJobs, 1500);
  } catch { /* ignore */ }
}

async function startLinkDownload() {
  const input = $("lora-link");
  const url = (input?.value || "").trim();
  if (!url) return;
  try {
    const res = await ctx.api("/api/loras/download", { method: "POST", body: JSON.stringify({ url, kind: "lora" }) });
    input.value = "";
    trackDownloadJob(res?.download);
    ctx.toast(res?.note || "LoRA download started.");
    pollJobs();
  } catch (err) { ctx.toast(err.message, "error"); }
}

async function saveSettings(patch) {
  try {
    const st = await ctx.api("/api/loras/settings", { method: "PUT", body: JSON.stringify(patch) });
    data = { ...data, ...st };
    ["lora-civitai-key", "lora-proxy"].forEach((id) => { const el = $(id); if (el) el.value = ""; });
    render();
    ctx.toast("Saved.", "success");
  } catch (err) { ctx.toast(err.message, "error"); }
}

/* ------------------------------------------------------------------ init */
export function initLoras(nextCtx) {
  ctx = { ...ctx, ...(nextCtx || {}) };
  if (!$("lora-box")) return;
  if (!bound) {
    bound = true;
    const list = $("lora-list");
    list?.addEventListener("click", onListClick);
    list?.addEventListener("input", (event) => { if (event.target.dataset.loraAct === "weight") onListInput(event); });
    list?.addEventListener("change", (event) => { if (event.target.dataset.loraAct === "toggle") onListInput(event); });
    list?.addEventListener("submit", onInfoSubmit);
    $("lora-file")?.addEventListener("change", (event) => { const f = event.target.files?.[0]; event.target.value = ""; uploadFile(f); });
    const drop = $("lora-drop");
    drop?.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("is-drag"); });
    drop?.addEventListener("dragleave", () => drop.classList.remove("is-drag"));
    drop?.addEventListener("drop", (event) => { event.preventDefault(); drop.classList.remove("is-drag"); uploadFile(event.dataTransfer?.files?.[0]); });
    drop?.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); $("lora-file")?.click(); } });
    $("lora-upload-cancel")?.addEventListener("click", () => { if (upload) upload.cancelled = true; });
    $("lora-link-btn")?.addEventListener("click", startLinkDownload);
    $("lora-link")?.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); startLinkDownload(); } });
    $("lora-jobs")?.addEventListener("click", async (event) => {
      const id = event.target.closest("[data-lora-cancel]")?.dataset.loraCancel;
      if (id) { await ctx.api(`/api/marketplace/downloads/${encodeURIComponent(id)}`, { method: "DELETE" }).catch(() => {}); pollJobs(); }
    });
    $("lora-settings-save")?.addEventListener("click", () => {
      const patch = {};
      const key = $("lora-civitai-key")?.value.trim();
      const proxy = $("lora-proxy")?.value.trim();
      if (key) patch.civitai_api_key = key;
      if (proxy) patch.proxy_url = proxy;
      if (!Object.keys(patch).length) return ctx.toast("Type a key or a proxy first.");
      saveSettings(patch);
    });
    $("lora-civitai-clear")?.addEventListener("click", () => saveSettings({ civitai_api_key: "" }));
    $("lora-proxy-clear")?.addEventListener("click", () => saveSettings({ proxy_url: "" }));
    $("lora-box")?.addEventListener("toggle", (event) => { if (event.target.open) { refreshLoras(); pollJobs(); } });
  }
  refreshLoras();
  pollJobs();
}
