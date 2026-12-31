/* Anvil-LLM v1.5.7 — Stage 4c-4 media UI: image prompt modes (Original / Enhanced / Advanced),
   the built-in image model picker with missing-companion downloads, img2img, Piper voice
   uploads and Settings → Generated Content. No inline scripts (CSP: script-src 'self'). */

import { activeLoras, initLoras } from "./loras.js";

let ctx = {
  api: async () => null,
  showToast: () => {},
  refreshEngines: () => {},
};
let bound = false;
let mediaSettings = null;
let imageModels = { models: [], current: {}, served_by: null };
let componentCatalogue = null;
let componentCataloguePromise = null;
const componentJobs = {}; // component id -> download job
const componentVariantChoice = {}; // component id -> variant id (dropdown)
let initImage = null; // data URL of the img2img source picture

const $ = (id) => document.getElementById(id);
const CHUNK = 8 * 1024 * 1024;
const OPTIONS_STORE = "anvil-image-options";
const OPTION_DEFAULTS = {
  txt2img: { model: "", size: "512x512", steps: "20", cfg: "7", seed: "", sampler: "", clipSkip: "", negative: "", pony: true, promptMode: "original", cpuOffloadSize: "off" },
  img2img: { model: "", size: "", steps: "20", cfg: "7", seed: "", sampler: "", clipSkip: "", negative: "", pony: true, strength: "0.45", matchAspect: true, cpuOffloadSize: "off" },
};
let imageOptions = loadImageOptions();
const MODE_HINTS = {
  original: "Original sends your prompt exactly as typed.",
  enhanced: "Enhanced: the loaded chat model expands your idea into a detailed Stable Diffusion prompt, then generates.",
  advanced: "Advanced: Rewrite prompt shows the detailed version first so you can edit it before generating.",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function toast(message, kind = "info", detail = "") {
  ctx.showToast(message, kind, detail, { notify: false });
}

function setText(id, text, kind = "") {
  const node = $(id);
  if (!node) return;
  node.textContent = text;
  node.dataset.kind = kind;
}

function cleanImageError(message) {
  const text = String(message || "");
  if (/<!DOCTYPE html>|<html[\s>]/i.test(text)) {
    return "Image generation failed. The server returned an error page instead of the image engine message.";
  }
  return text || "Image generation failed.";
}

export function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(1)} GB`;
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  if (value >= 1024) return `${Math.round(value / 1024)} KB`;
  return `${value} B`;
}

/* ------------------------------------------------------------------------------------------ */
/* Prompt modes                                                                                */
/* ------------------------------------------------------------------------------------------ */
function loadImageOptions() {
  try {
    if (typeof localStorage === "undefined") return { txt2img: { ...OPTION_DEFAULTS.txt2img }, img2img: { ...OPTION_DEFAULTS.img2img } };
    const raw = JSON.parse(localStorage.getItem(OPTIONS_STORE) || "null");
    return {
      txt2img: { ...OPTION_DEFAULTS.txt2img, ...(raw?.txt2img || {}) },
      img2img: { ...OPTION_DEFAULTS.img2img, ...(raw?.img2img || {}) },
    };
  } catch {
    return { txt2img: { ...OPTION_DEFAULTS.txt2img }, img2img: { ...OPTION_DEFAULTS.img2img } };
  }
}

function saveImageOptions() {
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem(OPTIONS_STORE, JSON.stringify(imageOptions));
  } catch { /* private mode */ }
}

function optionIds(kind) {
  return {
    model: `${kind}-model`,
    size: `${kind}-size`,
    steps: `${kind}-steps`,
    cfg: `${kind}-cfg`,
    cfgReadout: `${kind}-cfg-readout`,
    seed: `${kind}-seed`,
    sampler: `${kind}-sampler`,
    clipSkip: `${kind}-clip-skip`,
    negative: `${kind}-negative`,
    pony: `${kind}-pony-tags`,
    arch: `${kind}-arch-defaults`,
    cpuOffloadSize: `${kind}-cpu-offload-size`,
  };
}

function readOptionsFromForm(kind) {
  const ids = optionIds(kind);
  const next = {
    model: $(ids.model)?.value || "",
    size: $(ids.size)?.value ?? OPTION_DEFAULTS[kind].size,
    steps: $(ids.steps)?.value || OPTION_DEFAULTS[kind].steps,
    cfg: $(ids.cfg)?.value || OPTION_DEFAULTS[kind].cfg,
    seed: $(ids.seed)?.value || "",
    sampler: $(ids.sampler)?.value || "",
    clipSkip: $(ids.clipSkip)?.value || "",
    negative: $(ids.negative)?.value || "",
    pony: $(ids.pony)?.checked !== false,
    cpuOffloadSize: $(ids.cpuOffloadSize)?.value || "off",
  };
  if (kind === "txt2img") {
    next.promptMode = document.querySelector('input[name="image-prompt-mode"]:checked')?.value || "original";
  } else {
    next.strength = $("img2img-strength")?.value || "0.45";
    next.matchAspect = $("img2img-match-aspect")?.checked !== false;
    if (next.matchAspect) next.size = "";
  }
  return next;
}

function writeOptionsToForm(kind) {
  const ids = optionIds(kind);
  const opts = imageOptions[kind] || OPTION_DEFAULTS[kind];
  if ($(ids.model) && [...($(ids.model).options || [])].some((opt) => opt.value === String(opts.model ?? ""))) $(ids.model).value = String(opts.model ?? "");
  if ($(ids.size) && [...($(ids.size).options || [])].some((opt) => opt.value === String(opts.size ?? ""))) $(ids.size).value = String(opts.size ?? "");
  if ($(ids.steps)) $(ids.steps).value = String(opts.steps || "20");
  if ($(ids.cfg)) $(ids.cfg).value = String(opts.cfg || "7");
  if ($(ids.seed)) $(ids.seed).value = opts.seed || "";
  if ($(ids.sampler)) $(ids.sampler).value = opts.sampler || "";
  if ($(ids.clipSkip)) $(ids.clipSkip).value = opts.clipSkip || "";
  if ($(ids.negative)) $(ids.negative).value = opts.negative || "";
  if ($(ids.pony)) $(ids.pony).checked = opts.pony !== false;
  if ($(ids.cpuOffloadSize) && [...($(ids.cpuOffloadSize).options || [])].some((opt) => opt.value === String(opts.cpuOffloadSize || "off"))) {
    $(ids.cpuOffloadSize).value = String(opts.cpuOffloadSize || "off");
  }
  syncCfgReadout($(ids.cfg), ids.cfgReadout);
  if (kind === "txt2img") {
    const radio = document.querySelector(`input[name="image-prompt-mode"][value="${opts.promptMode || "original"}"]`);
    if (radio) radio.checked = true;
  } else {
    if ($("img2img-strength")) $("img2img-strength").value = String(opts.strength || "0.45");
    setText("img2img-strength-readout", Number($("img2img-strength")?.value || 0.45).toFixed(2));
    if ($("img2img-match-aspect")) $("img2img-match-aspect").checked = opts.matchAspect !== false;
    applyImg2imgSizeUi();
  }
}

function persistOptions(kind) {
  imageOptions[kind] = { ...imageOptions[kind], ...readOptionsFromForm(kind) };
  saveImageOptions();
}

async function saveOptionModel(kind) {
  persistOptions(kind);
  const patch = kind === "txt2img"
    ? { txt2img_model: imageOptions.txt2img.model || "" }
    : { img2img_model: imageOptions.img2img.model || "" };
  await saveMediaSettings(patch);
}

function activeOptionKind() {
  return initImage ? "img2img" : "txt2img";
}

export function currentPromptMode() {
  if (initImage) return "original";
  const enabled = $("image-enhance-enabled")?.checked !== false;
  const picked = imageOptions.txt2img?.promptMode || document.querySelector('input[name="image-prompt-mode"]:checked')?.value || "original";
  return enabled ? picked : "original";
}

function applyImg2imgSizeUi() {
  const size = $("img2img-size");
  const match = $("img2img-match-aspect")?.checked !== false;
  if (!size) return;
  size.disabled = match;
  if (match) size.value = "";
}

function applyPonyVisibility() {
  const model = selectedModel() || imageModels.models.find((item) => item.current && !item.video) || null;
  const name = `${model?.name || ""} ${model?.architecture || ""} ${model?.path || ""}`;
  const pony = /pony/i.test(name);
  ["txt2img-pony-wrap", "img2img-pony-wrap"].forEach((id) => {
    const wrap = $(id);
    if (wrap) wrap.hidden = !pony && Boolean(model);
  });
}

function applyPromptModeUi() {
  const enabled = $("image-enhance-enabled")?.checked !== false;
  document.querySelectorAll('input[name="image-prompt-mode"]').forEach((radio) => {
    radio.disabled = !enabled && radio.value !== "original";
  });
  const mode = currentPromptMode();
  const advanced = $("image-advanced-box");
  if (advanced) advanced.hidden = Boolean(initImage) || mode !== "advanced";
  const hint = enabled ? MODE_HINTS[mode] : "Prompt enhancement is off — every prompt (test box and API) is sent unchanged.";
  setText("image-prompt-mode-hint", hint);
  const api = $("image-api-prompt-mode");
  if (api) api.disabled = !enabled;
  applyImg2imgSizeUi();
  applyPonyVisibility();
}

function applyMediaSettings(data) {
  mediaSettings = data || mediaSettings;
  if (!mediaSettings) return;
  const enabled = $("image-enhance-enabled");
  if (enabled) enabled.checked = Boolean(mediaSettings.enhance_enabled);
  if (typeof localStorage === "undefined" || !localStorage.getItem(OPTIONS_STORE)) {
    imageOptions.txt2img.promptMode = mediaSettings.prompt_mode || "original";
    imageOptions.txt2img.pony = mediaSettings.pony_quality_tags !== false;
    imageOptions.img2img.pony = mediaSettings.pony_quality_tags !== false;
    saveImageOptions();
  }
  const api = $("image-api-prompt-mode");
  if (api) api.value = mediaSettings.api_prompt_mode || "original";
  if ("txt2img_model" in mediaSettings) imageOptions.txt2img.model = mediaSettings.txt2img_model || "";
  if ("img2img_model" in mediaSettings) imageOptions.img2img.model = mediaSettings.img2img_model || "";
  if ("txt2img_cpu_offload_size" in mediaSettings) imageOptions.txt2img.cpuOffloadSize = mediaSettings.txt2img_cpu_offload_size || "off";
  if ("img2img_cpu_offload_size" in mediaSettings) imageOptions.img2img.cpuOffloadSize = mediaSettings.img2img_cpu_offload_size || "off";
  const maxMb = $("generated-max-mb");
  if (maxMb && document.activeElement !== maxMb) maxMb.value = String(mediaSettings.generated_max_mb ?? 15360);
  const maxAge = $("generated-max-age");
  if (maxAge && document.activeElement !== maxAge) maxAge.value = String(mediaSettings.generated_max_age_days ?? 30);
  const timeout = $("image-timeout");
  if (timeout && document.activeElement !== timeout) timeout.value = String(mediaSettings.image_timeout_seconds ?? 5400);
  fillImageGpuSelect(mediaSettings);
  const vaeMode = $("image-vae-mode");
  if (vaeMode && document.activeElement !== vaeMode) vaeMode.value = mediaSettings.image_vae_mode || "auto";
  const vaeCutoff = $("image-vae-cpu-threshold");
  if (vaeCutoff && document.activeElement !== vaeCutoff) {
    vaeCutoff.value = String(mediaSettings.image_vae_cpu_threshold_gb ?? 3);
  }
  if ($("generated-save")) $("generated-save").checked = Boolean(mediaSettings.save_generated);
  if ($("generated-save-api")) $("generated-save-api").checked = Boolean(mediaSettings.save_api_generated);
  applySizePresets(mediaSettings.image_sizes);
  writeOptionsToForm("txt2img");
  writeOptionsToForm("img2img");
  applyPromptModeUi();
}

function fillSizeSelect(select, sizes, { keepBlank = false } = {}) {
  if (!select || !Array.isArray(sizes) || !sizes.length) return;
  const current = select.value;
  select.replaceChildren();
  if (keepBlank) {
    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "Same as source picture";
    select.append(blank);
  }
  for (const item of sizes) {
    const id = item.id || `${item.width}x${item.height}`;
    const opt = document.createElement("option");
    opt.value = id;
    const base = item.group ? item.label || id : id;
    opt.textContent = item.note ? `${base} (${item.note})` : base;
    select.append(opt);
  }
  const preferred = current === "" && keepBlank ? "" : (current || "512x512");
  if ([...select.options].some((opt) => opt.value === preferred)) select.value = preferred;
  else if ([...select.options].some((opt) => opt.value === "512x512")) select.value = "512x512";
}

function fillImageGpuSelect(settings) {
  const select = $("image-gpu");
  if (!select) return;
  const gpus = Array.isArray(settings?.image_gpus) ? settings.image_gpus : [];
  const wanted = String(settings?.image_gpu || "auto");
  if (document.activeElement === select) return;
  select.replaceChildren();
  const auto = document.createElement("option");
  auto.value = "auto";
  auto.textContent = "Auto (most free VRAM)";
  select.append(auto);
  for (const gpu of gpus) {
    const opt = document.createElement("option");
    opt.value = String(gpu.index);
    opt.textContent = gpu.label || `GPU ${gpu.index}`;
    select.append(opt);
  }
  if ([...select.options].some((opt) => opt.value === wanted)) select.value = wanted;
  else select.value = "auto";
}

function applySizePresets(payload) {
  const sizes = payload?.sizes;
  fillSizeSelect($("txt2img-size"), sizes);
  fillSizeSelect($("img2img-size"), sizes, { keepBlank: true });
  writeOptionsToForm("txt2img");
  writeOptionsToForm("img2img");
}

async function loadMediaSettings() {
  try {
    applyMediaSettings(await ctx.api("/api/media/settings"));
  } catch {
    applyPromptModeUi();
  }
}

async function saveMediaSettings(patch, message = "") {
  try {
    applyMediaSettings(await ctx.api("/api/media/settings", { method: "POST", body: JSON.stringify(patch) }));
    if (message) toast(message, "success");
  } catch (error) {
    toast(error.message || "Could not save.", "error");
  }
}

async function rewritePrompt() {
  const prompt = ($("image-test-prompt")?.value || "").trim();
  if (!prompt) {
    setText("image-test-result", "Type a prompt first.", "error");
    return null;
  }
  const btn = $("image-enhance-btn");
  if (btn) btn.disabled = true;
  setText("image-test-result", "Asking the chat model to rewrite your prompt…");
  try {
    const data = await ctx.api("/api/media/enhance", { method: "POST", body: JSON.stringify({ prompt }) });
    const box = $("image-enhanced-prompt");
    if (box) {
      box.value = data.prompt || "";
      box.dataset.original = prompt;
    }
    setText("image-test-result", `Rewritten by ${data.model} in ${data.elapsed_seconds}s — edit it if you like, then Generate.`, "ok");
    return data;
  } catch (error) {
    setText("image-test-result", error.message || "Could not rewrite the prompt.", "error");
    return null;
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** Body for /api/engines/image/test from the test box (exported for tests). */
export function buildImageRequest({ mode, prompt, enhanced, size, steps, init, strength, cfg, seed, sampler, negative }) {
  const img2img = Boolean(init);
  const body = { prompt, size, prompt_mode: img2img ? "original" : mode };
  const stepNum = Number(steps);
  if (Number.isFinite(stepNum) && stepNum > 0) body.steps = stepNum;
  const cfgNum = Number(cfg);
  if (cfg !== undefined && cfg !== null && String(cfg).trim() !== "" && Number.isFinite(cfgNum)) body.cfg_scale = cfgNum;
  if (!img2img && mode === "advanced") {
    body.prompt = (enhanced || "").trim() || prompt;
    body.original_prompt = prompt;
  }
  if (img2img) {
    body.init_image = init;
    body.strength = Number(strength);
    body.prompt_mode = "original";
  }
  if (seed !== undefined && seed !== null && String(seed).trim() !== "") {
    const seedNum = Number(seed);
    if (Number.isFinite(seedNum)) body.seed = seedNum;
  }
  const samplerName = String(sampler || "").trim();
  if (samplerName) body.sampler = samplerName;
  const negativePrompt = String(negative || "").trim();
  if (negativePrompt) body.negative_prompt = negativePrompt;
  if (!body.size) delete body.size;
  return body;
}

function showImageResult(data) {
  const img = $("image-test-preview");
  const src = data?.image || data?.url || "";
  if (img && src) {
    img.src = src;
    img.hidden = false;
  }
  const extra = data.mode && data.mode !== "txt2img" ? ` · ${data.mode}${data.strength !== undefined ? ` ${data.strength}` : ""}` : "";
  const bits = [
    data.size, data.steps ? `${data.steps} steps` : "",
    data.cfg_scale !== undefined && data.cfg_scale !== "" ? `CFG ${data.cfg_scale}` : "",
    data.sampler ? data.sampler : "",
    data.elapsed_seconds ? `${data.elapsed_seconds}s` : "",
    data.model, extra, data.saved?.length ? "saved" : "",
  ].filter(Boolean);
  setText("image-test-result", bits.join(" · ") || "Image ready.", "ok");
  if (data.hint) {
    ["txt2img-arch-defaults", "img2img-arch-defaults"].forEach((id) => {
      const hint = $(id);
      if (hint) { hint.hidden = false; hint.textContent = data.hint; }
    });
  }
  if (data.notice) toast(data.notice, "error"); // v1.5.9: saved image model was a video model
  const used = $("image-used-prompt");
  if (used) {
    used.hidden = !data.prompt || data.prompt_mode === "original";
    used.textContent = data.prompt_mode === "original" || !data.prompt ? "" : `Prompt used: ${data.prompt}`;
  }
  loadGenerated();
}

function imageJobId(error) {
  const detail = error?.data?.detail;
  if (detail && typeof detail === "object") return detail.job_id || "";
  return "";
}

async function pollImageJob(jobId, prompt) {
  const started = Date.now();
  const cap = 3 * 60 * 60 * 1000; // 3 hours
  setText("image-test-result", "The wait ran out, but the image is still being generated. Watching for it…");
  while (Date.now() - started < cap) {
    await new Promise((resolve) => setTimeout(resolve, 3000));
    const elapsed = Math.round((Date.now() - started) / 1000);
    try {
      const job = await ctx.api(`/api/engines/image/jobs/${encodeURIComponent(jobId)}`);
      if (job.status === "completed" && (job.image || job.url)) {
        showImageResult({ ...job, image: job.image || job.url, prompt_mode: job.prompt_mode, prompt: job.prompt || prompt });
        toast("Image finished after the wait ran out.", "success");
        return true;
      }
      if (job.status === "error") {
        setText("image-test-result", cleanImageError(job.error || "Image generation failed."), "error");
        return false;
      }
      setText("image-test-result", `Still generating… ${elapsed}s (the tab will show the picture when it's ready)`);
    } catch {
      // Job endpoint missed; fall through to Generated content.
      const hit = await findRecentGenerated(prompt, started / 1000 - 5);
      if (hit) {
        showImageResult({ image: hit.url, prompt, size: hit.meta?.size, steps: hit.meta?.steps, model: hit.meta?.model, saved: [hit.url] });
        toast("Image finished after the wait ran out.", "success");
        return true;
      }
      setText("image-test-result", `Still generating… ${elapsed}s (watching Generated content)`);
    }
  }
  setText("image-test-result", "Still no image after 3 hours. Check Generated content, or look at the server logs.", "error");
  return false;
}

async function findRecentGenerated(prompt, sinceEpoch) {
  try {
    const recent = await ctx.api("/api/media/generated/recent?category=images&limit=8");
    const items = recent?.items || recent || [];
    return items.find((item) => Number(item.mtime || 0) >= sinceEpoch && (!prompt || !item.meta?.prompt || item.meta.prompt === prompt)) || null;
  } catch {
    return null;
  }
}

async function generateImage() {
  const btn = $("image-test-btn");
  const mode = currentPromptMode();
  const prompt = ($("image-test-prompt")?.value || "").trim();
  if (!prompt) {
    setText("image-test-result", "Type a prompt first.", "error");
    return;
  }
  if (!initImage && mode === "advanced" && !($("image-enhanced-prompt")?.value || "").trim()) {
    const rewritten = await rewritePrompt();
    if (!rewritten) return;
    setText("image-test-result", "Here's the rewritten prompt — edit it if you like, then press Generate again.", "ok");
    return;
  }
  if (btn) btn.disabled = true;
  persistOptions(activeOptionKind());
  const opts = imageOptions[activeOptionKind()];
  let size = initImage && opts.matchAspect !== false ? "" : (opts.size || (initImage ? "" : "512x512"));
  if (initImage && opts.matchAspect === false && !size) size = "768x768";
  setText("image-test-result", mode === "enhanced" ? "Rewriting the prompt, then generating… (this can take a while on CPU)" : "Generating… (this can take a while on CPU)");
  const started = Date.now();
  try {
    const body = buildImageRequest({
      mode, prompt, enhanced: $("image-enhanced-prompt")?.value, size, steps: opts.steps,
      init: initImage, strength: opts.strength, cfg: opts.cfg,
      seed: opts.seed, sampler: opts.sampler, negative: opts.negative,
    });
    body.pony_quality_tags = opts.pony !== false;
    if (initImage) body.match_source_aspect = opts.matchAspect !== false;
    const chosenModel = initImage
      ? (imageOptions.img2img.model || imageOptions.txt2img.model || "")
      : (imageOptions.txt2img.model || "");
    if (chosenModel) body.model = chosenModel;
    body.cpu_offload_size = opts.cpuOffloadSize || "off";
    // v1.6.1 (LDP-107): active LoRAs (sent as a list; the server adds the <lora:…> tags) and CLIP skip.
    const loras = activeLoras();
    if (loras.length) body.loras = loras;
    const clipSkip = Number(opts.clipSkip || 0);
    if (clipSkip) body.clip_skip = clipSkip;
    const data = await ctx.api("/api/engines/image/test", { method: "POST", body: JSON.stringify(body) });
    showImageResult(data);
  } catch (error) {
    const jobId = imageJobId(error);
    if (jobId || /timed out/i.test(error.message || "")) {
      if (jobId) await pollImageJob(jobId, prompt);
      else {
        setText("image-test-result", `${cleanImageError(error.message || "Timed out.")} Watching Generated content in case the picture still finishes…`, "error");
        const cap = Date.now() + 3 * 60 * 60 * 1000;
        let found = false;
        while (Date.now() < cap) {
          await new Promise((resolve) => setTimeout(resolve, 5000));
          const hit = await findRecentGenerated(prompt, started / 1000 - 5);
          if (hit) {
            showImageResult({ image: hit.url, prompt, size: hit.meta?.size, steps: hit.meta?.steps, model: hit.meta?.model, saved: [hit.url] });
            toast("Image finished after the wait ran out.", "success");
            found = true;
            break;
          }
        }
        if (!found) setText("image-test-result", cleanImageError(error.message || "Image generation failed."), "error");
      }
    } else {
      setText("image-test-result", cleanImageError(error.message || "Image generation failed."), "error");
    }
  } finally {
    if (btn) btn.disabled = false;
  }
}

/* ------------------------------------------------------------------------------------------ */
/* img2img                                                                                     */
/* ------------------------------------------------------------------------------------------ */
function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Could not read the file."));
    reader.readAsDataURL(file);
  });
}

async function pickInitImage() {
  const file = $("img2img-file")?.files?.[0];
  if (!file) return;
  if (file.size > 20 * 1024 * 1024) {
    setText("image-test-result", "That picture is over 20 MB — pick a smaller one.", "error");
    return;
  }
  initImage = await readAsDataUrl(file);
  const preview = $("img2img-preview");
  if (preview) {
    preview.src = initImage;
    preview.hidden = false;
  }
  const clear = $("img2img-clear");
  if (clear) clear.hidden = false;
  applyPromptModeUi();
  setText("image-test-result", `Source picture: ${file.name} — Generate edits this picture.`, "ok");
}

function clearInitImage() {
  initImage = null;
  const file = $("img2img-file");
  if (file) file.value = "";
  const preview = $("img2img-preview");
  if (preview) {
    preview.hidden = true;
    preview.removeAttribute("src");
  }
  const clear = $("img2img-clear");
  if (clear) clear.hidden = true;
  applyPromptModeUi();
}

function setStrength(value) {
  const slider = $("img2img-strength");
  if (!slider) return;
  slider.value = String(value);
  setText("img2img-strength-readout", Number(slider.value).toFixed(2));
  persistOptions("img2img");
}

function openImageOptions(kind) {
  const modal = $(`${kind}-options-modal`);
  if (!modal) return;
  writeOptionsToForm(kind);
  applyPromptModeUi();
  applyArchitectureHints();
  modal.hidden = false;
  modal.querySelector("select, input, textarea, button")?.focus();
}

function closeImageOptions(kind) {
  persistOptions(kind);
  const modal = $(`${kind}-options-modal`);
  if (modal) modal.hidden = true;
  $(`${kind}-options-btn`)?.focus();
}

function closeOpenImageOptions() {
  if (!$("txt2img-options-modal")?.hidden) closeImageOptions("txt2img");
  if (!$("img2img-options-modal")?.hidden) closeImageOptions("img2img");
}

/* ------------------------------------------------------------------------------------------ */
/* Image model picker (built-in engine)                                                        */
/* ------------------------------------------------------------------------------------------ */
function selectedModel() {
  const path = $("image-model-select")?.value || "";
  return imageModels.models.find((item) => item.path === path) || null;
}

export function modelOptionLabel(model) {
  // v1.5.9: video-only models (Wan 2.x, LTX-Video …) are listed but can't be picked.
  if (model.video) return `${model.current ? "● " : ""}${model.name} (${model.size_human || "?"}) · ${model.architecture} — ${model.note || "Video model, not supported for images"}`;
  const missing = model.missing?.length ? ` — needs ${model.missing.join(", ")}` : "";
  const arch = model.architecture && model.architecture !== "Unknown" ? ` · ${model.architecture}` : "";
  return `${model.current ? "● " : ""}${model.name} (${model.size_human || "?"})${arch}${missing}`;
}

function renderOptionModelSelects() {
  const models = (imageModels.models || []).filter((item) => item.selectable !== false && !item.video);
  const fill = (select, blank) => {
    if (!select) return;
    const keep = select.value;
    select.replaceChildren();
    const empty = document.createElement("option");
    empty.value = "";
    empty.textContent = blank;
    select.append(empty);
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.path;
      option.textContent = modelOptionLabel(model);
      select.append(option);
    }
    if ([...select.options].some((opt) => opt.value === keep)) select.value = keep;
  };
  fill($("txt2img-model"), "Current image model");
  fill($("img2img-model"), "Same as txt2img");
  writeOptionsToForm("txt2img");
  writeOptionsToForm("img2img");
}

function renderModelSelect() {
  const select = $("image-model-select");
  if (!select) return;
  const keep = select.value;
  select.replaceChildren();
  if (!imageModels.models.length) {
    const none = el("option", "", "No image models found — download one from the Marketplace (search “Qwen-Image” or “SDXL”).");
    none.value = "";
    select.append(none);
  }
  imageModels.models.forEach((model) => {
    const option = el("option", "", modelOptionLabel(model));
    option.value = model.path;
    if (model.video || model.selectable === false) {
      option.disabled = true;
      option.dataset.video = "1";
    }
    select.append(option);
  });
  const usable = (path) => [...select.options].some((o) => o.value === path && !o.disabled);
  const current = imageModels.models.find((item) => item.current && !item.video)?.path || imageModels.fallback || "";
  select.value = keep && usable(keep) ? keep : current && usable(current) ? current : [...select.options].find((o) => !o.disabled)?.value || "";
  renderRequirements();
  applyArchitectureHints();
}

function applyArchitectureHints() {
  // v1.5.9h: show Flux/SD3/… recommended CFG and steps, and prefill if the user hasn't changed them.
  const model = selectedModel() || imageModels.models.find((item) => item.current && !item.video) || null;
  const defaults = model?.generation_defaults || null;
  ["txt2img", "img2img"].forEach((kind) => {
    const hint = $(`${kind}-arch-defaults`);
    if (hint) {
      hint.hidden = !defaults?.hint;
      hint.textContent = defaults?.hint || "";
    }
    const steps = $(`${kind}-steps`);
    if (steps && defaults?.steps) {
      const current = Number(steps.value);
      const prev = Number(steps.dataset.suggested || 20);
      if (!current || current === prev) steps.value = String(defaults.steps);
      steps.dataset.suggested = String(defaults.steps);
    }
    const cfg = $(`${kind}-cfg`);
    if (cfg && defaults && defaults.cfg_scale != null) {
      const prev = cfg.dataset.suggested;
      const untouched = prev === undefined
        ? (!String(cfg.value).trim() || cfg.value === "7")
        : cfg.value === prev;
      if (untouched) cfg.value = String(defaults.cfg_scale);
      cfg.dataset.suggested = String(defaults.cfg_scale);
      syncCfgReadout(cfg, `${kind}-cfg-readout`);
    }
  });
  applyPonyVisibility();
}

function formatCfg(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "";
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

function syncCfgReadout(cfg, readoutId = "txt2img-cfg-readout") {
  setText(readoutId, formatCfg(cfg?.value));
}

function renderRequirements() {
  const box = $("image-model-reqs");
  if (!box) return;
  box.replaceChildren();
  const model = selectedModel();
  const use = $("image-model-use");
  if (use) use.disabled = !model;
  if (!model) return;
  const head = el("div", "sd-arch-line");
  head.append(el("span", "pill diffusion-pill", "DIFFUSION"), " ", el("strong", "", model.architecture !== "Unknown" ? model.architecture : "Unknown architecture"));
  if (model.current) head.append(" ", el("span", "pill is-live", "In use"));
  box.append(head);
  const comps = model.components || [];
  if (!comps.length) {
    box.append(el("small", "hint", "Single-file checkpoint — no extra VAE or text encoder needed."));
    return;
  }
  const list = el("ul", "sd-components");
  const missing = [];
  comps.forEach((comp) => {
    const state = comp.selected ? "selected" : comp.present ? "present" : comp.required ? "missing" : "optional";
    const li = el("li", `sd-component is-${state}`);
    li.dataset.component = comp.id;
    const where = (comp.selected || comp.matches?.[0] || "").split("/").pop();
    const text = {
      selected: `in use: ${where}`,
      present: `found: ${where}`,
      missing: "missing — download it below",
      optional: "optional (built into most checkpoints)",
    }[state];
    li.textContent = `${{ selected: "✓", present: "✓", missing: "✗", optional: "○" }[state]} ${comp.label} (${comp.flag}) — ${text}`;
    if (state === "missing") missing.push(comp);
    // v1.5.9f: missing rows get Download; present/in-use rows with more than one variant get a version switcher.
    const variants = componentCatalogue?.[comp.id]?.variants || [];
    if (state === "missing" || (state !== "optional" && variants.length > 1)) {
      li.append(" ", downloadControl(comp, state));
    }
    list.append(li);
  });
  box.append(list);
  const downloadable = missing.filter((comp) => comp.downloadable && componentCatalogue?.[comp.id]);
  if (downloadable.length > 1) {
    const all = el("button", "btn btn-accent-outline btn-compact sd-download-all", "Download all missing");
    all.type = "button";
    all.addEventListener("click", () => downloadable.forEach((comp) => startDownload(comp.id, chosenVariantId(comp))));
    box.append(all);
  }
  if (missing.length) {
    box.append(el("small", "hint", `This model can't run until ${missing.map((c) => c.label).join(" and ")} ${missing.length > 1 ? "are" : "is"} downloaded. Downloads go to your models folder and are wired up automatically.`));
  }
}

function variantMatchesPath(variant, path) {
  if (!variant || !path) return false;
  if (variant.path && variant.path === path) return true;
  const name = variant.filename || String(variant.file || "").split("/").pop() || "";
  return Boolean(name) && path.split(/[/\\]/).pop() === name;
}

function defaultVariant(cid, comp) {
  const variants = componentCatalogue?.[cid]?.variants || [];
  const chosen = componentVariantChoice[cid];
  if (chosen) {
    const picked = variants.find((v) => v.id === chosen);
    if (picked) return picked;
  }
  const wired = comp?.selected || comp?.matches?.[0] || "";
  const fromDisk = variants.find((v) => variantMatchesPath(v, wired));
  if (fromDisk) return fromDisk;
  return variants.find((v) => v.default) || variants[0] || null;
}

function chosenVariantId(comp) {
  return componentVariantChoice[comp.id] || defaultVariant(comp.id, comp)?.id || "";
}

function loadComponentCatalogue(force = false) {
  if (force) componentCataloguePromise = null;
  if (!componentCataloguePromise) {
    componentCataloguePromise = ctx.api("/api/diffusion/components")
      .then((data) => { componentCatalogue = data?.components || {}; return componentCatalogue; })
      .catch(() => { componentCataloguePromise = null; return null; });
  }
  return componentCataloguePromise;
}

function downloadControl(comp) {
  const wrap = el("span", "sd-download");
  const entry = componentCatalogue?.[comp.id];
  if (!entry) {
    wrap.append(el("small", "hint", comp.downloadable ? "Loading downloads…" : "no verified download — add the file to your models folder"));
    return wrap;
  }
  const job = componentJobs[comp.id];
  if (job && ["starting", "queued", "downloading", "finalising"].includes(job.status)) {
    wrap.append(el("span", "pill sd-download-progress", job.status === "starting" ? "Starting…" : job.status === "finalising" ? "Finishing… (verifying and moving into place)" : `Downloading ${Math.round(Number(job.percent) || 0)}%`));
    return wrap;
  }
  if (entry.variants.length > 1) {
    const select = el("select", "sd-variant-select");
    select.setAttribute("aria-label", `${comp.label} version`);
    entry.variants.forEach((variant) => {
      const option = el("option");
      option.value = variant.id;
      let mark = "";
      if (variantMatchesPath(variant, comp.selected)) mark = " — in use";
      else if (variant.present) mark = " — on disk";
      option.textContent = `${variant.label} · ${variant.size_human}${mark}`;
      select.append(option);
    });
    select.value = defaultVariant(comp.id, comp)?.id || "";
    select.addEventListener("click", (event) => event.stopPropagation());
    select.addEventListener("change", () => {
      componentVariantChoice[comp.id] = select.value;
      const picked = entry.variants.find((v) => v.id === select.value);
      // An already-downloaded version is wired straight into the built-in engine.
      if (picked?.present && picked.path) {
        wireCompanion(comp.id, picked.path);
        return;
      }
      renderRequirements();
    });
    wrap.append(select);
  }
  const variant = defaultVariant(comp.id, comp);
  const alreadyWired = variant && variantMatchesPath(variant, comp.selected);
  if (variant?.present && alreadyWired) {
    wrap.append(el("span", "hint sd-version-in-use", "In use"));
  } else if (!variant?.present) {
    const btn = el("button", "btn btn-accent btn-compact sd-download-btn", `Download (${variant?.size_human || "?"})`);
    btn.type = "button";
    btn.dataset.component = comp.id;
    btn.title = variant ? `${variant.repo}/${variant.file}${variant.note ? ` — ${variant.note}` : ""}` : "";
    btn.addEventListener("click", () => startDownload(comp.id, variant?.id || ""));
    if (job?.status === "error") wrap.append(el("small", "hint sd-download-error", `${job.error || "Download failed"} — try again. `));
    wrap.append(btn);
    if (variant?.note) wrap.append(el("small", "hint sd-download-note", variant.note));
  }
  (entry.variants || []).forEach((unused) => {
    if (!unused.present || !unused.path) return;
    if (variantMatchesPath(unused, comp.selected)) return;
    const link = el("button", "btn btn-ghost btn-compact sd-delete-unused", `Delete unused ${unused.filename} (${unused.size_human})`);
    link.type = "button";
    link.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      deleteUnusedVariant(comp.id, unused);
    });
    wrap.append(link);
  });
  return wrap;
}

async function deleteUnusedVariant(cid, variant) {
  const name = variant.filename || "this file";
  if (!window.confirm(`Delete ${name} (${variant.size_human})?\n\nThe version in use will be kept.`)) return;
  try {
    await ctx.api("/api/diffusion/components/delete", { method: "POST", body: JSON.stringify({ component: cid, variant: variant.id }) });
    toast(`Deleted ${name}.`, "success");
    await loadComponentCatalogue(true);
    await loadImageModels();
  } catch (error) {
    toast(error.message || "Could not delete that file.", "error");
  }
}

async function startDownload(cid, variant) {
  const current = componentJobs[cid];
  if (current && ["starting", "queued", "downloading", "finalising"].includes(current.status)) return;
  const variantId = variant || componentVariantChoice[cid] || "";
  componentJobs[cid] = { status: "starting", percent: 0 };
  renderRequirements();
  try {
    const data = await ctx.api("/api/diffusion/components/download", { method: "POST", body: JSON.stringify({ component: cid, variant: variantId }) });
    if (data?.already_present) {
      componentJobs[cid] = { status: "completed", percent: 100 };
      await wireCompanion(cid, data.path);
      return;
    }
    componentJobs[cid] = { ...(data?.download || {}), variant: data?.variant || variantId };
    toast(`Downloading ${data.label || cid}…`, "info", data?.download?.basename || "");
    pollDownload(cid);
  } catch (error) {
    componentJobs[cid] = { status: "error", error: error.message };
    renderRequirements();
  }
}

async function pollDownload(cid) {
  const job = componentJobs[cid];
  if (!job?.id) return;
  try {
    const data = await ctx.api(`/api/marketplace/downloads/${encodeURIComponent(job.id)}`);
    componentJobs[cid] = { ...job, ...(data?.download || {}) };
    const next = componentJobs[cid];
    if (next.status === "completed") {
      toast(`${componentCatalogue?.[cid]?.label || cid} downloaded.`, "success");
      await wireCompanion(cid, next.dest_path);
      return;
    }
    if (["error", "canceled"].includes(next.status)) {
      next.status = "error";
      renderRequirements();
      return;
    }
  } catch {
    /* keep polling */
  }
  const live = document.querySelector(`#image-model-reqs [data-component="${CSS.escape(cid)}"] .sd-download-progress`);
  if (live) live.textContent = `Downloading ${Math.round(Number(componentJobs[cid]?.percent) || 0)}%`;
  else renderRequirements();
  setTimeout(() => pollDownload(cid), 1500);
}

/** Wire a specific companion file into the built-in image engine (keeps the other slots). */
async function wireCompanion(cid, path) {
  const model = selectedModel();
  try {
    if (path && model?.current) {
      await ctx.api("/api/media/image-model/companion", { method: "POST", body: JSON.stringify({ component: cid, path }) });
    } else if (path && model && !model.current) {
      // Not the in-use model yet: remember the pick and apply it when they click Use this model.
      componentVariantChoice[cid] = componentVariantChoice[cid] || defaultVariant(cid, model.components?.find((c) => c.id === cid))?.id;
    }
    await loadComponentCatalogue(true);
    if (model?.current) await loadImageModels();
    else if (model && path && !model.current) {
      // Refresh catalogue present flags; keep the selected (not in-use) model.
      const keep = model.path;
      await loadImageModels();
      const select = $("image-model-select");
      if (select && keep) select.value = keep;
      renderRequirements();
    } else {
      await loadImageModels();
    }
  } catch (error) {
    toast(error.message || "Could not use that version.", "error");
    await loadImageModels();
  }
}

async function loadImageModels() {
  try {
    if (!componentCatalogue || !componentCataloguePromise) {
      loadComponentCatalogue().then(() => { if ($("image-model-reqs")) renderRequirements(); }).catch(() => {});
    }
    imageModels = (await ctx.api("/api/media/image-models")) || imageModels;
    renderModelSelect();
    renderOptionModelSelects();
    const served = imageModels.served_by;
    if (imageModels.notice) {
      // v1.5.9: the saved image model is a video model — say what is used instead.
      setText("image-model-status", imageModels.notice, "error");
    } else {
      setText("image-model-status", served
        ? `Images are being served by ${served.name || served.id} right now; this picker sets the built-in engine used when no image server is running.`
        : "", served ? "" : "");
    }
  } catch (error) {
    setText("image-model-status", error.message || "Could not list image models.", "error");
  }
}

function chosenCompanionOverrides() {
  const model = selectedModel();
  const out = {};
  (model?.components || []).forEach((comp) => {
    const key = comp.config_key;
    const variant = defaultVariant(comp.id, comp);
    if (key && variant?.present && variant.path) out[key] = variant.path;
  });
  return out;
}

async function useModel(path, { quiet = false } = {}) {
  if (!path) return;
  const btn = $("image-model-use");
  if (btn) btn.disabled = true;
  try {
    const data = await ctx.api("/api/media/image-model", { method: "POST", body: JSON.stringify({ model: path, ...chosenCompanionOverrides() }) });
    imageModels = data;
    renderModelSelect();
    const name = path.split("/").pop();
    const msg = data.missing?.length
      ? `${name} selected. Still missing: ${data.missing.join(", ")} — use the Download buttons.`
      : `${name} is now the image model${data.filled?.length ? ` (with ${data.filled.join(", ")})` : ""}.`;
    setText("image-model-status", msg, data.missing?.length ? "error" : "ok");
    if (!quiet) toast(data.missing?.length ? "Model selected — files still missing." : "Image model updated.", data.missing?.length ? "info" : "success");
    ctx.refreshEngines();
  } catch (error) {
    setText("image-model-status", error.message || "Could not use that model.", "error");
  } finally {
    if (btn) btn.disabled = !selectedModel();
  }
}

/* ------------------------------------------------------------------------------------------ */
/* Piper voice upload                                                                          */
/* ------------------------------------------------------------------------------------------ */
export function validateVoiceFiles(onnx, json) {
  if (!onnx) return "Choose the voice's .onnx file.";
  if (!/\.onnx$/i.test(onnx.name)) return "The voice model must be a .onnx file.";
  if (!json) return "Choose the matching .onnx.json config file.";
  if (!/\.json$/i.test(json.name)) return "The voice config must be the .onnx.json file.";
  const stem = onnx.name.replace(/\.onnx$/i, "");
  const cfgStem = json.name.replace(/\.onnx\.json$/i, "").replace(/\.json$/i, "");
  if (cfgStem !== stem && json.name.toLowerCase() !== "config.json") {
    return `The config (${json.name}) doesn't match the voice (${onnx.name}). Use ${stem}.onnx.json.`;
  }
  if (onnx.size < 256 * 1024) return "That .onnx file is too small to be a Piper voice.";
  if (onnx.size > 400 * 1024 * 1024) return "That .onnx file is over 400 MB.";
  return "";
}

async function uploadVoice() {
  const onnx = $("voice-upload-onnx")?.files?.[0];
  const json = $("voice-upload-json")?.files?.[0];
  const problem = validateVoiceFiles(onnx, json);
  if (problem) {
    setText("voice-upload-status", problem, "error");
    return;
  }
  const btn = $("voice-upload-btn");
  const bar = $("voice-upload-progress");
  if (btn) btn.disabled = true;
  let uploadId = "";
  try {
    const config = await json.text();
    const start = await ctx.api("/api/engines/tts/voices/upload", {
      method: "POST",
      body: JSON.stringify({ filename: onnx.name, size: onnx.size, config, overwrite: Boolean($("voice-upload-overwrite")?.checked) }),
    });
    uploadId = start.upload_id;
    if (bar) {
      bar.hidden = false;
      bar.value = 0;
    }
    const chunk = Number(start.chunk_size) || CHUNK;
    for (let offset = 0; offset < onnx.size; offset += chunk) {
      const blob = onnx.slice(offset, Math.min(onnx.size, offset + chunk));
      await ctx.api(`/api/engines/tts/voices/upload/${encodeURIComponent(uploadId)}?offset=${offset}`, {
        method: "PUT",
        headers: { "Content-Type": "application/octet-stream" },
        body: blob,
      });
      const pct = Math.round((Math.min(onnx.size, offset + chunk) / onnx.size) * 100);
      if (bar) bar.value = pct;
      setText("voice-upload-status", `Uploading ${start.name}… ${pct}%`);
    }
    const done = await ctx.api(`/api/engines/tts/voices/upload/${encodeURIComponent(uploadId)}/finish`, {
      method: "POST",
      body: JSON.stringify({ activate: Boolean($("voice-upload-activate")?.checked) }),
    });
    setText("voice-upload-status", done.message || "Voice uploaded.", "ok");
    toast(done.message || "Voice uploaded.", "success");
    $("voice-upload-onnx").value = "";
    $("voice-upload-json").value = "";
    renderCustomVoices(done);
    ctx.refreshEngines();
  } catch (error) {
    setText("voice-upload-status", error.message || "Upload failed.", "error");
    if (uploadId) ctx.api(`/api/engines/tts/voices/upload/${encodeURIComponent(uploadId)}`, { method: "DELETE" }).catch(() => {});
  } finally {
    if (btn) btn.disabled = false;
    if (bar) bar.hidden = true;
  }
}

function renderCustomVoices(payload) {
  const list = $("custom-voice-list");
  if (!list) return;
  list.replaceChildren();
  const voices = (payload?.voices || []).filter((voice) => voice.local);
  if (!voices.length) {
    list.append(el("li", "hint", "No uploaded voices yet."));
    return;
  }
  voices.forEach((voice) => {
    const li = el("li", "custom-voice");
    li.append(el("span", "", `${voice.label}${voice.uploaded ? " · uploaded" : ""}${voice.active ? " · active" : ""}`));
    if (voice.has_config === false) li.append(" ", el("span", "pill", "no .onnx.json"));
    const del = el("button", "btn btn-ghost btn-compact", "Delete");
    del.type = "button";
    del.addEventListener("click", async () => {
      if (!window.confirm(`Delete the voice “${voice.label}” (${voice.filename})? This removes the .onnx and .onnx.json files.`)) return;
      try {
        renderCustomVoices(await ctx.api(`/api/engines/tts/voices/${encodeURIComponent(voice.id)}`, { method: "DELETE" }));
        toast("Voice deleted.", "success");
        ctx.refreshEngines();
      } catch (error) {
        toast(error.message || "Could not delete the voice.", "error");
      }
    });
    li.append(" ", del);
    list.append(li);
  });
}

async function loadCustomVoices() {
  try {
    renderCustomVoices(await ctx.api("/api/engines/tts/voices"));
  } catch {
    /* optional */
  }
}

/* ------------------------------------------------------------------------------------------ */
/* Settings → Generated Content                                                                */
/* ------------------------------------------------------------------------------------------ */
function renderGenerated(usage) {
  const box = $("generated-usage");
  if (!box || !usage) return;
  box.replaceChildren();
  const table = el("table", "generated-table");
  const head = el("tr");
  ["Type", "Items", "Size", ""].forEach((label) => head.append(el("th", "", label)));
  table.append(head);
  Object.entries(usage.categories || {}).forEach(([cat, info]) => {
    const row = el("tr");
    row.append(el("td", "", info.label), el("td", "", String(info.count)), el("td", "", formatBytes(info.bytes)));
    const cell = el("td");
    const clear = el("button", "btn btn-ghost btn-compact", "Clear");
    clear.type = "button";
    clear.disabled = !info.count;
    clear.dataset.generatedClear = cat;
    clear.addEventListener("click", () => clearGenerated(cat, info.label));
    cell.append(clear);
    row.append(cell);
    table.append(row);
  });
  box.append(table);
  const limit = usage.limit_bytes ? ` of ${formatBytes(usage.limit_bytes)}` : " (no size limit)";
  const age = usage.max_age_days ? `; items older than ${usage.max_age_days} days are deleted` : "; kept until you clear them";
  const meter = el("p", "hint", `Using ${formatBytes(usage.total_bytes)}${limit} in ${usage.total_count} item${usage.total_count === 1 ? "" : "s"}${age}. Folder: ${usage.root}`);
  box.append(meter);
  if (usage.limit_bytes) {
    const bar = el("progress", "generated-meter");
    bar.max = usage.limit_bytes;
    bar.value = Math.min(usage.total_bytes, usage.limit_bytes);
    bar.setAttribute("aria-label", "Generated content size");
    box.append(bar);
  }
}

function renderRecent(items) {
  const box = $("generated-recent");
  if (!box) return;
  box.replaceChildren();
  (items || []).slice(0, 12).forEach((item) => {
    const link = el("a", "generated-thumb");
    link.href = item.url;
    link.target = "_blank";
    link.rel = "noopener";
    link.title = item.meta?.prompt || item.name;
    const img = el("img");
    img.src = item.url;
    img.alt = item.meta?.prompt ? `Generated: ${item.meta.prompt.slice(0, 80)}` : item.name;
    img.loading = "lazy";
    link.append(img);
    box.append(link);
  });
}

async function loadGenerated() {
  try {
    renderGenerated(await ctx.api("/api/media/generated"));
    const recent = await ctx.api("/api/media/generated/recent?category=images&limit=12");
    renderRecent(recent?.items);
  } catch {
    /* optional */
  }
}

async function clearGenerated(category, label) {
  const what = category ? label.toLowerCase() : "all generated content";
  if (!window.confirm(`Delete ${what}? This can't be undone.`)) return;
  try {
    const data = await ctx.api("/api/media/generated/clear", { method: "POST", body: JSON.stringify(category ? { category } : {}) });
    setText("generated-status", `Deleted ${data.removed} item${data.removed === 1 ? "" : "s"} (${formatBytes(data.freed_bytes)}).`, "ok");
    renderGenerated(data.usage);
    loadGenerated();
  } catch (error) {
    setText("generated-status", error.message || "Could not clear.", "error");
  }
}

async function saveGeneratedSettings() {
  const patch = {
    generated_max_mb: Number($("generated-max-mb")?.value || 0),
    generated_max_age_days: Number($("generated-max-age")?.value || 0),
    save_generated: Boolean($("generated-save")?.checked),
    save_api_generated: Boolean($("generated-save-api")?.checked),
  };
  await saveMediaSettings(patch, "Generated content settings saved.");
  loadGenerated();
}

async function purgeNow() {
  try {
    const data = await ctx.api("/api/media/generated/purge", { method: "POST" });
    setText("generated-status", data.removed ? `Purged ${data.removed} item${data.removed === 1 ? "" : "s"} (${formatBytes(data.freed_bytes)}).` : "Nothing to purge — everything is within your limits.", "ok");
    renderGenerated(data.usage);
    loadGenerated();
  } catch (error) {
    setText("generated-status", error.message || "Purge failed.", "error");
  }
}

/* ------------------------------------------------------------------------------------------ */
function bind() {
  document.querySelectorAll('input[name="image-prompt-mode"]').forEach((radio) => radio.addEventListener("change", () => {
    persistOptions("txt2img");
    applyPromptModeUi();
    saveMediaSettings({ prompt_mode: radio.value });
  }));
  $("image-enhance-enabled")?.addEventListener("change", (event) => {
    applyPromptModeUi();
    saveMediaSettings({ enhance_enabled: event.target.checked }, event.target.checked ? "Prompt enhancement on." : "Prompt enhancement off — prompts are sent unchanged.");
  });
  ["txt2img", "img2img"].forEach((kind) => {
    const modal = $(`${kind}-options-modal`);
    modal?.querySelectorAll("input, select, textarea").forEach((field) => {
      field.addEventListener("change", () => persistOptions(kind));
      field.addEventListener("input", () => persistOptions(kind));
    });
    $(`${kind}-cfg`)?.addEventListener("input", (event) => syncCfgReadout(event.target, `${kind}-cfg-readout`));
    $(`${kind}-model`)?.addEventListener("change", () => saveOptionModel(kind));
    $(`${kind}-cpu-offload-size`)?.addEventListener("change", () => {
      persistOptions(kind);
      saveMediaSettings({ [`${kind}_cpu_offload_size`]: imageOptions[kind].cpuOffloadSize || "off" });
    });
  });
  $("image-api-prompt-mode")?.addEventListener("change", (event) => saveMediaSettings({ api_prompt_mode: event.target.value }, "API prompt mode saved."));
  $("image-timeout")?.addEventListener("change", (event) => {
    const value = Number(event.target.value);
    const seconds = Number.isFinite(value) ? Math.max(0, Math.min(7200, Math.round(value))) : 5400;
    event.target.value = String(seconds);
    saveMediaSettings({ image_timeout_seconds: seconds }, seconds ? `Image timeout set to ${seconds}s.` : "Image timeout: wait as long as it takes.");
  });
  $("image-gpu")?.addEventListener("change", (event) => {
    const value = String(event.target.value || "auto");
    saveMediaSettings({ image_gpu: value }, value === "auto" ? "Image GPU: Auto (most free VRAM)." : `Image GPU: GPU ${value}.`);
  });
  $("image-vae-mode")?.addEventListener("change", (event) => {
    const value = String(event.target.value || "auto");
    const labels = { auto: "Auto", gpu: "GPU", cpu: "CPU" };
    saveMediaSettings({ image_vae_mode: value }, `VAE device: ${labels[value] || value}.`);
  });
  $("image-vae-cpu-threshold")?.addEventListener("change", (event) => {
    const raw = Number(event.target.value);
    const gb = Number.isFinite(raw) ? Math.max(0, Math.min(32, Math.round(raw * 2) / 2)) : 3;
    event.target.value = String(gb);
    saveMediaSettings({ image_vae_cpu_threshold_gb: gb }, `Low-VRAM VAE cutoff set to ${gb} GB.`);
  });
  $("image-enhance-btn")?.addEventListener("click", () => rewritePrompt());
  $("image-test-btn")?.addEventListener("click", () => generateImage());
  $("txt2img-options-btn")?.addEventListener("click", () => openImageOptions("txt2img"));
  $("img2img-options-btn")?.addEventListener("click", () => openImageOptions("img2img"));
  $("txt2img-options-modal")?.addEventListener("click", (event) => {
    if (event.target.closest("[data-close-txt2img-options]")) closeImageOptions("txt2img");
  });
  $("img2img-options-modal")?.addEventListener("click", (event) => {
    if (event.target.closest("[data-close-img2img-options]")) closeImageOptions("img2img");
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeOpenImageOptions();
  });
  $("img2img-file")?.addEventListener("change", () => pickInitImage().catch((error) => setText("image-test-result", error.message, "error")));
  $("img2img-clear")?.addEventListener("click", () => clearInitImage());
  $("img2img-strength")?.addEventListener("input", (event) => {
    setText("img2img-strength-readout", Number(event.target.value).toFixed(2));
    persistOptions("img2img");
  });
  $("img2img-match-aspect")?.addEventListener("change", () => {
    applyImg2imgSizeUi();
    persistOptions("img2img");
  });
  document.querySelectorAll("[data-strength-preset]").forEach((btn) => {
    btn.addEventListener("click", () => setStrength(btn.dataset.strengthPreset));
  });
  $("image-model-select")?.addEventListener("change", () => { renderRequirements(); applyArchitectureHints(); });
  $("image-model-use")?.addEventListener("click", () => useModel($("image-model-select")?.value));
  $("image-model-refresh")?.addEventListener("click", () => loadImageModels());
  $("voice-upload-btn")?.addEventListener("click", () => uploadVoice());
  $("voice-upload-box")?.addEventListener("toggle", (event) => { if (event.target.open) loadCustomVoices(); });
  $("generated-refresh")?.addEventListener("click", () => loadGenerated());
  $("generated-save-settings")?.addEventListener("click", () => saveGeneratedSettings());
  $("generated-purge")?.addEventListener("click", () => purgeNow());
  $("generated-clear-all")?.addEventListener("click", () => clearGenerated(null, "all"));
}

export function loadMediaLibrary() {
  return loadImageModels();
}

export function initMedia(nextCtx) {
  ctx = { ...ctx, ...(nextCtx || {}) };
  if (!bound) {
    bound = true;
    bind();
  }
  writeOptionsToForm("txt2img");
  writeOptionsToForm("img2img");
  loadMediaSettings();
  loadGenerated();
  loadCustomVoices();
  initLoras({ api: ctx.api, toast: (msg, kind = "info") => toast(msg, kind) });
}
