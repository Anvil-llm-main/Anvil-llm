/* Anvil-LLM v1.5.3a — Stage 4a UI: in-flight requests, dynamic model switching, Home Assistant
   MQTT, SSL/TLS, GGUF-Radar updates + Anvil-LLM rollback readout, and per-engine
   "Install & Configure" add-on buttons. No inline scripts (CSP: script-src 'self'). */

import { TELEMETRY_POLL_MS } from "./telemetry_config.js";

let ctx = {
  api: async () => null,
  showToast: () => {},
  getServers: () => [],
  getModels: () => [],
  isPro: () => false,
  refreshEngines: () => {},
};
let bound = false;
let inflightTimer = null;
let lastInflight = [];
let overviewData = null;

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function toast(message, kind = "info", detail = "", options = { notify: false }) {
  ctx.showToast(message, kind, detail, options);
}

function setText(id, text) {
  const node = $(id);
  if (node) node.textContent = text;
}

function fmtElapsed(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  if (s < 60) return `${s.toFixed(1)}s`;
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

/* ------------------------------------------------------------------------------------------ */
/* In-flight requests dropdown (Token Throughput card)                                         */
/* ------------------------------------------------------------------------------------------ */
export function renderInflight(requests) {
  lastInflight = Array.isArray(requests) ? requests : [];
  const list = $("inflight-list");
  const empty = $("inflight-empty");
  const toggle = $("inflight-toggle");
  if (toggle) toggle.classList.toggle("has-requests", lastInflight.length > 0);
  if (!list) return;
  list.replaceChildren();
  lastInflight.forEach((req) => {
    const item = el("li", `inflight-item inflight-item--${req.state || "running"}`);
    const top = el("div", "inflight-row");
    top.append(el("span", "inflight-id", String(req.id || "").slice(0, 10)));
    top.append(el("strong", "inflight-model", req.model || "—"));
    top.append(el("span", `pill inflight-state${req.state === "generating" ? " is-live" : ""}`, req.state || "running"));
    const meta = el("div", "inflight-meta");
    const isImage = req.kind === "image" || String(req.path || "").includes("/images");
    const parts = isImage
      ? [
          req.instance ? `on ${req.instance}` : null,
          req.client ? `client ${req.client}` : null,
          req.size || null,
          Number(req.steps) > 0 ? `${req.steps} steps` : null,
          fmtElapsed(req.elapsed_s),
        ].filter(Boolean)
      : [
          (req.placement || req.instance) ? `on ${req.placement || req.instance}` : null,
          req.client ? `client ${req.client}` : null,
          `${Number(req.tokens) || 0} tok`,
          fmtElapsed(req.elapsed_s),
          `${(Number(req.tps) || 0).toFixed(1)} tok/s`,
          req.stream ? "stream" : null,
        ].filter(Boolean);
    meta.textContent = parts.join(" · ");
    item.append(top, meta);
    list.append(item);
  });
  if (empty) empty.hidden = lastInflight.length > 0;
  setText("inflight-summary", lastInflight.length ? `${lastInflight.length} live` : "Live");
}

function setInflightOpen(open) {
  const panel = $("inflight-panel");
  const toggle = $("inflight-toggle");
  if (!panel || !toggle) return;
  panel.hidden = !open;
  toggle.setAttribute("aria-expanded", open ? "true" : "false");
  $("inflight-accordion")?.classList.toggle("is-open", open);
  clearInterval(inflightTimer);
  if (open) {
    pollInflight();
    inflightTimer = setInterval(() => {
      if (document.visibilityState === "visible") pollInflight();
    }, TELEMETRY_POLL_MS);
  }
}

async function pollInflight() {
  try {
    const data = await ctx.api("/api/requests/active");
    renderInflight(data?.requests || []);
  } catch {
    /* telemetry still updates the list */
  }
}

function bindInflight() {
  $("inflight-toggle")?.addEventListener("click", (event) => {
    event.stopPropagation();
    setInflightOpen($("inflight-panel")?.hidden !== false);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && $("inflight-panel") && !$("inflight-panel").hidden) pollInflight();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && $("inflight-panel") && !$("inflight-panel").hidden) setInflightOpen(false);
  });
  window.addEventListener("anvil:throughput", (event) => {
    const tp = event.detail || {};
    if (Array.isArray(tp.requests)) renderInflight(tp.requests);
  });
  renderInflight([]);
}

/* ------------------------------------------------------------------------------------------ */
/* Dynamic model switching                                                                     */
/* ------------------------------------------------------------------------------------------ */
let switchState = null;

function fillSelect(select, options, current, placeholder) {
  if (!select) return;
  const keep = current ?? select.value;
  select.replaceChildren();
  if (placeholder) select.append(new Option(placeholder, ""));
  options.forEach(([value, label]) => select.append(new Option(label, value)));
  select.value = options.some(([value]) => value === keep) ? keep : "";
}

function applySwitching(data) {
  if (!data) return;
  switchState = data;
  const pill = $("switch-state-pill");
  if (pill) {
    pill.textContent = !data.pro ? "Pro feature" : data.enabled ? "On" : "Off";
    pill.classList.toggle("is-live", Boolean(data.pro && data.enabled));
    pill.classList.remove("is-running");
  }
  const set = (id, fn) => {
    const node = $(id);
    if (node && document.activeElement !== node) fn(node);
  };
  set("switch-enabled", (n) => { n.checked = Boolean(data.enabled); n.disabled = !data.pro; });
  set("switch-default-ctx", (n) => { n.value = data.default_ctx ?? 0; });
  set("switch-max-loaded", (n) => { n.value = data.max_loaded ?? 0; });
  set("switch-headroom", (n) => { n.value = data.memory_headroom_mb ?? 1024; });
  set("switch-keepalive", (n) => { n.value = data.keepalive_seconds ?? 5; });
  set("switch-timeout", (n) => { n.value = data.timeout_seconds ?? 600; });
  set("switch-lru", (n) => { n.checked = data.lru_evict !== false; });
  set("switch-memcheck", (n) => { n.checked = data.memory_check !== false; });
  $("switching-card")?.classList.toggle("is-locked", !data.pro);

  const servers = ctx.getServers() || [];
  const serverName = (id) => servers.find((s) => s.id === id)?.name || id;
  const clients = $("switch-clients");
  if (clients) {
    clients.replaceChildren();
    (data.client_defaults || []).forEach((item) => {
      const li = el("li", "switch-item");
      const label = { client: "Client", user_agent: "User-Agent", ip: "IP" }[item.match_type] || item.match_type;
      const desc = [
        item.model ? `model ${String(item.model).split("/").pop()}` : null,
        item.ctx_size ? `ctx ${item.ctx_size}` : null,
        item.server_id ? `on ${serverName(item.server_id)}` : null,
      ].filter(Boolean).join(" · ");
      li.append(el("span", "switch-item-text", `${label} “${item.pattern}” → ${desc}`));
      const del = el("button", "btn btn-ghost btn-compact", "Remove");
      del.type = "button";
      del.addEventListener("click", async () => {
        try {
          const res = await ctx.api(`/api/switching/clients/${encodeURIComponent(item.id)}`, { method: "DELETE" });
          applySwitching({ ...switchState, client_defaults: res.client_defaults || [] });
        } catch (error) {
          toast(error.message || "Could not remove the default.", "error");
        }
      });
      li.append(del);
      clients.append(li);
    });
    if (!clients.childElementCount) clients.append(el("li", "switch-empty hint", "No client defaults yet."));
  }
  const hooks = $("switch-webhooks");
  if (hooks) {
    hooks.replaceChildren();
    (data.webhooks || []).forEach((hook, index) => {
      const li = el("li", "switch-item");
      li.append(el("span", "switch-item-text mono-wrap", hook.url));
      const del = el("button", "btn btn-ghost btn-compact", "Remove");
      del.type = "button";
      del.addEventListener("click", () => {
        const next = (switchState.webhooks || []).filter((_, i) => i !== index);
        saveSwitching({ webhooks: next });
      });
      li.append(del);
      hooks.append(li);
    });
    if (!hooks.childElementCount) hooks.append(el("li", "switch-empty hint", "No webhooks."));
  }
  const models = ctx.getModels() || [];
  fillSelect($("switch-client-model"), models.map((m) => [m.path || m.name, m.name || m.filename || m.path]), null, "— none —");
  fillSelect($("switch-client-server"), servers.map((s) => [s.id, `${s.name} · :${s.port}`]), null, "Any");
}

async function loadSwitching() {
  try {
    applySwitching(await ctx.api("/api/switching"));
  } catch {
    /* optional */
  }
}

async function saveSwitching(patch) {
  try {
    const data = await ctx.api("/api/switching", { method: "POST", body: JSON.stringify(patch) });
    applySwitching({ ...switchState, ...data });
    setText("switch-status", "Saved.");
    return true;
  } catch (error) {
    setText("switch-status", error.message || "Could not save.");
    toast(error.message || "Could not save switching settings.", "error");
    return false;
  }
}

function bindSwitching() {
  $("switch-save")?.addEventListener("click", () => {
    const num = (id) => Number($(id)?.value || 0);
    saveSwitching({
      enabled: $("switch-enabled")?.checked || false,
      default_ctx: num("switch-default-ctx"),
      max_loaded: num("switch-max-loaded"),
      memory_headroom_mb: num("switch-headroom"),
      keepalive_seconds: Math.max(1, num("switch-keepalive") || 5),
      timeout_seconds: Math.max(10, num("switch-timeout") || 600),
      lru_evict: $("switch-lru")?.checked !== false,
      memory_check: $("switch-memcheck")?.checked !== false,
    }).then((ok) => ok && toast("Switching settings saved.", "success"));
  });
  $("switch-client-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const body = {
      match_type: $("switch-client-type").value,
      pattern: $("switch-client-pattern").value.trim(),
      model: $("switch-client-model").value,
      ctx_size: Number($("switch-client-ctx").value || 0),
      server_id: $("switch-client-server").value,
    };
    try {
      const res = await ctx.api("/api/switching/clients", { method: "POST", body: JSON.stringify(body) });
      applySwitching({ ...switchState, client_defaults: res.client_defaults || [] });
      $("switch-client-pattern").value = "";
      toast("Client default added.", "success");
    } catch (error) {
      toast(error.message || "Could not add the client default.", "error");
    }
  });
  $("switch-webhook-add")?.addEventListener("click", () => {
    const url = $("switch-webhook-url")?.value.trim();
    if (!url) return;
    saveSwitching({ webhooks: [...(switchState?.webhooks || []), { url }] }).then((ok) => {
      if (ok) $("switch-webhook-url").value = "";
    });
  });
  $("switch-webhook-test")?.addEventListener("click", async () => {
    const url = $("switch-webhook-url")?.value.trim() || switchState?.webhooks?.[0]?.url;
    if (!url) {
      setText("switch-status", "Enter a webhook URL to test.");
      return;
    }
    setText("switch-status", "Sending test event…");
    try {
      const res = await ctx.api("/api/switching/webhooks/test", { method: "POST", body: JSON.stringify({ url }) });
      setText("switch-status", `Test delivered · HTTP ${res.status_code}${res.elapsed_ms ? ` · ${res.elapsed_ms} ms` : ""}`);
    } catch (error) {
      setText("switch-status", error.message || "Webhook test failed.");
    }
  });
}

/* ------------------------------------------------------------------------------------------ */
/* Home Assistant MQTT                                                                         */
/* ------------------------------------------------------------------------------------------ */
function applyMqtt(data) {
  if (!data) return;
  const st = data.status || {};
  const pill = $("mqtt-state-pill");
  if (pill) {
    pill.textContent = !data.enabled ? "Off" : st.connected ? "Connected" : st.last_error ? "Error" : "Connecting…";
    pill.classList.toggle("is-live", Boolean(data.enabled && st.connected));
    pill.classList.remove("is-running");
  }
  const set = (id, value, prop = "value") => {
    const node = $(id);
    if (node && document.activeElement !== node) node[prop] = value;
  };
  set("mqtt-enabled", Boolean(data.enabled), "checked");
  set("mqtt-host", data.host || "");
  set("mqtt-port", data.port || 1883);
  set("mqtt-username", data.username || "");
  set("mqtt-base-topic", data.base_topic || "anvil_llm");
  set("mqtt-node-id", data.node_id || "anvil_llm");
  set("mqtt-discovery-prefix", data.discovery_prefix || "homeassistant");
  set("mqtt-interval", data.interval || 15);
  set("mqtt-tls", Boolean(data.tls), "checked");
  const pw = $("mqtt-password");
  if (pw) pw.placeholder = data.has_password ? "•••••• (saved — leave blank to keep)" : "optional";
  const parts = [];
  if (data.enabled && st.connected) parts.push(`Connected to ${st.broker}`);
  if (st.last_publish) parts.push(`last publish ${new Date(st.last_publish * 1000).toLocaleTimeString()}`);
  if (st.last_error && data.enabled) parts.push(`Last error: ${st.last_error}`);
  setText("mqtt-status", parts.join(" · "));
}

function mqttForm() {
  const body = {
    enabled: $("mqtt-enabled")?.checked || false,
    host: $("mqtt-host")?.value.trim() || "",
    port: Number($("mqtt-port")?.value || 1883),
    username: $("mqtt-username")?.value || "",
    base_topic: $("mqtt-base-topic")?.value.trim() || "anvil_llm",
    node_id: $("mqtt-node-id")?.value.trim() || "anvil_llm",
    discovery_prefix: $("mqtt-discovery-prefix")?.value.trim() || "homeassistant",
    interval: Number($("mqtt-interval")?.value || 15),
    tls: $("mqtt-tls")?.checked || false,
  };
  const pw = $("mqtt-password")?.value || "";
  if (pw) body.password = pw;
  return body;
}

async function loadMqtt() {
  try {
    applyMqtt(await ctx.api("/api/mqtt"));
  } catch {
    /* optional */
  }
}

function bindMqtt() {
  $("mqtt-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      const data = await ctx.api("/api/mqtt", { method: "POST", body: JSON.stringify(mqttForm()) });
      if ($("mqtt-password")) $("mqtt-password").value = "";
      applyMqtt(data);
      toast("MQTT settings saved.", "success");
      setTimeout(loadMqtt, 2500);
    } catch (error) {
      setText("mqtt-status", error.message || "Could not save MQTT settings.");
      toast(error.message || "Could not save MQTT settings.", "error");
    }
  });
  $("mqtt-test")?.addEventListener("click", async () => {
    setText("mqtt-status", "Connecting…");
    try {
      const res = await ctx.api("/api/mqtt/test", { method: "POST", body: JSON.stringify(mqttForm()) });
      setText("mqtt-status", `Connected to ${res.broker} in ${res.latency_ms} ms.`);
    } catch (error) {
      setText("mqtt-status", error.message || "Connection failed.");
    }
  });
}

/* ------------------------------------------------------------------------------------------ */
/* SSL / TLS                                                                                   */
/* ------------------------------------------------------------------------------------------ */
function applyTls(data) {
  if (!data) return;
  const cert = data.certificate || {};
  const pill = $("tls-state-pill");
  if (pill) {
    const days = cert.days_left;
    pill.textContent = !data.openssl ? "openssl missing" : !data.present ? "No certificate" : days !== undefined && days < 0 ? "Expired" : days !== undefined && days < 30 ? `Expires in ${days}d` : (data.meta?.source === "uploaded" ? "Custom" : "Self-signed");
    pill.classList.toggle("is-live", Boolean(data.present && (days === undefined || days >= 30)));
    pill.classList.remove("is-running");
  }
  setText("tls-subject", cert.subject || "—");
  setText("tls-issuer", cert.issuer || "—");
  setText("tls-expiry", cert.not_after ? `${cert.not_after}${cert.days_left !== undefined ? ` (${cert.days_left} days)` : ""}` : "—");
  setText("tls-sans", (cert.sans || []).map((s) => s.replace(/^IP Address:/, "IP:")).join(", ") || "—");
  setText("tls-fingerprint", cert.fingerprint_sha256 || "—");
  const web = data.webserver || {};
  setText("tls-webserver", web.readable ? (web.matches ? `In use (${web.path})` : `Different certificate at ${web.path}`) : `Not installed at ${web.path || "/etc/llm-dash/certs"}`);
  const hosts = $("tls-hosts");
  if (hosts && !hosts.value) {
    const meta = data.meta || {};
    const def = data.default_hosts || {};
    hosts.value = [...(meta.hosts || def.hosts || []), ...(meta.ips || def.ips || [])].join(", ");
  }
  const caBtn = $("tls-download-ca");
  if (caBtn) caBtn.hidden = !data.ca;
  const certBtn = $("tls-download-cert");
  if (certBtn) certBtn.hidden = !data.present;
}

async function loadTls() {
  try {
    applyTls(await ctx.api("/api/tls"));
  } catch {
    /* optional */
  }
}

function readFile(input) {
  const file = input?.files?.[0];
  if (!file) return Promise.resolve(null);
  if (file.size > 64 * 1024) return Promise.reject(new Error(`${file.name} is larger than 64 KB.`));
  return file.text();
}

function bindTls() {
  $("tls-generate")?.addEventListener("click", async () => {
    setText("tls-status", "Generating…");
    try {
      const data = await ctx.api("/api/tls/generate", {
        method: "POST",
        body: JSON.stringify({ hosts: $("tls-hosts")?.value || "", days: Number($("tls-days")?.value || 825), new_ca: $("tls-new-ca")?.checked || false }),
      });
      applyTls(data);
      setText("tls-status", "New certificate created. Click Apply to Web Server, then reload nginx.");
      toast("TLS certificate regenerated.", "success");
    } catch (error) {
      setText("tls-status", error.message || "Could not generate the certificate.");
    }
  });
  $("tls-upload")?.addEventListener("click", async () => {
    try {
      const [cert, key] = await Promise.all([readFile($("tls-upload-cert")), readFile($("tls-upload-key"))]);
      if (!cert || !key) {
        setText("tls-status", "Choose both a certificate and its private key.");
        return;
      }
      const data = await ctx.api("/api/tls/upload", { method: "POST", body: JSON.stringify({ cert, key }) });
      applyTls(data);
      setText("tls-status", "Certificate and key match — saved. Click Apply to Web Server to use it.");
      toast("Certificate uploaded.", "success");
    } catch (error) {
      setText("tls-status", error.message || "Upload failed.");
    }
  });
  $("tls-apply")?.addEventListener("click", async () => {
    try {
      const res = await ctx.api("/api/tls/apply", { method: "POST", body: "{}" });
      setText("tls-status", res.applied ? res.message : `${res.message} ${res.manual_command || ""}`);
      loadTls();
    } catch (error) {
      setText("tls-status", error.message || "Could not apply the certificate.");
    }
  });
}

/* ------------------------------------------------------------------------------------------ */
/* GGUF-Radar updates + Anvil-LLM rollback readout                                             */
/* ------------------------------------------------------------------------------------------ */
function applyRadar(radar) {
  if (!radar) return;
  const inst = radar.installed || {};
  const extras = [];
  if (inst.commit && inst.source !== "built-in") extras.push(String(inst.commit).slice(0, 7));
  if ((radar.rules || []).length) extras.push(`${radar.rules.length} rule file${radar.rules.length === 1 ? "" : "s"}`);
  const label = inst.label || (inst.version ? `v${inst.version}${inst.source === "built-in" ? " (built-in)" : ""}` : "—");
  setText("radar-installed", extras.length ? `${label} · ${extras.join(" · ")}` : (label || "—"));
  const latest = radar.latest;
  setText("radar-latest", latest?.version ? `v${latest.version}` : radar.status === "offline" ? "Offline" : "Not checked yet");
  const pill = $("radar-update-pill");
  if (pill) pill.hidden = !radar.update_available;
  const ok = $("radar-uptodate-pill");
  if (ok) ok.hidden = !(!radar.update_available && latest?.version);
  const notes = $("radar-notes-btn");
  if (notes) notes.hidden = !(latest && (latest.notes || latest.version || radar.update_available));
  const apply = $("radar-apply");
  if (apply) {
    apply.hidden = !radar.update_available;
    apply.disabled = !radar.update_available;
    apply.textContent = "Update GGUF-Radar";
  }
  const rb = $("radar-rollback");
  if (rb) rb.hidden = !radar.backup_available;
  setText("radar-status-hint", [radar.message, radar.checked_at ? `checked ${radar.checked_at}` : ""].filter(Boolean).join(" · "));
}

function applyRollbackInfo(anvil) {
  const rb = anvil?.rollback || {};
  const node = $("anvil-rollback-info");
  if (!node) return;
  if (rb.available && rb.version) {
    node.textContent = `v${rb.version}${rb.commit ? ` (${rb.commit})` : ""}${rb.created_at ? ` · saved ${rb.created_at}` : ""}`;
  } else if (rb.status === "rolled-back" || rb.status === "auto-rolled-back") {
    node.textContent = `Rolled back to v${rb.version || "?"}`;
  } else {
    node.textContent = "No previous version recorded";
  }
}

async function radarAction(path, label) {
  const hint = $("radar-status-hint");
  if (hint) hint.textContent = `${label}…`;
  try {
    const data = await ctx.api(`/api/updates/radar/${path}`, { method: "POST", body: "{}" });
    applyRadar(data);
    if (path === "apply") toast(`GGUF-Radar ${(data.installed || {}).version || ""} updated.`, "success", "The built-in rules were updated in place and the previous copy was backed up first. By @Root0ne (MIT).", { notify: true });
    if (path === "rollback") toast("GGUF-Radar rolled back.", "success");
    window.dispatchEvent(new CustomEvent("anvil:reload-overview"));
  } catch (error) {
    if (hint) hint.textContent = error.message || `${label} failed.`;
    toast(error.message || `${label} failed.`, "error");
  }
}

function bindRadar() {
  $("radar-check")?.addEventListener("click", () => radarAction("check", "Checking GGUF-Radar"));
  $("radar-apply")?.addEventListener("click", () => {
    if (window.confirm("Download and update the built-in GGUF-Radar rules from Root0ne/gguf-radar? The current built-in copy is backed up first.")) radarAction("apply", "Updating GGUF-Radar");
  });
  $("radar-rollback")?.addEventListener("click", () => {
    if (window.confirm("Restore the previous GGUF-Radar copy?")) radarAction("rollback", "Rolling back GGUF-Radar");
  });
  window.addEventListener("anvil:radar-apply", () => {
    if (window.confirm("Download and update the built-in GGUF-Radar rules from Root0ne/gguf-radar? The current built-in copy is backed up first.")) radarAction("apply", "Updating GGUF-Radar");
  });
  window.addEventListener("anvil:overview", (event) => {
    overviewData = event.detail || {};
    applyRadar(overviewData.radar);
    applyRollbackInfo(overviewData.anvil);
  });
}

/* ------------------------------------------------------------------------------------------ */
/* Per-engine Install & Configure (add-on descriptors)                                         */
/* ------------------------------------------------------------------------------------------ */
const STEP_ORDER = ["binary", "model", "configure", "ready"];

let cachedImagePresets = [];

function applyAddons(data) {
  if (Array.isArray(data?.image?.model_presets) && data.image.model_presets.length) {
    cachedImagePresets = data.image.model_presets;
  }
  ["image", "stt", "tts"].forEach((engine) => {
    const info = data?.[engine];
    if (!info) return;
    const btn = document.querySelector(`[data-addon-install="${engine}"]`);
    const meta = document.querySelector(`[data-addon-meta="${engine}"]`);
    const box = document.querySelector(`[data-addon-progress="${engine}"]`);
    const bar = document.querySelector(`[data-addon-bar="${engine}"]`);
    const status = document.querySelector(`[data-addon-status="${engine}"]`);
    const addon = info.addon || {};
    const install = info.install || {};
    const running = install.state === "running";
    const isJob = install.action === "install-configure" || install.action === "stt-build";
    if (btn) {
      btn.hidden = false;
      btn.removeAttribute("hidden");
      btn.setAttribute("aria-hidden", "false");
      btn.disabled = running;
      btn.classList.add("btn-accent");
      btn.classList.remove("btn-ghost");
      btn.classList.toggle("is-installed", Boolean(info.installed || info.ready));
      let label = "Install & Configure";
      if (running) label = "Installing…";
      else if (info.ready) label = "Manage";
      else if (info.installed) label = "Configure";
      btn.textContent = label;
      btn.title = addon.description || label;
    }
    document.querySelector(`[data-addon="${engine}"]`)?.removeAttribute("hidden");
    if (meta) {
      const sizes = (addon.starter_assets || []).filter((a) => a.size_hint).map((a) => a.size_hint).join(" + ");
      const missing = (addon.missing_tools || []).length ? ` · needs ${addon.missing_tools.join(", ")}` : "";
      meta.textContent = `${addon.name || ""}${addon.license ? ` · ${addon.license}` : ""}${sizes ? ` · starter ${sizes}` : ""}${missing}`;
    }
    if (box) box.hidden = !(isJob && install.state && install.state !== "idle");
    if (bar) bar.value = Number(install.progress) || 0;
    if (status) {
      status.textContent = install.message || "";
      status.dataset.kind = install.state === "error" ? "error" : install.state === "done" ? "ok" : "";
    }
    box?.querySelectorAll("[data-step]").forEach((li) => {
      const current = STEP_ORDER.indexOf(install.step || "binary");
      const mine = STEP_ORDER.indexOf(li.dataset.step);
      li.classList.toggle("is-done", install.state === "done" || mine < current);
      li.classList.toggle("is-active", running && mine === current);
      li.classList.toggle("is-error", install.state === "error" && mine === current);
    });
  });
}

const IMAGE_SETUP_FALLBACK = [
  { id: "standard", label: "Standard · Stable Diffusion v1.5 (Q4_0 GGUF)", category: "standard", description: "Lightweight starter model. Fast on CPU and low-VRAM boxes.", size_hint: "1.6 GB" },
  { id: "realistic-vision", label: "Realistic Vision V6.0 B1 (Q8_0 GGUF)", category: "unfiltered", description: "Unfiltered photorealistic SD 1.5 checkpoint with HyperVAE baked in. Great on CPU.", size_hint: "1.8 GB" },
  { id: "deliberate", label: "Deliberate v3 (FP16 safetensors)", category: "unfiltered", description: "Unfiltered general-purpose SD 1.5 checkpoint. Single-file, no extra encoders.", size_hint: "2.1 GB" },
  { id: "realvisxl", label: "RealVisXL V4.0 (SDXL safetensors)", category: "unfiltered", description: "Unfiltered photorealistic SDXL checkpoint. Best for GPU or 16 GB+ RAM.", size_hint: "6.5 GB" },
  { id: "none", label: "Binary only (use my own model)", category: "none", description: "Install stable-diffusion.cpp only and point Model path at your own .safetensors or .gguf.", size_hint: "" },
];

function imageSetupPresets() {
  return cachedImagePresets.length ? cachedImagePresets : IMAGE_SETUP_FALLBACK;
}

function closeImageSetupModal() {
  const modal = document.getElementById("image-setup-modal");
  if (modal) modal.hidden = true;
}

function renderImageSetupPresets(selectedId = "standard") {
  const box = document.getElementById("image-setup-presets");
  if (!box) return;
  const presets = imageSetupPresets();
  const chosen = presets.some((p) => p.id === selectedId) ? selectedId : "standard";
  box.innerHTML = presets.map((preset) => {
    const id = `image-preset-${preset.id}`;
    const badge = preset.category === "unfiltered"
      ? `<span class="pill image-setup-badge">Unfiltered</span>`
      : preset.category === "none"
        ? `<span class="pill">Binary only</span>`
        : `<span class="pill">Standard</span>`;
    const size = preset.size_hint ? `<span class="image-setup-size">${preset.size_hint}</span>` : "";
    const checked = preset.id === chosen ? " checked" : "";
    const desc = String(preset.description || "").replace(/</g, "&lt;");
    const label = String(preset.label || preset.id).replace(/</g, "&lt;");
    return `<label class="image-setup-option" for="${id}">
      <input type="radio" name="image-model-preset" id="${id}" value="${preset.id}"${checked} />
      <span class="image-setup-option-body">
        <span class="image-setup-option-head"><span class="image-setup-option-title">${label}</span>${badge}${size}</span>
        <span class="hint image-setup-option-desc">${desc}</span>
      </span>
    </label>`;
  }).join("");
}

async function loadImageSetupPresets() {
  if (cachedImagePresets.length) return;
  try {
    const data = await ctx.api("/api/engines/image/presets");
    if (Array.isArray(data?.presets) && data.presets.length) cachedImagePresets = data.presets;
  } catch {
    /* fallback list is enough to render the modal */
  }
}

async function openImageSetupModal() {
  const modal = document.getElementById("image-setup-modal");
  if (!modal) return;
  await loadImageSetupPresets();
  renderImageSetupPresets("standard");
  modal.hidden = false;
  document.getElementById("image-setup-confirm")?.focus();
}

async function startAddonInstall(engine, body = "{}") {
  const btn = document.querySelector(`[data-addon-install="${engine}"]`);
  if (btn) btn.disabled = true;
  try {
    const info = await ctx.api(`/api/engines/${engine}/install-configure`, { method: "POST", body });
    applyAddons({ [engine]: info });
    toast(`Installing ${info.addon?.name || engine}…`, "info", "Binary → starter model → configure. Progress shows on the engine card.");
    ctx.refreshEngines?.();
  } catch (error) {
    toast(error.message || "Could not start the install.", "error");
    if (btn) btn.disabled = false;
  }
}

function bindImageSetupModal() {
  const modal = document.getElementById("image-setup-modal");
  if (!modal || modal.dataset.bound) return;
  modal.dataset.bound = "1";
  modal.querySelectorAll("[data-close-image-setup]").forEach((el) => {
    el.addEventListener("click", closeImageSetupModal);
  });
  document.getElementById("image-setup-confirm")?.addEventListener("click", () => {
    const selected = modal.querySelector("input[name='image-model-preset']:checked")?.value || "standard";
    closeImageSetupModal();
    startAddonInstall("image", JSON.stringify({ model_preset: selected }));
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !modal.hidden) closeImageSetupModal();
  });
}

function bindAddons() {
  bindImageSetupModal();
  document.querySelectorAll("[data-addon-install]").forEach((btn) => {
    btn.hidden = false;
    btn.removeAttribute("hidden");
    btn.addEventListener("click", async () => {
      const engine = btn.dataset.addonInstall;
      const panel = document.querySelector(`[data-engine-panel="${engine}"]`);
      if (btn.textContent === "Installing…") return;
      if (engine === "image") {
        openImageSetupModal();
        return;
      }
      const manage = btn.textContent === "Manage";
      if (manage || btn.textContent === "Configure") {
        const cfg = panel?.querySelector("[data-engine-config]");
        cfg?.classList.add("is-open");
        cfg?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        if (manage) return;
      }
      await startAddonInstall(engine, "{}");
    });
  });
  window.addEventListener("anvil:engines", (event) => applyAddons(event.detail));
}

export function ensureEngineInstallButtons() {
  ["image", "stt", "tts"].forEach((engine) => {
    const btn = document.querySelector(`[data-addon-install="${engine}"]`);
    if (!btn) return;
    btn.hidden = false;
    btn.removeAttribute("hidden");
    if (!btn.textContent.trim()) btn.textContent = "Install & Configure";
    btn.classList.add("btn-accent");
  });
}

/* ------------------------------------------------------------------------------------------ */

/* ------------------------------------------------------------------------------------------ */
/* Piper / Kokoro TTS voice picker                                                                */
/* ------------------------------------------------------------------------------------------ */
let cachedTtsVoices = [];

function escapeVoiceText(value) {
  return String(value || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function isKokoroVoice(voice) {
  return voice?.backend === "kokoro";
}

/* v1.6.2g: plugin TTS backends (ctx.register_tts_provider) use keys like "plugin:chatterbox_tts". */
function isPluginBackend(backend) {
  return typeof backend === "string" && backend.startsWith("plugin:");
}

function isPluginVoice(voice) {
  return Boolean(voice?.plugin) || isPluginBackend(voice?.backend);
}

/* Fill the Backend picker with Piper, Kokoro and every running plugin TTS backend. */
function applyTtsBackendChoices(tts) {
  const select = document.querySelector('[data-engine-config="tts"] [data-engine-field="backend"]');
  if (!select || !tts) return;
  const choices = Array.isArray(tts.backends) && tts.backends.length
    ? tts.backends
    : [{ id: "piper", label: "Piper" }, { id: "kokoro", label: "Kokoro" }];
  const current = tts.active_backend || tts.config?.active_backend || tts.config?.backend || "piper";
  if (document.activeElement === select) return;
  select.innerHTML = choices.map((item) => {
    const label = item.plugin ? item.label + " (plugin)" : item.label;
    return '<option value="' + escapeVoiceText(item.id) + '">' + escapeVoiceText(label) + "</option>";
  }).join("");
  select.value = choices.some((item) => item.id === current) ? current : (tts.config?.backend || "piper");
}

function ttsVoiceOptionLabel(voice) {
  if (isPluginVoice(voice)) return voice.label + " (" + (voice.active ? "Active" : "Plugin voice") + ")";
  if (isKokoroVoice(voice)) {
    const state = voice.active ? "Active" : voice.installed ? "Built in" : "Needs Kokoro install";
    return `${voice.label} (${state})`;
  }
  const state = voice.installed
    ? (voice.active ? "Active" : "Installed")
    : `Download · ${voice.size_hint || "voice"}`;
  return `${voice.label} (${state})`;
}

function ttsVoiceButtonLabel(chosen) {
  if (!chosen) return "Use Voice";
  if (chosen.active) return "In use";
  if (!chosen.installed && !isKokoroVoice(chosen) && !isPluginVoice(chosen)) return "Download & Use";
  return "Use Voice";
}

/* Reflect the selected TTS backend in the labels, hidden fields and download buttons. */
function applyTtsBackendUi(backend) {
  const kokoro = backend === "kokoro";
  const plugin = isPluginBackend(backend);
  // v1.6.2g: a plugin backend brings its own engine, so Piper/Kokoro paths and downloads are hidden.
  document.querySelectorAll('[data-engine-config="tts"] [data-engine-field="binary"], [data-engine-config="tts"] [data-engine-field="model"]').forEach((input) => {
    const field = input.closest(".field");
    if (field) field.hidden = plugin;
  });
  document.querySelectorAll("[data-tts-install-binary], [data-tts-install-model]").forEach((btn) => {
    if (plugin) btn.hidden = true;
  });
  const uploadBox = $("voice-upload-box");
  if (uploadBox) uploadBox.hidden = plugin;
  const voicesField = document.querySelector("[data-tts-voices-field]");
  if (voicesField) voicesField.hidden = !kokoro || plugin;
  const modelLabel = document.querySelector("[data-tts-model-label]");
  if (modelLabel) modelLabel.textContent = kokoro ? "Model path (kokoro-v1.0.onnx)" : "Voice / model path (.onnx)";
  const binaryBtn = document.querySelector("[data-tts-install-binary]");
  if (binaryBtn) binaryBtn.textContent = kokoro ? "Install Kokoro" : "Download Piper";
  const modelBtn = document.querySelector("[data-tts-install-model]");
  if (modelBtn) modelBtn.textContent = kokoro ? "Download Kokoro models" : "Download voice";
  const select = $("tts-voice-select");
  if (select) select.setAttribute("aria-label", plugin ? "Plugin voice" : kokoro ? "Kokoro voice" : "Piper voice");
}

async function switchTtsBackend(select) {
  const backend = select.value === "kokoro" || isPluginBackend(select.value) ? select.value : "piper";
  const label = select.options[select.selectedIndex]?.textContent || backend;
  select.disabled = true;
  try {
    // Persist immediately: only the backend is sent, so Piper's and Kokoro's own binary/model paths are never overwritten.
    await ctx.api("/api/engines/tts/config", { method: "POST", body: JSON.stringify({ backend }) });
    applyTtsBackendUi(backend);
    toast("Text-to-Speech backend: " + label + ".", "success", "", { notify: false });
    await ctx.refreshEngines?.();
  } catch (error) {
    toast(error.message || "Could not switch the Text-to-Speech backend.", "error");
  } finally {
    select.disabled = false;
  }
}

function applyTtsVoices(data) {
  const tts = data?.tts;
  const select = $("tts-voice-select");
  const btn = $("tts-voice-apply");
  const status = $("tts-voice-status");
  const picker = document.querySelector("[data-tts-voice-picker]");
  if (!select || !tts) return;
  const voices = Array.isArray(tts.voices) ? tts.voices : (Array.isArray(tts.available_voices) ? tts.available_voices : []);
  cachedTtsVoices = voices;
  const backend = tts.active_backend || tts.config?.active_backend || tts.config?.backend || "piper";
  applyTtsBackendChoices(tts);
  if (picker) picker.hidden = false; // the Voice dropdown is shown for Piper, Kokoro and plugin backends
  applyTtsBackendUi(backend);
  const install = tts.install || {};
  const running = install.state === "running" && (install.action === "voice" || install.action === "model");
  const previous = select.value;
  const activeId = voices.find((voice) => voice.active)?.id || "";
  if (document.activeElement !== select) {
    select.innerHTML = voices.map((voice) => {
      const id = escapeVoiceText(voice.id);
      const label = escapeVoiceText(ttsVoiceOptionLabel(voice));
      return `<option value="${id}">${label}</option>`;
    }).join("");
    const preferred = voices.some((voice) => voice.id === previous) ? previous : activeId;
    if (preferred) select.value = preferred;
  }
  const chosen = voices.find((voice) => voice.id === select.value);
  if (btn) {
    btn.disabled = running || !chosen;
    btn.textContent = ttsVoiceButtonLabel(chosen);
  }
  select.disabled = running;
  if (status) {
    if (running) status.textContent = install.message || `Downloading… ${install.progress || 0}%`;
    else if (chosen?.active) status.textContent = `${chosen.label} is the active voice.`;
    else if (chosen && isKokoroVoice(chosen) && !chosen.installed) status.textContent = "Click Install & Configure to install Kokoro (about 340 MB) — all Kokoro voices are included.";
    else if (chosen && !chosen.installed) status.textContent = `Download ${chosen.label} (${chosen.size_hint || "voice"}) to use it.`;
    else status.textContent = "";
  }
  const catalog = $("tts-voice-catalog");
  if (catalog) {
    const extra = voices.filter((voice) => !voice.active);
    catalog.replaceChildren(...extra.slice(0, 24).map((voice) => {
      const row = document.createElement("div");
      row.className = "btn-row";
      const label = document.createElement("span");
      label.textContent = `${voice.label || voice.id}${voice.installed ? "" : " · not downloaded"}`;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn btn-ghost btn-compact";
      button.textContent = voice.installed ? "Use" : "Download";
      button.addEventListener("click", () => {
        if (select) select.value = voice.id;
        applySelectedTtsVoice();
      });
      row.append(label, button);
      return row;
    }));
  }
}

async function applySelectedTtsVoice() {
  const select = $("tts-voice-select");
  const voiceId = select?.value;
  if (!voiceId) return;
  const chosen = cachedTtsVoices.find((voice) => voice.id === voiceId);
  const btn = $("tts-voice-apply");
  if (btn) btn.disabled = true;
  try {
    const data = await ctx.api("/api/engines/tts/voice", { method: "POST", body: JSON.stringify({ voice_id: voiceId }) });
    if (data.status === "ready") {
      toast(data.message || `${chosen?.label || voiceId} is now the active voice.`, "success");
    } else {
      toast(`Downloading ${chosen?.label || voiceId}…`, "info", "Progress shows on the Text-to-Speech card.");
    }
    if (data.tts || data.voices) {
      applyTtsVoices({ tts: data.tts || data });
    }
    ctx.refreshEngines?.();
  } catch (error) {
    toast(error.message || "Could not switch voice.", "error");
    if (btn) btn.disabled = false;
  }
}

function bindTtsVoices() {
  const select = $("tts-voice-select");
  const btn = $("tts-voice-apply");
  if (select && !select.dataset.bound) {
    select.dataset.bound = "1";
    select.addEventListener("change", () => {
      const chosen = cachedTtsVoices.find((voice) => voice.id === select.value);
      if (btn) btn.textContent = ttsVoiceButtonLabel(chosen);
      if (chosen && !chosen.active && (chosen.installed || isKokoroVoice(chosen) || isPluginVoice(chosen))) applySelectedTtsVoice();
    });
  }
  if (btn && !btn.dataset.bound) {
    btn.dataset.bound = "1";
    btn.addEventListener("click", applySelectedTtsVoice);
  }
  const backendSelect = document.querySelector('[data-engine-config="tts"] [data-engine-field="backend"]');
  if (backendSelect && !backendSelect.dataset.bound) {
    backendSelect.dataset.bound = "1";
    backendSelect.addEventListener("change", () => switchTtsBackend(backendSelect));
  }
  window.addEventListener("anvil:engines", (event) => applyTtsVoices(event.detail));
}

export function initStage4(nextCtx) {
  ctx = { ...ctx, ...(nextCtx || {}) };
  if (!bound) {
    bound = true;
    bindInflight();
    bindSwitching();
    bindMqtt();
    bindTls();
    bindRadar();
    bindAddons();
    bindTtsVoices();
  }
  ensureEngineInstallButtons();
  loadSwitching();
  loadMqtt();
  loadTls();
}

export function refreshStage4() {
  loadSwitching();
  loadMqtt();
  loadTls();
}
