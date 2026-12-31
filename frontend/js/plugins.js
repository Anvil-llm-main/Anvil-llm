/* Anvil-LLM v1.6.0/1.6.1 — Settings → Plugins: installed plugins (on/off, settings, logs, uninstall),
   the signed-plugin catalogue, manual zip install with the "not approved" warning, plugin UI
   panels (ui/panel.js mount(el, api)) and the plugin-tools settings. No inline scripts/styles. */

const BASE = "/api/plugin-manager";
let toast = (msg) => console.log(msg); // eslint-disable-line no-console
let state = { plugins: [], tool_settings: {}, catalogue: {}, licence_pro: false };
const mounted = new Map(); // plugin id -> cleanup()
let loaded = false;
let catalogueItems = [];

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value == null ? "" : value)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

async function call(method, path, body, { raw = false, headers = {} } = {}) {
  const init = { method, credentials: "same-origin", headers: { ...headers } };
  if (body !== undefined) {
    if (raw) {
      init.body = body;
    } else {
      init.body = JSON.stringify(body);
      init.headers["Content-Type"] = "application/json";
    }
  }
  const res = await fetch(path, init);
  let data = null;
  const text = await res.text();
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (res.status === 401) {
    try { (await import("./auth.js")).handleUnauthorized(); } catch { /* ignore */ }
  }
  if (!res.ok) {
    const detail = data?.detail;
    const err = new Error(typeof detail === "string" ? detail : detail?.message || `Request failed (${res.status})`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

/* ------------------------------------------------------------------ modal */
function modal({ title, html, okLabel = "OK", cancelLabel = "Cancel", danger = false, hideCancel = false }) {
  return new Promise((resolve) => {
    const back = document.createElement("div");
    back.className = "plugin-modal-backdrop";
    back.innerHTML = `<div class="plugin-modal card" role="dialog" aria-modal="true" aria-label="${esc(title)}">
      <h2>${esc(title)}</h2><div class="plugin-modal-body">${html}</div>
      <div class="plugin-modal-actions">
        ${hideCancel ? "" : `<button type="button" class="btn btn-ghost" data-act="cancel">${esc(cancelLabel)}</button>`}
        <button type="button" class="btn ${danger ? "btn-danger" : "btn-accent"}" data-act="ok">${esc(okLabel)}</button>
      </div></div>`;
    const done = (value) => { back.remove(); document.removeEventListener("keydown", onKey); resolve(value); };
    const onKey = (event) => { if (event.key === "Escape") done(false); };
    back.addEventListener("click", (event) => {
      const act = event.target.closest("[data-act]")?.dataset.act;
      if (act === "ok") done(true);
      else if (act === "cancel" || event.target === back) done(false);
    });
    document.addEventListener("keydown", onKey);
    document.body.append(back);
    back.querySelector("[data-act=ok]")?.focus();
  });
}

function permissionList(perms) {
  if (!perms?.length) return "<p>No special permissions.</p>";
  return `<ul class="plugin-perms">${perms.map((p) => `<li><code>${esc(p.id)}</code> ${esc(p.label)}</li>`).join("")}</ul>`;
}

function unsignedWarningHtml(info, reasons) {
  const why = (reasons || []).slice(0, 4).map((r) => `<li>${esc(r)}</li>`).join("");
  return `<div class="plugin-warning-big">
      <strong>⚠ Not approved by Anvil</strong>
      <p>${info.signature === "invalid"
        ? "This plugin's signature check FAILED. Its files were changed after it was signed, or it was not signed by Anvil."
        : "This plugin is not signed by Anvil. Nobody has reviewed it."}
      It runs inside Anvil-LLM with everything its permissions allow, and it is always treated as <strong>Free</strong>.
      Only install it if you trust where it came from.</p>
      ${why ? `<ul class="plugins-small">${why}</ul>` : ""}
    </div>`;
}

/* ------------------------------------------------------------------ rendering */
function stateBadge(p) {
  const map = { running: "On", off: "Off", failed: "Failed", blocked: "Needs Pro", loading: "Starting" };
  return `<span class="badge plugin-state plugin-state-${esc(p.state)}">${esc(map[p.state] || p.state)}</span>`;
}

function sigBadge(p) {
  if (p.source === "builtin") return '<span class="badge plugin-sig-builtin" title="Ships with Anvil-LLM">Built-in</span>';
  if (p.signature === "signed") return `<span class="badge plugin-sig-ok" title="Signed by ${esc(p.signer || "")}">Signed</span>`;
  if (p.signature === "invalid") return '<span class="badge plugin-sig-bad">Signature FAILED</span>';
  return '<span class="badge plugin-sig-bad">Not approved</span>';
}

function betaBadge(isBeta, title) {
  if (!isBeta) return "";
  return `<span class="badge plugin-beta" title="${esc(title || "From the beta plugin catalogue")}">BETA</span>`;
}

function catalogueBetaEntry(pluginId) {
  return (catalogueItems || []).find((c) => c.id === pluginId && c.beta) || null;
}

function tierBadge(p) {
  const tier = p.effective_tier || p.tier;
  const note = p.tier !== tier ? ` title="Says ${esc(p.tier)}, runs as ${esc(tier)}"` : "";
  return `<span class="badge plugin-tier-${esc(tier)}"${note}>${esc(tier.toUpperCase())}</span>`;
}

const SECRET_MASK = "\u2022".repeat(10);

function settingField(item, value) {
  const id = `pset-${esc(item.key)}`;
  const help = item.help ? `<small class="plugins-small">${esc(item.help)}</small>` : "";
  const req = item.required ? " required" : "";
  const label = `<span>${esc(item.label || item.key)}</span>`;
  switch (item.type) {
    case "bool":
      return `<label class="switch-row"><span>${esc(item.label || item.key)}</span><input type="checkbox" class="switch-input" role="switch" data-key="${esc(item.key)}" data-type="bool" ${value ? "checked" : ""}></label>${help}`;
    case "number": {
      // v1.6.2a: manifest "widget": "slider" renders Anvil's slider (label + readout + range).
      if (String(item.widget || "").toLowerCase() === "slider") return sliderField(item, value, id, help);
      const bounds = `${item.min != null ? ` min="${esc(item.min)}"` : ""}${item.max != null ? ` max="${esc(item.max)}"` : ""}${item.step != null ? ` step="${esc(item.step)}"` : ""}`;
      return `<label class="form-row" for="${id}">${label}<input id="${id}" type="number" data-key="${esc(item.key)}" data-type="number" value="${esc(value ?? "")}"${bounds}${req}></label>${help}`;
    }
    case "choice":
      return `<label class="form-row" for="${id}">${label}<select id="${id}" data-key="${esc(item.key)}" data-type="choice">${(item.options || []).map((o) => `<option value="${esc(o.value)}"${String(o.value) === String(value) ? " selected" : ""}>${esc(o.label)}</option>`).join("")}</select></label>${help}`;
    case "list": {
      const area = `<textarea id="${id}" rows="3" data-key="${esc(item.key)}" data-type="list" placeholder="${esc(item.placeholder || "One per line")}">${esc((value || []).join("\n"))}</textarea>`;
      // v1.6.2d: manifest "widget": "folder_picker" adds a Browse… button that opens a folder
      // browser limited to mounted shares; the chosen folder is added as a new line.
      if (String(item.widget || "").toLowerCase() === "folder_picker") {
        const format = String(item.picker_format || "path").toLowerCase() === "name|path" ? "name|path" : "path";
        return `<div class="plugin-list-picker">
          <label class="form-row" for="${id}">${label}${area}</label>
          <div class="plugin-list-picker-actions"><button type="button" class="btn btn-ghost btn-compact" data-folder-browse="${esc(item.key)}" data-picker-format="${format}">Browse…</button></div>
        </div>${help}`;
      }
      return `<label class="form-row" for="${id}">${label}${area}</label>${help}`;
    }
    case "secret": {
      // v1.6.1a: masked box (dots when a value is saved; the value itself never reaches the page),
      // optional Generate (manifest "generate": true) and Copy / Clear buttons.
      const isSet = Boolean(value?.set);
      const key = esc(item.key);
      return `<div class="plugin-secret" data-secret="${key}" data-set="${isSet ? "1" : "0"}">
        <label class="form-row" for="${id}">${label}
          <span class="plugin-secret-row">
            <input id="${id}" type="password" autocomplete="new-password" spellcheck="false" data-key="${key}" data-type="secret" value="${isSet ? SECRET_MASK : ""}" data-masked="${isSet ? "1" : "0"}" placeholder="Not set">
            ${item.generate ? `<button type="button" class="btn btn-ghost btn-compact" data-secret-action="generate" data-secret-key="${key}">Generate</button>` : ""}
            ${isSet ? `<button type="button" class="btn btn-ghost btn-compact" data-secret-action="copy" data-secret-key="${key}">Copy</button>
            <button type="button" class="btn btn-ghost btn-compact btn-danger" data-secret-action="clear" data-secret-key="${key}">Clear</button>` : ""}
          </span>
        </label>${help}
      </div>`;
    }
    case "model":
    case "server":
      return `<label class="form-row" for="${id}">${label}<select id="${id}" data-key="${esc(item.key)}" data-type="${item.type}" data-value="${esc(value ?? "")}"><option value="">(none)</option></select></label>${help}`;
    default:
      return `<label class="form-row" for="${id}">${label}<input id="${id}" type="text" data-key="${esc(item.key)}" data-type="text" value="${esc(value ?? "")}" placeholder="${esc(item.placeholder || "")}"${item.max_length ? ` maxlength="${esc(item.max_length)}"` : ""}${req}></label>${help}`;
  }
}

/* v1.6.2a: plugin number setting shown as an Anvil slider (manifest "widget": "slider").
   Missing min/max/step default to 0/100/1; a null value falls back to the default, then min. */
function sliderField(item, value, id, help) {
  const num = (v, fallback) => (v === null || v === undefined || v === "" || !Number.isFinite(Number(v)) ? fallback : Number(v));
  const min = num(item.min, 0);
  let max = num(item.max, 100);
  if (max < min) max = min;
  const step = num(item.step, 1) > 0 ? num(item.step, 1) : 1;
  let current = num(value, num(item.default, min));
  current = Math.min(Math.max(current, min), max);
  return `<label class="field field-slider plugin-setting-slider" for="${id}">
        <span class="slider-label"><span>${esc(item.label || item.key)}</span><output for="${id}" data-slider-output>${esc(current)}</output></span>
        <input id="${id}" type="range" data-key="${esc(item.key)}" data-type="number" min="${esc(min)}" max="${esc(max)}" step="${esc(step)}" value="${esc(current)}">
      </label>${help}`;
}

/* v1.6.2a: manifest ui.panel_label renames the plugin's panel button (default "Open panel"). */
function panelLabel(p) {
  const raw = typeof p?.ui?.panel_label === "string" ? p.ui.panel_label.trim() : "";
  return raw ? raw.slice(0, 24) : "Open panel";
}

function pageLabel(p) {
  const raw = typeof p?.ui?.page_label === "string" ? p.ui.page_label.trim() : "";
  const fallback = String(p?.name || p?.id || "Plugin").trim();
  return (raw || fallback).slice(0, 24);
}

function pluginTabReady(p) {
  return Boolean(p?.ui?.page && p.state === "running" && p.enabled && !p.licence_locked);
}

function pluginIconSrc(p) {
  const icon = String(p?.icon || "");
  if (!icon.startsWith("ui/") && !icon.startsWith("assets/")) return "";
  return `${BASE}/${encodeURIComponent(p.id)}/files/${icon}`;
}

function syncPluginTabs() {
  const nav = document.getElementById("tab-menu");
  const settings = document.getElementById("tab-settings");
  const main = document.querySelector("main");
  if (!nav || !settings || !main) return;
  const wanted = (state.plugins || []).filter(pluginTabReady).sort((a, b) => pageLabel(a).localeCompare(pageLabel(b)));
  const keep = new Set(wanted.map((p) => `plugin:${p.id}`));
  nav.querySelectorAll("[data-plugin-tab]").forEach((btn) => {
    if (!keep.has(btn.dataset.tab)) btn.remove();
  });
  main.querySelectorAll("[data-plugin-view]").forEach((view) => {
    if (keep.has(view.dataset.view)) return;
    const id = String(view.dataset.view || "").slice("plugin:".length);
    const cleanup = mounted.get(`page:${id}`);
    try { cleanup?.(); } catch { /* ignore */ }
    mounted.delete(`page:${id}`);
    view.remove();
  });
  wanted.forEach((p) => {
    const tabId = `plugin:${p.id}`;
    let btn = nav.querySelector(`[data-tab="${CSS.escape(tabId)}"]`);
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "tab");
      btn.id = `tab-plugin-${p.id}`;
      btn.dataset.tab = tabId;
      btn.dataset.pluginTab = p.id;
      btn.setAttribute("aria-selected", "false");
      btn.setAttribute("aria-controls", `view-plugin-${p.id}`);
      settings.before(btn);
    }
    const icon = pluginIconSrc(p);
    btn.replaceChildren();
    if (icon) {
      const img = document.createElement("img");
      img.src = icon;
      img.alt = "";
      img.width = 16;
      img.height = 16;
      img.className = "plugin-tab-icon";
      btn.append(img);
    }
    btn.append(document.createTextNode(pageLabel(p)));
    let view = document.getElementById(`view-plugin-${p.id}`);
    if (!view) {
      view = document.createElement("section");
      view.id = `view-plugin-${p.id}`;
      view.className = "view plugin-page-view";
      view.setAttribute("role", "tabpanel");
      view.setAttribute("aria-labelledby", btn.id);
      view.dataset.view = tabId;
      view.dataset.pluginView = p.id;
      view.hidden = true;
      const host = document.createElement("div");
      host.className = "plugin-page-host";
      view.append(host);
      main.append(view);
    }
    view.dataset.title = pageLabel(p);
    view.dataset.subtitle = p.description || "";
    if (!mounted.has(`page:${p.id}`)) mountPluginModule(p, view.querySelector(".plugin-page-host"), p.ui.page, true);
  });
  window.dispatchEvent(new CustomEvent("anvil:plugin-tabs"));
}

async function fillDynamicSelects(form) {
  const modelSelects = form.querySelectorAll("select[data-type=model]");
  const serverSelects = form.querySelectorAll("select[data-type=server]");
  if (modelSelects.length) {
    try {
      const data = await call("GET", "/api/models");
      const items = data?.models || data || [];
      modelSelects.forEach((sel) => {
        const current = sel.dataset.value;
        items.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.name || m.id;
          opt.textContent = m.name || m.filename || m.id;
          if (opt.value === current) opt.selected = true;
          sel.append(opt);
        });
        if (current && ![...sel.options].some((o) => o.value === current)) {
          const opt = new Option(current, current, true, true);
          sel.append(opt);
        }
      });
    } catch { /* leave empty */ }
  }
  if (serverSelects.length) {
    try {
      const data = await call("GET", "/api/servers/config");
      serverSelects.forEach((sel) => {
        const current = sel.dataset.value;
        (data?.servers || []).forEach((s) => sel.append(new Option(s.name || s.id, s.id, false, s.id === current)));
      });
    } catch { /* leave empty */ }
  }
}

/* v1.6.2: friendly "Needs Python packages" notice instead of a red import error. */
const justInstalled = new Set();

function moduleMissing(text) {
  return /no module named|modulenotfounderror/i.test(String(text || ""));
}

function packagesNoticeHtml(p) {
  if (justInstalled.has(p.id) && !p.needs_packages) {
    return `<div class="plugin-packages-notice is-done"><div><strong>Python packages installed</strong>
      <span class="plugins-small">${p.state === "running" ? "The plugin is using them." : "Restart the plugin to use them."}</span></div>
      ${p.state === "running" ? "" : '<button type="button" class="btn btn-accent-outline btn-compact" data-act="reload">Restart plugin</button>'}</div>`;
  }
  if (!p.needs_packages) return "";
  return `<div class="plugin-packages-notice"><div><strong>Needs Python packages</strong>
    <span class="plugins-small">This plugin uses extra Python packages from its requirements.txt. They install into the plugin's own folder, not Anvil's.</span></div>
    <button type="button" class="btn btn-accent-outline btn-compact" data-act="install-pkgs">Install packages</button></div>`;
}

async function installPackages(p, btn) {
  if (btn) { btn.disabled = true; btn.textContent = "Installing…"; }
  try {
    const data = await call("POST", `${BASE}/${encodeURIComponent(p.id)}/requirements`, {});
    justInstalled.add(p.id);
    if (data.plugins || data.plugin) applyOverview(data);
    toast(data.restarted ? `Packages installed and ${p.name} restarted.` : "Packages installed.", "success");
    return data;
  } catch (err) {
    toast(err.message, "error");
    if (btn) { btn.disabled = false; btn.textContent = "Install packages"; }
    return null;
  }
}

function pluginCard(p) {
  const warnings = (p.warnings || []).map((w) => `<li>${esc(w)}</li>`).join("");
  const bigWarn = !p.trusted ? `<div class="plugin-warning-big"><strong>⚠ ${p.signature === "invalid" ? "Signature check FAILED" : "Not approved by Anvil"}</strong>
      <p>${p.signature === "invalid" ? "Files changed after signing, or not signed by Anvil." : "This plugin is not signed."} It always runs as Free. Only keep it if you trust where it came from.</p></div>` : "";
  const listeners = (p.listeners || []).map((l) => `${esc(l.kind.toUpperCase())} ${esc(l.host)}:${esc(l.port)}`).join(", ");
  const tools = (p.tools || []).length;
  return `<article class="plugin-item card" data-plugin="${esc(p.id)}">
    <header class="plugin-head">
      <div class="plugin-title">
        <strong>${esc(p.name)}</strong> <span class="plugins-small">v${esc(p.version || "?")}</span>
        ${stateBadge(p)} ${sigBadge(p)} ${tierBadge(p)} ${betaBadge(Boolean(catalogueBetaEntry(p.id)), catalogueBetaEntry(p.id)?.beta_only ? "This plugin is only on the beta catalogue" : "A beta catalogue build of this plugin")}
      </div>
      <label class="plugin-switch"><span>${p.enabled ? "Enabled" : "Disabled"}</span><input type="checkbox" class="switch-input" role="switch" data-act="toggle" aria-label="${esc(p.name)} enabled" ${p.enabled ? "checked" : ""} ${p.licence_locked || (p.error && !p.version) ? "disabled" : ""} title="${esc(p.licence_lock_reason || "")}"></label>
      ${p.licence_locked ? `<p class="plugins-small">${esc(p.licence_lock_reason || "Needs a Pro licence")}</p>` : ""}
    </header>
    <p class="plugin-desc">${esc(p.description)}${p.author ? ` <span class="plugins-small">· ${esc(p.author)}</span>` : ""}</p>
    ${bigWarn}
    ${packagesNoticeHtml(p)}
    ${p.error && !(p.needs_packages && moduleMissing(p.error)) ? `<p class="plugin-error">${esc(p.error)}</p>` : ""}
    ${warnings && p.trusted ? `<ul class="plugins-small plugin-warnings">${warnings}</ul>` : ""}
    <p class="plugins-small">Permissions: ${(p.permissions || []).map((x) => `<code title="${esc(x.label)}">${esc(x.id)}</code>`).join(" ") || "none"}
      ${listeners ? ` · Open ports: ${listeners}` : ""}${tools ? ` · ${tools} tool(s)` : ""}</p>
    ${firewallHtml(p)}
    ${updateHintHtml(p)}
    <div class="plugin-actions">
      ${(p.settings_schema || []).length ? '<button type="button" class="btn btn-ghost" data-act="settings">Settings</button>' : ""}
      ${p.ui?.settings_tab && p.state === "running" ? `<button type="button" class="btn btn-ghost" data-act="panel">${esc(panelLabel(p))}</button>` : ""}
      <button type="button" class="btn btn-ghost" data-act="logs">Logs</button>
      ${p.state === "running" || p.state === "failed" ? '<button type="button" class="btn btn-ghost" data-act="reload">Restart</button>' : ""}
      ${p.has_requirements ? '<button type="button" class="btn btn-ghost" data-act="requirements">Python packages</button>' : ""}
      ${p.source !== "builtin" ? '<button type="button" class="btn btn-danger" data-act="uninstall">Uninstall</button>' : ""}
    </div>
    <div class="plugin-extra" data-extra hidden></div>
  </article>`;
}

function renderInstalled() {
  const list = $("plugins-installed-list");
  if (!list) return;
  [...mounted.keys()].forEach((key) => {
    if (String(key).startsWith("page:")) return;
    try { mounted.get(key)?.(); } catch { /* ignore */ }
    mounted.delete(key);
  });
  const items = state.plugins || [];
  if (!items.length) {
    list.innerHTML = '<p class="plugins-small">No plugins installed yet. Browse the catalogue, or install a zip.</p>';
  } else {
    // v1.6.1b: installed plugins are full-width single-column cards again (no grid, no Show more).
    list.innerHTML = items.map((p) => pluginCard(p)).join("");
  }
  renderUpdates();
  const pill = $("plugins-count-pill");
  if (pill) pill.textContent = `${items.filter((p) => p.state === "running").length} on`;
  const ts = state.tool_settings || {};
  const mode = $("plugin-tools-mode");
  if (mode && ts.mode) mode.value = ts.mode;
  const write = $("plugin-tools-write");
  if (write) write.checked = Boolean(ts.allow_write);
  const toolsBox = $("plugin-tools-list");
  if (toolsBox) {
    const all = items.flatMap((p) => p.tools || []);
    toolsBox.innerHTML = all.length
      ? `Available now: ${all.map((t) => `<code title="${esc(t.description)}">${esc(t.name)}</code>${t.read_only ? "" : "*"}`).join(" ")}${all.some((t) => !t.read_only) ? " <span>(* changes things)</span>" : ""}`
      : "No plugin tools are available right now.";
  }
}

async function refresh() {
  try {
    state = await call("GET", BASE);
    if (state.auto_update) updateInfo = { ...updateInfo, auto_update: state.auto_update.auto_update, flagged: state.auto_update.flagged || {} };
    renderInstalled();
    syncPluginTabs();
  } catch (err) {
    const list = $("plugins-installed-list");
    if (list) list.textContent = `Could not load plugins: ${err.message}`;
  }
}

function applyOverview(data) {
  if (data?.plugins) {
    state = { ...state, ...data };
    renderInstalled();
    syncPluginTabs();
  }
}

/* ------------------------------------------------------------------ actions */
async function toggle(p, enabled) {
  if (p.licence_locked) {
    toast(p.licence_lock_reason || "Needs a Pro licence", "warning");
    return renderInstalled();
  }
  if (enabled) {
    const ok = await modal({
      title: `Turn on ${p.name}?`,
      html: `${!p.trusted ? unsignedWarningHtml(p, p.signature_reasons) : ""}<p>It will be allowed to:</p>${permissionList(p.permissions)}`,
      okLabel: "Turn on",
    });
    if (!ok) return renderInstalled();
  }
  try {
    const data = await call("POST", `${BASE}/${encodeURIComponent(p.id)}/enabled`, { enabled });
    applyOverview(data);
    const now = data.plugin;
    if (enabled && now?.state !== "running") toast(`${p.name} did not start`, "error", now?.error || "");
    else toast(`${p.name} ${enabled ? "is on" : "is off"}.`, "success");
  } catch (err) {
    toast(err.message, "error");
    refresh();
  }
}

async function showSettings(p, box) {
  const data = await call("GET", `${BASE}/${encodeURIComponent(p.id)}/settings`);
  box.innerHTML = `<form class="plugin-settings-form" autocomplete="off">${(data.schema || []).map((item) => settingField(item, data.values?.[item.key])).join("")}
    <div class="plugin-actions"><button type="submit" class="btn btn-accent">Save</button></div></form>`;
  const form = box.querySelector("form");
  fillDynamicSelects(form);
  bindSecretControls(p, box, form);
  bindFolderPicker(form); // v1.6.2d
  // v1.6.2a: keep each slider's readout in step with its thumb (delegated, no inline handlers: CSP).
  form.addEventListener("input", (event) => {
    const input = event.target;
    if (!(input instanceof HTMLInputElement) || input.type !== "range") return;
    const out = input.closest(".field-slider")?.querySelector("[data-slider-output]");
    if (out) out.textContent = input.value;
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = {};
    form.querySelectorAll("[data-key]").forEach((input) => {
      const key = input.dataset.key;
      const type = input.dataset.type;
      if (type === "bool") values[key] = input.checked;
      else if (type === "number") values[key] = input.value === "" ? null : Number(input.value);
      else if (type === "list") values[key] = input.value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
      else if (type === "secret") values[key] = input.dataset.masked === "1" || !input.value ? null : input.value;
      else values[key] = input.value;
    });
    try {
      await call("PUT", `${BASE}/${encodeURIComponent(p.id)}/settings`, { values });
      toast("Plugin settings saved.", "success");
      showSettings(p, box);
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* v1.6.1a: secret settings — masked display, Generate, Copy (clipboard only), Clear. */
async function copyTextHidden(text) {
  if (window.isSecureContext && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fall through to the hidden textarea (plain http on the LAN) */
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.setAttribute("aria-hidden", "true");
  area.className = "clipboard-hidden";
  document.body.append(area);
  let ok = false;
  try {
    area.select();
    area.setSelectionRange(0, text.length);
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  } finally {
    area.value = "";
    area.remove();
  }
  return ok;
}

function bindSecretControls(p, box, form) {
  const base = `${BASE}/${encodeURIComponent(p.id)}/settings`;
  form.querySelectorAll('input[data-type="secret"]').forEach((input) => {
    const unmask = () => {
      if (input.dataset.masked === "1") {
        input.value = "";
        input.dataset.masked = "0";
        input.placeholder = "Type to replace the saved value";
      }
    };
    input.addEventListener("focus", unmask);
    input.addEventListener("input", () => { if (input.dataset.masked === "1" && input.value !== SECRET_MASK) input.dataset.masked = "0"; });
    input.addEventListener("blur", () => {
      const wrap = input.closest("[data-secret]");
      if (!input.value && wrap?.dataset.set === "1") {
        input.value = SECRET_MASK;
        input.dataset.masked = "1";
        input.placeholder = "Not set";
      }
    });
  });
  form.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-secret-action]");
    if (!button) return;
    event.preventDefault();
    const key = button.dataset.secretKey;
    const wrap = button.closest("[data-secret]");
    const input = wrap?.querySelector('input[data-type="secret"]');
    const isSet = wrap?.dataset.set === "1";
    const action = button.dataset.secretAction;
    const label = wrap?.querySelector(".form-row > span:not(.plugin-secret-row)")?.textContent || key;
    button.disabled = true;
    try {
      if (action === "generate") {
        if (isSet && !window.confirm(`Replace the saved ${label} with a newly generated one? The old value stops working.`)) return;
        await call("POST", `${base}/${encodeURIComponent(key)}/generate`);
        toast("Generated and saved a new value.", "success");
        await showSettings(p, box);
      } else if (action === "copy") {
        const data = await call("POST", `${base}/${encodeURIComponent(key)}/copy`);
        let value = String(data?.value || "");
        const ok = value ? await copyTextHidden(value) : false;
        value = "";
        toast(ok ? "Copied" : "Could not copy to the clipboard.", ok ? "success" : "error");
      } else if (action === "clear") {
        if (!window.confirm(`Clear the saved ${label}?`)) return;
        await call("POST", `${base}/${encodeURIComponent(key)}/clear`);
        toast("Cleared the saved value.", "success");
        await showSettings(p, box);
      }
    } catch (err) {
      toast(err.message, "error");
    } finally {
      button.disabled = false;
      if (input) input.value = input.dataset.masked === "1" ? SECRET_MASK : input.value;
    }
  });
}

function panelApi(p) {
  const root = `/api/plugins/${encodeURIComponent(p.id)}/`;
  const clean = (path) => String(path || "").replace(/^\/+/, "");
  return {
    get: (path) => call("GET", root + clean(path)),
    post: (path, body) => call("POST", root + clean(path), body ?? {}),
    put: (path, body) => call("PUT", root + clean(path), body ?? {}),
    del: (path) => call("DELETE", root + clean(path)),
    settings: async () => (await call("GET", `${BASE}/${encodeURIComponent(p.id)}/settings`)).values,
    saveSettings: (values) => call("PUT", `${BASE}/${encodeURIComponent(p.id)}/settings`, { values }),
    notify: (msg) => toast(String(msg)),
  };
}

async function mountPluginModule(p, box, ui, page = false) {
  if (!ui || !box) return;
  const dir = ui.includes("/") ? ui.slice(0, ui.lastIndexOf("/") + 1) : "";
  const cssHref = `${BASE}/${encodeURIComponent(p.id)}/files/${dir}panel.css`;
  if (!document.querySelector(`link[data-plugin-css="${p.id}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = cssHref;
    link.dataset.pluginCss = p.id;
    document.head.append(link);
  }
  box.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = `plugin-${p.id} plugin-panel`;
  if (page) wrap.classList.add("plugin-page");
  box.append(wrap);
  try {
    const mod = await import(`${BASE}/${encodeURIComponent(p.id)}/files/${ui}?v=${encodeURIComponent(p.version || "")}-${Date.now()}`);
    const cleanup = mod.default(wrap, panelApi(p));
    if (typeof cleanup === "function") mounted.set(page ? `page:${p.id}` : p.id, cleanup);
  } catch (err) {
    wrap.textContent = `This plugin's ${page ? "page" : "panel"} failed to load: ${err.message}`;
  }
}

async function showPanel(p, box) {
  await mountPluginModule(p, box, p.ui?.settings_tab, false);
}

async function showLogs(p, box) {
  const data = await call("GET", `${BASE}/${encodeURIComponent(p.id)}/logs`);
  const rows = (data.logs || []).slice(-100).reverse()
    .map((l) => `<div class="plugin-log plugin-log-${esc(l.level)}"><span>${esc(new Date(l.ts * 1000).toLocaleTimeString())}</span> <b>${esc(l.level)}</b> ${esc(l.message)}</div>`).join("");
  box.innerHTML = rows || '<p class="plugins-small">No log lines yet.</p>';
}

async function showRequirements(p, box) {
  const data = await call("GET", `${BASE}/${encodeURIComponent(p.id)}/requirements`);
  box.innerHTML = `<p>This plugin needs these Python packages: ${(data.packages || []).map((x) => `<code>${esc(x)}</code>`).join(" ")}</p>
    <p class="plugins-small">${data.installed ? "Installed. Install again to update them." : "Not installed yet."} They go into the plugin's own folder, not Anvil's.</p>
    <button type="button" class="btn btn-ghost" data-act="install-reqs">Install packages</button>`;
  box.querySelector("[data-act=install-reqs]").addEventListener("click", async (event) => {
    event.stopPropagation();
    const data = await installPackages(p, event.target);
    if (data && box.isConnected) showRequirements(p, box);
  });
}

async function uninstall(p) {
  const ok = await modal({
    title: `Uninstall ${p.name}?`,
    html: `<p>The plugin is stopped and its files are removed.</p>
      <label class="checkbox-row"><input type="checkbox" id="plugin-uninstall-data"> Also delete its saved data and settings</label>`,
    okLabel: "Uninstall",
    danger: true,
  });
  if (!ok) return;
  const deleteData = Boolean(document.getElementById("plugin-uninstall-data")?.checked);
  try {
    applyOverview(await call("DELETE", `${BASE}/${encodeURIComponent(p.id)}?delete_data=${deleteData ? "true" : "false"}`));
    toast(`${p.name} was uninstalled.`, "success");
  } catch (err) {
    toast(err.message, "error");
  }
}

async function onInstalledClick(event) {
  const notesBtn = event.target.closest("[data-plugin-changes]");
  if (notesBtn) return showPluginChanges(notesBtn.dataset.pluginChanges);
  const upd = event.target.closest("[data-cat-install]");
  if (upd) return installFromCatalogue(upd.dataset.catInstall, upd);
  const btn = event.target.closest("[data-act]");
  if (!btn || btn.dataset.act === "toggle") return;
  // v1.6.2l: buttons inside a plugin's own panel (e.g. MCP tools Edit / Reconnect / Remove) belong to that panel.
  if (btn.closest(".plugin-panel")) return;
  const card = btn.closest("[data-plugin]");
  const p = (state.plugins || []).find((x) => x.id === card?.dataset.plugin);
  if (!p) return;
  const box = card.querySelector("[data-extra]");
  const act = btn.dataset.act;
  if (act === "uninstall") return uninstall(p);
  if (act === "install-pkgs") { await installPackages(p, btn); return; }
  if (act === "firewall") {
    btn.disabled = true;
    try {
      const report = await call("POST", `${BASE}/${encodeURIComponent(p.id)}/firewall/open`, {});
      p.firewall = report;
      const still = (report.ports || []).some((x) => x.state === "blocked" || x.state === "unknown");
      toast(still ? "The port still looks blocked. Run the command shown on the Anvil host." : "The plugin's port is reachable from your network.", still ? "warning" : "success");
      renderInstalled();
    } catch (err) {
      toast(err.message, "error");
      btn.disabled = false;
    }
    return;
  }
  if (act === "reload") {
    btn.disabled = true;
    try {
      const data = await call("POST", `${BASE}/${encodeURIComponent(p.id)}/reload`, {});
      applyOverview(data);
      toast(data.plugin?.state === "running" ? `${p.name} restarted.` : `${p.name} did not start`, data.plugin?.state === "running" ? "success" : "error", data.plugin?.error || "");
    } catch (err) {
      toast(err.message, "error");
      btn.disabled = false;
    }
    return;
  }
  if (box.dataset.open === act && !box.hidden) {
    box.hidden = true;
    box.dataset.open = "";
    card.classList.remove("is-expanded");
    const cleanup = mounted.get(p.id);
    if (cleanup) { try { cleanup(); } catch { /* ignore */ } mounted.delete(p.id); }
    return;
  }
  // v1.6.2l: only the card's own box buttons open the extra box; ignore anything else instead of leaving "Loading…".
  if (!["settings", "panel", "logs", "requirements"].includes(act)) return;
  box.hidden = false;
  box.dataset.open = act;
  card.classList.add("is-expanded");
  box.textContent = "Loading…";
  try {
    if (act === "settings") await showSettings(p, box);
    else if (act === "panel") await showPanel(p, box);
    else if (act === "logs") await showLogs(p, box);
    else if (act === "requirements") await showRequirements(p, box);
  } catch (err) {
    box.textContent = err.message;
  }
}

/* ------------------------------------------------------------------ catalogue */
async function syncCatalogueFlags(force = false) {
  try {
    const data = await call("GET", `${BASE}/catalog${force ? "?refresh=true" : ""}`);
    if (data?.error) return;
    catalogueItems = data.plugins || [];
    renderInstalled();
  } catch { /* catalogue may be unreachable; installed cards still render */ }
}

async function loadCatalogue(force = false) {
  const wrap = $("plugins-catalogue");
  const list = $("plugins-catalogue-list");
  if (!wrap || !list) return;
  wrap.hidden = false;
  list.innerHTML = '<p class="plugins-small">Loading the catalogue…</p>';
  try {
    const data = await call("GET", `${BASE}/catalog${force ? "?refresh=true" : ""}`);
    const repo = $("plugins-catalogue-repo");
    if (repo) repo.textContent = "";
    if (data.error) {
      list.innerHTML = `<p class="plugin-error">${esc(data.error)}</p>`;
      return;
    }
    const items = data.plugins || [];
    catalogueItems = items;
    renderCatalogue();
    if (data.beta && data.beta_error) {
      list.insertAdjacentHTML("afterbegin", `<p class="plugins-small">Beta plugins could not be loaded (${esc(data.beta_error)}). Showing the stable catalogue.</p>`);
    }
    updatesFromCatalogue(items);
    renderInstalled();
  } catch (err) {
    list.innerHTML = `<p class="plugin-error">${esc(err.message)}</p>`;
  }
}

/* v1.6.1: catalogue as a marketplace-style grid of small cards, 4 at first, then "Show more". */
const GRID_FIRST = 4;
let catalogueShowAll = false;

function showMoreHtml(total, showAll, which) {
  if (total <= GRID_FIRST) return "";
  return `<div class="plugins-grid-more"><button type="button" class="btn btn-ghost" data-show-more="${which}">${showAll ? "Show less" : `Show more (${total - GRID_FIRST})`}</button></div>`;
}

function whatsNewLink(id) {
  return `<button type="button" class="plugin-whats-new" data-plugin-changes="${esc(id)}" title="What's new">What's new</button>`;
}

function changelogHtml(notes) {
  const summary = notes?.summary ? `<p>${esc(notes.summary)}</p>` : "";
  const items = (notes?.changes || []).map((line) => `<li>${esc(line)}</li>`).join("");
  const list = items ? `<ul class="plugin-changelog">${items}</ul>` : "";
  if (!summary && !list) return "<p>No release notes are published for this version yet.</p>";
  return `${summary}${list}`;
}

async function showPluginChanges(pluginId) {
  let notes = (updateInfo.items || []).find((x) => x.id === pluginId)?.changelog
    || catalogueItems.find((x) => x.id === pluginId)?.changelog
    || {};
  try {
    notes = await call("GET", `${BASE}/catalog/${encodeURIComponent(pluginId)}/changes`);
  } catch { /* keep catalogue notes if the lookup fails */ }
  const version = notes?.version ? ` v${notes.version}` : "";
  await modal({
    title: `What's new${version}`,
    html: changelogHtml(notes),
    okLabel: "Close",
    hideCancel: true,
  });
}

function catalogueCard(c, hidden) {
  const perms = (c.permissions || []).map((x) => `<code title="${esc(x.label)}">${esc(x.id)}</code>`).join(" ") || "none";
  let action;
  if (c.installed_version) {
    action = c.update_available
      ? `${whatsNewLink(c.id)} <button type="button" class="btn btn-accent" data-cat-install="${esc(c.id)}" data-label="Update">Update to v${esc(c.version)}</button>`
      : '<button type="button" class="btn btn-ghost" disabled>Installed</button>';
  } else {
    action = `<button type="button" class="btn btn-accent" data-cat-install="${esc(c.id)}" data-label="Install"${c.compatible ? "" : " disabled title=\"Needs a newer Anvil-LLM\""}>Install</button>`;
  }
  const notes = [
    c.tier === "pro" && !state.licence_pro ? "Needs a Pro licence to run" : "",
    c.compatible ? "" : `Needs Anvil-LLM ${esc(c.anvil_min)}+`,
    c.installed_version && c.update_available ? `v${esc(c.installed_version)} installed` : "",
    c.beta && c.beta_only ? "Only on the beta catalogue" : "",
    c.beta && c.main_version ? `Stable catalogue has v${esc(c.main_version)}` : "",
  ].filter(Boolean).join(" · ");
  const betaTitle = c.beta_only ? "This plugin is only on the beta catalogue" : "Beta catalogue build";
  return `<article class="market-card plugin-cat-card${c.beta ? " is-beta" : ""}" data-cat="${esc(c.id)}"${hidden ? " hidden" : ""}>
      <header><h3>${esc(c.name)}</h3><span class="plugins-small">v${esc(c.version)}</span></header>
      <div class="plugin-badges"><span class="badge plugin-sig-ok">Signed</span> <span class="badge plugin-tier-${esc(c.tier)}">${esc(c.tier.toUpperCase())}</span> ${betaBadge(c.beta, betaTitle)}</div>
      <p class="plugin-desc plugin-desc-clamp" title="${esc(c.description)}">${esc(c.description)}</p>
      <p class="plugins-small">Permissions: ${perms}</p>
      ${notes ? `<p class="plugins-small">${notes}</p>` : ""}
      ${action}
    </article>`;
}

function renderCatalogue() {
  const list = $("plugins-catalogue-list");
  if (!list) return;
  const items = catalogueItems;
  const showAll = catalogueShowAll || items.length <= GRID_FIRST;
  list.innerHTML = items.length
    ? items.map((c, i) => catalogueCard(c, !showAll && i >= GRID_FIRST)).join("") + showMoreHtml(items.length, showAll, "catalogue")
    : '<p class="plugins-small">The catalogue is empty.</p>';
}

/* ------------------------------------------------------------------ updates (LDP-112) */
let updateInfo = { count: 0, items: [], auto_update: false, flagged: {} };

function updatesFromCatalogue(items) {
  const ups = items.filter((c) => c.update_available).map((c) => ({ id: c.id, name: c.name, version: c.version, installed_version: c.installed_version, beta: Boolean(c.beta), changelog: c.changelog || {} }));
  updateInfo = { ...updateInfo, items: ups.map((u) => ({ ...u, ...(updateInfo.items.find((x) => x.id === u.id) || {}), version: u.version })), count: ups.length };
  renderUpdates();
}

function updateHintHtml(p) {
  const u = (updateInfo.items || []).find((x) => x.id === p.id);
  if (!u) return "";
  const reasons = (u.reasons || updateInfo.flagged?.[p.id] || []);
  return `<p class="plugin-update-hint">${u.beta ? `${betaBadge(true)} ` : ""}Update available: v${esc(u.version)}${reasons.length ? ` · needs your OK (${esc(reasons.join("; "))})` : ""}
    ${whatsNewLink(p.id)}
    <button type="button" class="btn btn-accent btn-compact" data-cat-install="${esc(p.id)}" data-label="Update">Update</button></p>`;
}

function setTabBadge(count) {
  const tab = $("tab-plugins") || $("settings-tab-plugins");
  if (!tab) return;
  let badge = tab.querySelector(".settings-tab-badge");
  if (!badge) {
    badge = document.createElement("span");
    badge.className = "settings-tab-badge";
    tab.append(badge);
  }
  badge.textContent = String(count);
  badge.hidden = !count;
  badge.setAttribute("aria-label", `${count} plugin update${count === 1 ? "" : "s"} available`);
}

function renderUpdates() {
  setTabBadge(updateInfo.count || 0);
  const sw = $("plugins-auto-update");
  if (sw) sw.checked = Boolean(updateInfo.auto_update ?? state.auto_update?.auto_update);
  const box = $("plugins-updates");
  const list = $("plugins-updates-list");
  if (!box || !list) return;
  const items = updateInfo.items || [];
  box.hidden = items.length === 0;
  list.innerHTML = items.map((u) => {
    const reasons = u.reasons?.length ? u.reasons : (updateInfo.flagged?.[u.id] || []);
    return `<div class="plugin-update-row"><span><strong>${esc(u.name || u.id)}</strong> ${u.beta ? `${betaBadge(true)} ` : ""}v${esc(u.installed_version || "?")} → v${esc(u.version)}${reasons.length ? `<br><span class="plugins-small plugin-update-review">Needs your OK: ${esc(reasons.join("; "))}</span>` : ""}</span>
      <span class="plugin-update-actions">${whatsNewLink(u.id)}<button type="button" class="btn btn-accent btn-compact" data-cat-install="${esc(u.id)}" data-label="Update">Update</button></span></div>`;
  }).join("");
}

async function loadUpdates(force = false) {
  try {
    const data = await call("GET", `${BASE}/updates${force ? "?refresh=true" : ""}`);
    updateInfo = { ...data, items: data.items || [] };
    renderUpdates();
    renderInstalled();
  } catch { /* the catalogue may be unreachable; no badge */ }
}

/* ------------------------------------------------------------------ firewall (LDP-113c) */
function firewallHtml(p) {
  const fw = p.firewall;
  const ports = (fw?.ports || []).filter((x) => x.state === "blocked" || x.state === "unknown");
  if (!ports.length || p.state !== "running") return "";
  return `<div class="plugin-firewall-warn"><strong>Port may be blocked by the firewall</strong>
    <p class="plugins-small">Other machines on your network may not reach ${ports.map((x) => `${esc(x.protocol.toUpperCase())} ${esc(x.port)}`).join(", ")}. Anvil couldn't open it by itself. Run this on the Anvil host:</p>
    ${ports.map((x) => `<code class="plugin-firewall-cmd">${esc(x.command)}</code>`).join("")}
    <div class="plugin-actions"><button type="button" class="btn btn-ghost btn-compact" data-act="firewall">Check again</button></div></div>`;
}

async function installFromCatalogue(id, btn) {
  btn.disabled = true;
  btn.textContent = "Installing…";
  try {
    const data = await call("POST", `${BASE}/catalog/${encodeURIComponent(id)}/install`, {});
    applyOverview(data);
    const wasUpdate = btn.dataset.label === "Update";
    toast(wasUpdate ? `${data.installed?.name || id} updated to v${data.installed?.version || ""}.` : `${data.installed?.name || id} installed. Turn it on below.`, "success");
    if (!$("plugins-catalogue")?.hidden) loadCatalogue();
    loadUpdates();
  } catch (err) {
    toast(err.message, "error");
    btn.disabled = false;
    btn.textContent = btn.dataset.label || "Install";
  }
}

/* ------------------------------------------------------------------ manual zip */
async function uploadZip(file, acceptUnsigned = false) {
  const url = `${BASE}/install?filename=${encodeURIComponent(file.name)}&accept_unsigned=${acceptUnsigned ? "true" : "false"}`;
  try {
    const data = await call("POST", url, file, { raw: true, headers: { "Content-Type": "application/zip" } });
    applyOverview(data);
    const info = data.installed || {};
    toast(`${info.name || "Plugin"} installed${info.signed ? "" : " (not approved, runs as Free)"}. Turn it on below.`, info.signed ? "success" : "warning");
  } catch (err) {
    if (err.status === 409 && err.data?.detail?.needs_confirmation) {
      const info = err.data.detail.plugin || {};
      const ok = await modal({
        title: `Install ${info.name || file.name}?`,
        html: `${unsignedWarningHtml(info, info.signature_reasons)}
          <p>${info.tier === "pro" ? "It says it is a Pro plugin, but it will run as <strong>Free</strong>." : ""}</p>
          <p>If you turn it on, it can:</p>${permissionList(info.permissions)}`,
        okLabel: "Install anyway",
        danger: true,
      });
      if (ok) return uploadZip(file, true);
      return;
    }
    toast(err.message, "error");
  }
}

/* ------------------------------------------------------------------ init */
export function refreshPlugins() {
  return refresh();
}

/** Switch the Plugins list to this plugin: open its panel when it has one, otherwise its card. */
export async function openPlugin(pluginId) {
  const id = String(pluginId || "");
  if (!id) return;
  const find = () => document.querySelector(`#plugins-installed-list [data-plugin="${CSS.escape(id)}"]`);
  let card = find();
  if (!card) {
    try { await refresh(); } catch { /* the list may be offline */ }
    card = find();
  }
  if (!card) return;
  const box = card.querySelector("[data-extra]");
  const panelOpen = Boolean(box && !box.hidden && box.dataset.open === "panel");
  if (!panelOpen) card.querySelector('[data-act="panel"]')?.click();
  card.scrollIntoView({ behavior: "smooth", block: "start" });
}

export function initPlugins({ showToast } = {}) {
  if (typeof showToast === "function") toast = showToast;
  const list = $("plugins-installed-list");
  if (!list) return;
  list.addEventListener("click", onInstalledClick);
  list.addEventListener("change", (event) => {
    const input = event.target.closest("[data-act=toggle]");
    if (!input) return;
    const p = (state.plugins || []).find((x) => x.id === input.closest("[data-plugin]")?.dataset.plugin);
    if (p) toggle(p, input.checked);
  });
  $("plugins-browse-btn")?.addEventListener("click", () => {
    const wrap = $("plugins-catalogue");
    const btn = $("plugins-browse-btn");
    const label = $("plugins-browse-label");
    const open = Boolean(wrap && wrap.hidden);
    if (wrap && !wrap.hidden) {
      wrap.hidden = true;
      btn?.setAttribute("aria-expanded", "false");
      if (label) label.textContent = "Browse plugins";
      btn?.classList.remove("is-open");
      return;
    }
    btn?.setAttribute("aria-expanded", "true");
    btn?.classList.add("is-open");
    if (label) label.textContent = "Hide plugins";
    if (open) loadCatalogue();
  });
  $("plugins-catalogue-refresh")?.addEventListener("click", () => loadCatalogue(true));
  $("plugins-catalogue-list")?.addEventListener("click", (event) => {
    if (event.target.closest("[data-show-more=catalogue]")) {
      catalogueShowAll = !catalogueShowAll;
      renderCatalogue();
      return;
    }
    const notesBtn = event.target.closest("[data-plugin-changes]");
    if (notesBtn) { showPluginChanges(notesBtn.dataset.pluginChanges); return; }
    const btn = event.target.closest("[data-cat-install]");
    if (btn) installFromCatalogue(btn.dataset.catInstall, btn);
  });
  $("plugins-upload-input")?.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) uploadZip(file);
  });
  $("plugins-rescan-btn")?.addEventListener("click", async () => {
    try { applyOverview(await call("POST", `${BASE}/rescan`, {})); toast("Plugin folders rescanned."); } catch (err) { toast(err.message, "error"); }
  });
  $("plugin-tools-mode")?.addEventListener("change", async (event) => {
    try { await call("PUT", `${BASE}/tool-settings`, { mode: event.target.value }); toast("Saved.", "success"); } catch (err) { toast(err.message, "error"); }
  });
  $("plugin-tools-write")?.addEventListener("change", async (event) => {
    if (event.target.checked) {
      const ok = await modal({ title: "Allow tools that change things?", html: "<p>Models will be able to run plugin tools that are not marked read-only (for example MCP tools that write files or control devices) without asking first.</p>", okLabel: "Allow", danger: true });
      if (!ok) { event.target.checked = false; return; }
    }
    try { await call("PUT", `${BASE}/tool-settings`, { allow_write: event.target.checked }); toast("Saved.", "success"); } catch (err) { toast(err.message, "error"); }
  });
  $("plugins-updates-list")?.addEventListener("click", (event) => {
    const notesBtn = event.target.closest("[data-plugin-changes]");
    if (notesBtn) { showPluginChanges(notesBtn.dataset.pluginChanges); return; }
    const btn = event.target.closest("[data-cat-install]");
    if (btn) installFromCatalogue(btn.dataset.catInstall, btn);
  });
  $("plugins-updates-check")?.addEventListener("click", () => loadUpdates(true));
  $("plugins-auto-update")?.addEventListener("change", async (event) => {
    try {
      const st = await call("PUT", `${BASE}/auto-update`, { enabled: event.target.checked });
      updateInfo = { ...updateInfo, ...st };
      toast(st.auto_update ? "Plugins will update by themselves (signed updates only)." : "Plugin auto-update is off.", "success");
    } catch (err) {
      toast(err.message, "error");
      event.target.checked = !event.target.checked;
    }
  });
  window.addEventListener("anvil:settings-tab", (event) => {
    if (event.detail?.tab === "plugins") { refresh(); loadUpdates(); syncCatalogueFlags(); }
  });
  if (!loaded) {
    loaded = true;
    refresh();
    loadUpdates();
    syncCatalogueFlags();
  }
}

/* v1.6.2d: folder picker for plugin list settings ("widget": "folder_picker").
   Uses GET /api/storage/browse (admin sign-in), which only shows mounted shares. */
function bindFolderPicker(form) {
  form.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-folder-browse]");
    if (!btn || !form.contains(btn)) return;
    event.preventDefault();
    const key = btn.dataset.folderBrowse;
    const area = [...form.querySelectorAll('textarea[data-type="list"]')].find((t) => t.dataset.key === key);
    if (!area) return;
    openFolderBrowser({ format: btn.dataset.pickerFormat === "name|path" ? "name|path" : "path" }).then((chosen) => {
      if (!chosen) return;
      const line = chosen.format === "name|path" ? `${chosen.name}|${chosen.path}` : chosen.path;
      const lines = area.value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
      if (lines.includes(line)) {
        toast("That folder is already in the list.", "info");
        return;
      }
      lines.push(line);
      area.value = lines.join("\n");
      area.dispatchEvent(new Event("input", { bubbles: true }));
      area.focus();
    });
  });
}

function folderLineName(name, path) {
  const clean = String(name || "").replace(/[|\r\n]/g, " ").trim();
  if (clean) return clean;
  const parts = String(path || "").split("/").filter(Boolean);
  return parts.length ? parts[parts.length - 1] : "/";
}

function openFolderBrowser({ format = "path" } = {}) {
  return new Promise((resolve) => {
    const back = document.createElement("div");
    back.className = "plugin-modal-backdrop";
    back.innerHTML = `<div class="plugin-modal card folder-browser" role="dialog" aria-modal="true" aria-label="Choose a folder">
      <h2>Choose a folder</h2>
      <div class="plugin-modal-body">
        <div class="folder-browser-toolbar">
          <label class="field field-compact folder-browser-roots"><span>Share</span><select data-fb="roots" aria-label="Mounted share"></select></label>
          <button type="button" class="btn btn-ghost btn-compact" data-fb="up">Up</button>
        </div>
        <nav class="folder-browser-crumbs" data-fb="crumbs" aria-label="Current folder"></nav>
        <ul class="folder-browser-list" data-fb="list" aria-label="Folders"></ul>
        <p class="plugins-small folder-browser-status" data-fb="status" role="status"></p>
      </div>
      <div class="plugin-modal-actions">
        <button type="button" class="btn btn-ghost" data-fb="cancel">Cancel</button>
        <button type="button" class="btn btn-accent" data-fb="use" disabled>Use this folder</button>
      </div></div>`;
    const q = (name) => back.querySelector(`[data-fb="${name}"]`);
    const rootsSel = q("roots");
    const list = q("list");
    const crumbs = q("crumbs");
    const status = q("status");
    const upBtn = q("up");
    const useBtn = q("use");
    let roots = [];
    let current = null; // {path, name, parent, root}

    const done = (value) => { back.remove(); document.removeEventListener("keydown", onKey); resolve(value); };
    const onKey = (event) => { if (event.key === "Escape") done(null); };
    document.addEventListener("keydown", onKey);

    const setStatus = (text, isError = false) => {
      status.textContent = text || "";
      status.classList.toggle("is-error", Boolean(isError));
    };

    const renderCrumbs = () => {
      crumbs.replaceChildren();
      if (!current) return;
      const root = roots.find((r) => r.path === current.root);
      const rootPath = current.root || current.path;
      const rest = current.path.slice(rootPath.length).split("/").filter(Boolean);
      const parts = [{ name: root?.name || rootPath, path: rootPath }];
      let acc = rootPath.replace(/\/$/, "");
      rest.forEach((seg) => { acc = `${acc}/${seg}`; parts.push({ name: seg, path: acc }); });
      parts.forEach((part, i) => {
        if (i) crumbs.append(Object.assign(document.createElement("span"), { className: "folder-browser-sep", textContent: "/" }));
        const b = document.createElement("button");
        b.type = "button";
        b.className = "folder-browser-crumb";
        b.textContent = part.name;
        b.title = part.path;
        if (i === parts.length - 1) b.setAttribute("aria-current", "location");
        b.addEventListener("click", () => load(part.path));
        crumbs.append(b);
      });
    };

    const renderRoots = () => {
      rootsSel.replaceChildren();
      roots.forEach((r) => {
        const opt = new Option(`${r.name}${r.mounted === false ? " (not mounted)" : ""}${r.read_only ? " · read-only" : ""}`, r.path);
        rootsSel.append(opt);
      });
      rootsSel.disabled = roots.length === 0;
      if (current?.root) rootsSel.value = current.root;
    };

    const renderList = (dirs, truncated) => {
      list.replaceChildren();
      if (!dirs.length) {
        const li = document.createElement("li");
        li.className = "folder-browser-empty";
        li.textContent = "No subfolders here.";
        list.append(li);
      }
      dirs.forEach((d) => {
        const li = document.createElement("li");
        const b = document.createElement("button");
        b.type = "button";
        b.className = "folder-browser-item";
        b.textContent = d.name;
        b.title = d.path;
        b.addEventListener("click", () => load(d.path));
        li.append(b);
        list.append(li);
      });
      if (truncated) setStatus("Only the first 500 folders are shown.");
    };

    async function loadRoots() {
      setStatus("Loading shares…");
      try {
        const data = await call("GET", "/api/storage/browse");
        roots = Array.isArray(data?.roots) ? data.roots : [];
        renderRoots();
        if (!roots.length) {
          setStatus(data?.message || "No mounted shares were found. Add a NAS share in Settings → Storage.", true);
          useBtn.disabled = true;
          upBtn.disabled = true;
          return;
        }
        const first = roots.find((r) => r.mounted !== false) || roots[0];
        await load(first.path);
      } catch (err) {
        setStatus(`Could not load the mounted shares: ${err.message}`, true);
      }
    }

    async function load(path) {
      setStatus("Loading…");
      try {
        const data = await call("GET", `/api/storage/browse?path=${encodeURIComponent(path)}`);
        current = { path: data.path, name: data.name, parent: data.parent ?? null, root: data.root || data.path };
        renderRoots();
        renderCrumbs();
        renderList(data.dirs || [], Boolean(data.truncated));
        if (!data.truncated) setStatus(current.path);
        upBtn.disabled = !current.parent;
        useBtn.disabled = false;
      } catch (err) {
        // Keep showing the folder we were in; explain why the next one could not be opened.
        setStatus(err.message, true);
        if (!current) {
          useBtn.disabled = true;
          upBtn.disabled = true;
        }
      }
    }

    rootsSel.addEventListener("change", () => { if (rootsSel.value) load(rootsSel.value); });
    upBtn.addEventListener("click", () => { if (current?.parent) load(current.parent); });
    back.addEventListener("click", (event) => {
      const act = event.target.closest("[data-fb]")?.dataset.fb;
      if (act === "cancel" || event.target === back) done(null);
      else if (act === "use" && current) done({ path: current.path, name: folderLineName(current.name, current.path), format });
    });

    document.body.append(back);
    loadRoots();
  });
}
