const VIEWS = {
  dashboard: {
    title: "Dashboard",
    subtitle: "Host telemetry and inference instances.",
  },
  models: {
    title: "Models",
    subtitle: "Local library, configured folders, and uploads.",
  },
  marketplace: {
    title: "Marketplace",
    subtitle: "Hugging Face GGUF browse and downloads — coming in v2.",
  },
  logs: {
    title: "Logs",
    subtitle: "Instance output and system events.",
  },
  settings: {
    title: "Settings",
    subtitle: "Appearance, routing, security, logs, and updates.",
  },
};

const THEME_KEY = "llm-dash-theme";
const SERVERS_KEY = "llm-dash-servers";
const SELECTED_KEY = "llm-dash-selected-server";
const LOG_SETTINGS_KEY = "llm-dash-log-settings";
const THEMES = new Set(["copper", "steel", "high-contrast"]);

const STANDBY_OPTIONS = [
  { value: "", label: "Select a standby .gguf…" },
  { value: "awaiting-library", label: "Awaiting library scan (v1.2)" },
];

const TIPS = {
  model: "The .gguf file this server will load when you start it.",
  port: "The network port this server listens on for API requests.",
  context: "How much conversation or prompt the model can keep in memory at once.",
  layers: "How many model layers run on the GPU; 99 (All) offloads the entire model.",
  temperature: "How random the model's replies are, from focused (0) to more varied (2).",
  power: "Caps the graphics card's power draw, in watts, to reduce heat and electricity use.",
  flags: "Optional extra llama-server command-line flags passed through when the process starts.",
};

const STANDBY_LOGS = [
  { time: "02:54:01", level: "INFO", source: "system", instance: "all", msg: "dashboard shell online" },
  { time: "02:54:01", level: "INFO", source: "system", instance: "all", msg: "waiting for live stream · v1.4" },
  { time: "02:54:02", level: "WARN", source: "telemetry", instance: "all", msg: "gauges idle until live telemetry · v1.1" },
  { time: "02:54:03", level: "INFO", source: "models", instance: "all", msg: "library scan pending · v1.2" },
  { time: "02:54:03", level: "INFO", source: "updates", instance: "all", msg: "llama.cpp core not installed · sync arrives in v1.8" },
];

const logState = {
  lines: [...STANDBY_LOGS],
  level: "all",
  instance: "all",
  query: "",
  paused: false,
};

let servers = [];
let selectedServerId = null;
let tipAnchor = null;

function showToast(message) {
  const toast = document.getElementById("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.hidden = false;
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => {
    toast.hidden = true;
  }, 2600);
}

function nowStamp() {
  return new Date().toLocaleTimeString("en-GB", { hour12: false });
}

function appendLog(level, source, instance, msg) {
  logState.lines.push({
    time: nowStamp(),
    level,
    source,
    instance: instance || "all",
    msg,
  });
  renderLogs();
}

function defaultServer() {
  return {
    id: "srv-primary",
    name: "Primary 24/7",
    port: 1234,
    status: "stopped",
    context: 4096,
    layers: 33,
    temperature: 0.7,
    powerLimit: 100,
    extraFlags: "",
    model: "",
    standbyEnabled: false,
    standbyModel: "",
  };
}

function normalizeServer(raw, index = 0) {
  const fallback = defaultServer();
  const port = Number(raw?.port);
  return {
    ...fallback,
    ...raw,
    id: String(raw?.id || `srv-${index + 1}`),
    name: String(raw?.name || `Server ${index + 1}`).slice(0, 80),
    port: Number.isFinite(port) && port >= 1 && port <= 65535 ? port : 1234 + index,
    context: Number(raw?.context) || 4096,
    layers: Number.isFinite(Number(raw?.layers)) ? Number(raw.layers) : 33,
    temperature: Number.isFinite(Number(raw?.temperature)) ? Number(raw.temperature) : 0.7,
    powerLimit: Number(raw?.powerLimit) || 100,
    extraFlags: String(raw?.extraFlags || ""),
    standbyEnabled: Boolean(raw?.standbyEnabled),
    standbyModel: String(raw?.standbyModel || ""),
  };
}

function loadServers() {
  try {
    const parsed = JSON.parse(localStorage.getItem(SERVERS_KEY) || "null");
    if (Array.isArray(parsed) && parsed.length) {
      return parsed.map((item, index) => normalizeServer(item, index));
    }
  } catch {
    /* use seed */
  }
  return [defaultServer()];
}

function persistServers() {
  localStorage.setItem(SERVERS_KEY, JSON.stringify(servers));
  if (selectedServerId) localStorage.setItem(SELECTED_KEY, selectedServerId);
}

function selectedServer() {
  return servers.find((server) => server.id === selectedServerId) || servers[0];
}

function nextPort() {
  const used = new Set(servers.map((server) => Number(server.port)));
  let port = 1234;
  while (used.has(port)) port += 1;
  return port;
}

function serverLabel(server) {
  return `${server.name} (:${server.port})`;
}

function standbyLabel(value) {
  return STANDBY_OPTIONS.find((option) => option.value === value)?.label || value || "—";
}

function switchTab(name, { updateHash = true } = {}) {
  if (!VIEWS[name]) name = "dashboard";

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    const selected = btn.dataset.tab === name;
    btn.setAttribute("aria-selected", selected ? "true" : "false");
  });

  document.querySelectorAll(".view").forEach((view) => {
    view.hidden = view.dataset.view !== name;
  });

  const meta = VIEWS[name];
  const title = document.getElementById("page-title");
  const subtitle = document.getElementById("page-subtitle");
  if (title) title.textContent = meta.title;
  if (subtitle) subtitle.textContent = meta.subtitle;
  document.title = `${meta.title} · LLM Dash`;

  if (updateHash) {
    const next = `#${name}`;
    if (window.location.hash !== next) {
      history.replaceState(null, "", next);
    }
  }

  if (name === "dashboard") paintIdleCharts();
}

function applyTheme(theme) {
  const next = THEMES.has(theme) ? theme : "copper";
  document.documentElement.dataset.theme = next;
  localStorage.setItem(THEME_KEY, next);

  document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
    const active = btn.dataset.themeChoice === next;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });

  paintIdleCharts();
}

function paintIdleCharts() {
  const styles = getComputedStyle(document.documentElement);
  const accent = styles.getPropertyValue("--accent").trim() || "#d97736";
  const grid = styles.getPropertyValue("--chart-grid").trim() || "#262b33";
  const gridWidth = parseFloat(styles.getPropertyValue("--chart-grid-width")) || 1;
  const baselineWidth = parseFloat(styles.getPropertyValue("--chart-line-width")) || 1.5;
  const baselineAlpha = parseFloat(styles.getPropertyValue("--chart-line-alpha")) || 0.28;

  document.querySelectorAll(".idle-chart").forEach((canvas) => {
    const parent = canvas.parentElement;
    const cssWidth = Math.max(parent?.clientWidth || canvas.clientWidth || 200, 80);
    const cssHeight = 72;
    const dpr = window.devicePixelRatio || 1;

    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    ctx.strokeStyle = grid;
    ctx.lineWidth = gridWidth;
    for (let i = 1; i <= 3; i += 1) {
      const y = Math.round((cssHeight / 4) * i) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(cssWidth, y);
      ctx.stroke();
    }

    const baseline = cssHeight - 8;
    ctx.beginPath();
    ctx.moveTo(0, baseline);
    ctx.lineTo(cssWidth, baseline);
    ctx.strokeStyle = accent;
    ctx.globalAlpha = baselineAlpha;
    ctx.lineWidth = baselineWidth;
    ctx.stroke();
    ctx.globalAlpha = 1;
  });
}

function formatSliderValue(kind, value) {
  const numeric = Number(value);
  if (kind === "context") return numeric.toLocaleString("en-GB");
  if (kind === "layers") return numeric >= 99 ? "99 (All)" : String(numeric);
  if (kind === "temp") return numeric.toFixed(2);
  if (kind === "logsize") return `${numeric} MB`;
  return String(value);
}

function updateSlider(input) {
  const min = Number(input.min);
  const max = Number(input.max);
  const val = Number(input.value);
  const pct = max === min ? 0 : ((val - min) / (max - min)) * 100;
  input.style.setProperty("--slider-fill", `${pct}%`);
  const readout = document.getElementById(input.dataset.readout);
  if (readout) readout.textContent = formatSliderValue(input.dataset.slider, val);
}

function bindSliders(root = document) {
  root.querySelectorAll("input[data-slider]").forEach((input) => {
    updateSlider(input);
    if (input.dataset.bound === "1") return;
    input.dataset.bound = "1";
    input.addEventListener("input", () => {
      updateSlider(input);
      const current = selectedServer();
      if (!current) return;
      if (input.dataset.slider === "context") current.context = Number(input.value);
      if (input.dataset.slider === "layers") current.layers = Number(input.value);
      if (input.dataset.slider === "temp") current.temperature = Number(input.value);
      if (input.dataset.slider === "logsize") {
        persistLogSettings();
        return;
      }
      persistServers();
    });
  });
}

function copyText(text) {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(text);
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  document.execCommand("copy");
  area.remove();
  return Promise.resolve();
}

function visibleLogs() {
  const query = logState.query.trim().toLowerCase();
  return logState.lines.filter((line) => {
    if (logState.level !== "all" && line.level !== logState.level) return false;
    if (logState.instance !== "all" && line.instance !== logState.instance && line.instance !== "all") {
      return false;
    }
    if (!query) return true;
    const haystack = `${line.time} ${line.level} ${line.source} ${line.msg}`.toLowerCase();
    return haystack.includes(query);
  });
}

function renderLogs() {
  const viewer = document.getElementById("log-viewer");
  if (!viewer) return;
  const lines = visibleLogs();
  if (!lines.length) {
    viewer.textContent = logState.lines.length ? "—  no lines match the current filters" : "—  log cleared";
    return;
  }
  viewer.replaceChildren(
    ...lines.map((line) => {
      const row = document.createElement("span");
      row.className = `log-line is-${line.level.toLowerCase()}`;
      const time = document.createElement("span");
      time.className = "log-time";
      time.textContent = line.time;
      const level = document.createElement("span");
      level.className = "log-level";
      level.textContent = line.level.padEnd(5, " ");
      const source = document.createElement("span");
      source.className = "log-source";
      source.textContent = line.source.padEnd(18, " ");
      row.append(time, "  ", level, "  ", source, "  ", document.createTextNode(line.msg));
      return row;
    }),
  );
}

function logPlainText() {
  const lines = visibleLogs();
  if (!lines.length) return document.getElementById("log-viewer")?.textContent?.trim() || "";
  return lines
    .map((line) => `${line.time}  ${line.level.padEnd(5, " ")}  ${line.source.padEnd(18, " ")}  ${line.msg}`)
    .join("\n");
}

function downloadLogs() {
  const blob = new Blob([`${logPlainText()}\n`], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "llm-dash-logs.txt";
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function clearLogs({ toast = true } = {}) {
  logState.lines = [];
  renderLogs();
  if (toast) showToast("Logs cleared in the viewer. Backend log rotation arrives in v1.4.");
}

function updateRouterPreview() {
  const port = document.getElementById("router-port")?.value || "8080";
  const host = window.location.hostname || "localhost";
  const base = `http://${host}:${port}/v1`;
  const endpoint = document.getElementById("router-endpoint");
  const chat = document.getElementById("router-endpoint-chat");
  if (endpoint) endpoint.textContent = base;
  if (chat) chat.textContent = `${base}/chat/completions`;
}

function loadLogSettings() {
  try {
    return JSON.parse(localStorage.getItem(LOG_SETTINGS_KEY) || "null") || {};
  } catch {
    return {};
  }
}

function persistLogSettings() {
  const maxMb = Number(document.getElementById("log-max-size")?.value || 50);
  const retention = document.getElementById("log-retention")?.value || "7";
  localStorage.setItem(LOG_SETTINGS_KEY, JSON.stringify({ maxMb, retention }));
}

function applyLogSettings() {
  const saved = loadLogSettings();
  const size = document.getElementById("log-max-size");
  const retention = document.getElementById("log-retention");
  if (size) size.value = String(saved.maxMb || 50);
  if (retention) retention.value = saved.retention || "7";
  if (size) updateSlider(size);
}

function helpButton(key, label) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "help-tip";
  btn.dataset.tip = TIPS[key];
  btn.setAttribute("aria-label", `About ${label}`);
  btn.setAttribute("aria-expanded", "false");
  btn.textContent = "?";
  return btn;
}

function labelled(text, key) {
  const wrap = document.createElement("span");
  wrap.className = "field-label";
  wrap.append(text, " ", helpButton(key, text));
  return wrap;
}

function hideTip() {
  const tip = document.getElementById("float-tip");
  if (tip) tip.hidden = true;
  document.querySelectorAll(".help-tip[aria-expanded='true']").forEach((btn) => {
    btn.setAttribute("aria-expanded", "false");
  });
  tipAnchor = null;
}

function placeTip(anchor) {
  const tip = document.getElementById("float-tip");
  if (!tip || !anchor?.dataset.tip) return;
  tip.hidden = false;
  tip.textContent = anchor.dataset.tip;
  tipAnchor = anchor;
  anchor.setAttribute("aria-expanded", "true");
  const rect = anchor.getBoundingClientRect();
  const box = tip.getBoundingClientRect();
  let top = rect.top - box.height - 8;
  if (top < 8) top = rect.bottom + 8;
  if (top + box.height > window.innerHeight - 8) {
    top = Math.max(8, window.innerHeight - box.height - 8);
  }
  let left = rect.left + rect.width / 2 - box.width / 2;
  left = Math.min(Math.max(8, left), window.innerWidth - box.width - 8);
  tip.style.top = `${Math.round(top)}px`;
  tip.style.left = `${Math.round(left)}px`;
}

function closeMenu() {
  const menu = document.getElementById("app-menu");
  if (!menu) return;
  menu.hidden = true;
  menu.replaceChildren();
  document.querySelectorAll("[data-open-load-menu]").forEach((btn) => {
    btn.setAttribute("aria-expanded", "false");
  });
}

function openLoadMenu(anchor) {
  const menu = document.getElementById("app-menu");
  if (!menu) return;
  const already = !menu.hidden && menu.dataset.anchor === "load";
  closeMenu();
  if (already) return;

  menu.dataset.anchor = "load";
  if (!servers.length) {
    const empty = document.createElement("button");
    empty.type = "button";
    empty.setAttribute("role", "menuitem");
    empty.textContent = "No servers configured";
    empty.disabled = true;
    menu.append(empty);
  } else {
    servers.forEach((server) => {
      const item = document.createElement("button");
      item.type = "button";
      item.setAttribute("role", "menuitem");
      item.textContent = serverLabel(server);
      item.addEventListener("click", (event) => {
        event.preventDefault();
        closeMenu();
        showToast(`Load into ${serverLabel(server)} arrives in v1.2 / v1.3.`);
      });
      menu.append(item);
    });
  }

  menu.hidden = false;
  anchor.setAttribute("aria-expanded", "true");
  const rect = anchor.getBoundingClientRect();
  const width = menu.offsetWidth;
  let left = rect.right - width;
  left = Math.min(Math.max(8, left), window.innerWidth - width - 8);
  let top = rect.bottom + 4;
  if (top + menu.offsetHeight > window.innerHeight - 8) {
    top = Math.max(8, rect.top - menu.offsetHeight - 4);
  }
  menu.style.top = `${Math.round(top)}px`;
  menu.style.left = `${Math.round(left)}px`;
}

function renderLogFilter() {
  const select = document.getElementById("log-filter");
  if (!select) return;
  const previous = logState.instance;
  select.replaceChildren();
  const all = document.createElement("option");
  all.value = "all";
  all.textContent = "All instances";
  select.append(all);
  servers.forEach((server) => {
    const option = document.createElement("option");
    option.value = server.id;
    option.textContent = serverLabel(server);
    select.append(option);
  });
  const exists = previous === "all" || servers.some((server) => server.id === previous);
  select.value = exists ? previous : "all";
  logState.instance = select.value;
}

function renderStandbyTable() {
  const body = document.getElementById("standby-table-body");
  if (!body) return;
  const rows = servers.filter((server) => server.standbyEnabled);
  body.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 3;
    td.className = "empty-cell";
    td.textContent = "No standby models assigned. Enable Standby Model when adding a server, or on the selected instance.";
    tr.append(td);
    body.append(tr);
    return;
  }
  rows.forEach((server) => {
    const tr = document.createElement("tr");
    const model = document.createElement("td");
    model.textContent = standbyLabel(server.standbyModel);
    const assigned = document.createElement("td");
    assigned.textContent = server.name;
    const port = document.createElement("td");
    port.textContent = `:${server.port}`;
    tr.append(model, assigned, port);
    body.append(tr);
  });
}

function fillStandbySelect(select, current) {
  select.replaceChildren();
  STANDBY_OPTIONS.forEach((option) => {
    const node = document.createElement("option");
    node.value = option.value;
    node.textContent = option.label;
    if (option.value === current) node.selected = true;
    select.append(node);
  });
}

function renderInstances() {
  const list = document.getElementById("instance-list");
  if (!list) return;
  if (!servers.length) servers = [defaultServer()];
  if (!servers.some((server) => server.id === selectedServerId)) {
    selectedServerId = servers[0].id;
  }

  list.replaceChildren();
  servers.forEach((server) => {
    const row = document.createElement("div");
    row.className = `instance-row${server.id === selectedServerId ? " is-selected" : ""}`;
    row.dataset.serverId = server.id;
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.setAttribute("aria-pressed", server.id === selectedServerId ? "true" : "false");

    const identity = document.createElement("div");
    identity.className = "instance-name-edit";
    const dot = document.createElement("span");
    dot.className = "status-dot";
    dot.setAttribute("aria-hidden", "true");

    const name = document.createElement("strong");
    name.textContent = server.name;
    const portTag = document.createElement("span");
    portTag.className = "instance-port-tag";
    portTag.textContent = `(:${server.port})`;
    const rename = document.createElement("button");
    rename.type = "button";
    rename.className = "btn btn-ghost btn-compact";
    rename.dataset.renameServer = server.id;
    rename.textContent = "Rename";

    identity.append(dot, name, portTag, rename);

    const actions = document.createElement("div");
    actions.className = "instance-actions";
    const pill = document.createElement("span");
    pill.className = "pill status-pill";
    pill.textContent = "Stopped";
    const start = document.createElement("button");
    start.type = "button";
    start.className = "btn btn-accent-outline";
    start.dataset.toast = "Instance control arrives in v1.3.";
    start.textContent = "Start";
    actions.append(pill, start);
    row.append(identity, actions);

    row.addEventListener("click", (event) => {
      if (event.target.closest("button, input")) return;
      if (selectedServerId !== server.id) {
        selectedServerId = server.id;
        persistServers();
        renderInstances();
      }
    });
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        row.click();
      }
    });

    list.append(row);
  });

  const current = selectedServer();
  if (current) list.append(renderInstancePanel(current));

  renderLogFilter();
  renderStandbyTable();
  renderLogs();
}

function renderInstancePanel(server) {
  const panel = document.createElement("div");
  panel.className = "instance instance-panel";
  panel.innerHTML = `
    <form class="settings-form" action="#" method="get" autocomplete="off">
      <label class="field field-full">
        <span class="label-slot" data-label="model"></span>
        <select disabled>
          <option value="">Select a .gguf model…</option>
          <option>No models scanned yet — library arrives in v1.2</option>
        </select>
      </label>
      <label class="field">
        <span class="label-slot" data-label="port"></span>
        <input type="number" id="instance-port" min="1" max="65535" />
      </label>
      <div class="field field-spacer" aria-hidden="true"></div>
      <label class="field field-full field-slider">
        <span class="slider-label">
          <span class="label-slot" data-label="context"></span>
          <output id="context-readout" for="context-length">4,096</output>
        </span>
        <input type="range" id="context-length" min="512" max="32768" step="512" data-slider="context" data-readout="context-readout" />
      </label>
      <label class="field field-full field-slider">
        <span class="slider-label">
          <span class="label-slot" data-label="layers"></span>
          <output id="layers-readout" for="gpu-layers">33</output>
        </span>
        <input type="range" id="gpu-layers" min="0" max="99" step="1" data-slider="layers" data-readout="layers-readout" />
      </label>
      <label class="field field-full field-slider">
        <span class="slider-label">
          <span class="label-slot" data-label="temperature"></span>
          <output id="temp-readout" for="temperature">0.70</output>
        </span>
        <input type="range" id="temperature" min="0" max="2" step="0.05" data-slider="temp" data-readout="temp-readout" />
      </label>
    </form>
    <details class="drawer">
      <summary>Advanced &amp; GPU Settings</summary>
      <div class="drawer-body">
        <label class="field">
          <span class="label-slot" data-label="power"></span>
          <div class="input-suffix">
            <input type="number" id="instance-power" min="0" />
            <span>W</span>
          </div>
        </label>
        <label class="field field-full">
          <span class="label-slot" data-label="flags"></span>
          <input type="text" id="instance-flags" placeholder="--flash-attn --no-mmap" />
        </label>
        <label class="check-field field-full">
          <input type="checkbox" id="instance-standby" />
          <span>Enable Standby Model</span>
        </label>
        <label class="field field-full" id="instance-standby-wrap">
          <span>Standby Model</span>
          <select id="instance-standby-model"></select>
        </label>
        <p class="hint">Power limits and custom flags are applied in v1.5. Standby assignments are saved on this device.</p>
      </div>
    </details>
    <div class="output-log">
      <div class="output-log-head">Output Log</div>
      <pre class="console" id="instance-console"></pre>
    </div>
  `;

  const labelMap = {
    model: "Model",
    port: "Port",
    context: "Context Length",
    layers: "GPU Layers",
    temperature: "Temperature",
    power: "GPU Power Limit",
    flags: "Extra llama-server flags",
  };
  panel.querySelectorAll(".label-slot").forEach((slot) => {
    const key = slot.dataset.label;
    slot.replaceWith(labelled(labelMap[key], key));
  });

  const port = panel.querySelector("#instance-port");
  const context = panel.querySelector("#context-length");
  const layers = panel.querySelector("#gpu-layers");
  const temp = panel.querySelector("#temperature");
  const power = panel.querySelector("#instance-power");
  const flags = panel.querySelector("#instance-flags");
  const standby = panel.querySelector("#instance-standby");
  const standbyWrap = panel.querySelector("#instance-standby-wrap");
  const standbyModel = panel.querySelector("#instance-standby-model");
  const consoleBox = panel.querySelector("#instance-console");

  port.value = String(server.port);
  context.value = String(server.context);
  layers.value = String(server.layers);
  temp.value = String(server.temperature);
  power.value = String(server.powerLimit);
  flags.value = server.extraFlags;
  standby.checked = server.standbyEnabled;
  standbyWrap.hidden = !server.standbyEnabled;
  fillStandbySelect(standbyModel, server.standbyModel);
  consoleBox.textContent = `—  ${serverLabel(server)} selected
—  telemetry stream pending · v1.1
—  instance control pending · v1.3`;

  panel.querySelector(".settings-form").addEventListener("submit", (event) => event.preventDefault());

  port.addEventListener("change", () => {
    const next = Number(port.value);
    if (!Number.isFinite(next) || next < 1 || next > 65535) {
      port.value = String(server.port);
      return;
    }
    if (servers.some((other) => other.id !== server.id && Number(other.port) === next)) {
      showToast(`Port ${next} is already used by another server.`);
      port.value = String(server.port);
      return;
    }
    server.port = next;
    persistServers();
    renderInstances();
  });

  power.addEventListener("change", () => {
    server.powerLimit = Number(power.value) || 0;
    persistServers();
  });
  flags.addEventListener("input", () => {
    server.extraFlags = flags.value;
    persistServers();
  });
  standby.addEventListener("change", () => {
    server.standbyEnabled = standby.checked;
    if (!standby.checked) server.standbyModel = "";
    persistServers();
    renderInstances();
  });
  standbyModel.addEventListener("change", () => {
    server.standbyModel = standbyModel.value;
    persistServers();
    renderStandbyTable();
  });

  bindSliders(panel);
  return panel;
}

function beginRename(serverId) {
  const row = document.querySelector(`.instance-row[data-server-id="${CSS.escape(serverId)}"]`);
  const server = servers.find((item) => item.id === serverId);
  if (!row || !server) return;
  const title = row.querySelector("strong");
  if (!title) return;
  const input = document.createElement("input");
  input.type = "text";
  input.value = server.name;
  input.maxLength = 80;
  input.setAttribute("aria-label", "Server name");
  title.replaceWith(input);
  input.focus();
  input.select();

  const commit = () => {
    const name = input.value.trim().slice(0, 80);
    if (name) {
      server.name = name;
      persistServers();
    }
    renderInstances();
  };
  input.addEventListener("blur", commit);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      input.blur();
    }
    if (event.key === "Escape") {
      input.value = server.name;
      input.blur();
    }
  });
}

function openAddModal() {
  const modal = document.getElementById("add-server-modal");
  if (!modal) return;
  document.getElementById("new-server-name").value = "";
  document.getElementById("new-server-port").value = String(nextPort());
  document.getElementById("new-server-standby").checked = false;
  document.getElementById("new-standby-wrap").hidden = true;
  document.getElementById("new-server-standby-model").value = "";
  modal.hidden = false;
  document.getElementById("new-server-name").focus();
}

function closeAddModal() {
  const modal = document.getElementById("add-server-modal");
  if (modal) modal.hidden = true;
  document.getElementById("add-server-btn")?.focus();
}

function addServer(event) {
  event.preventDefault();
  const name = document.getElementById("new-server-name")?.value.trim().slice(0, 80);
  const port = Number(document.getElementById("new-server-port")?.value);
  const standbyEnabled = Boolean(document.getElementById("new-server-standby")?.checked);
  const standbyModel = standbyEnabled
    ? document.getElementById("new-server-standby-model")?.value || ""
    : "";

  if (!name) {
    showToast("Please enter a server name.");
    return;
  }
  if (!Number.isFinite(port) || port < 1 || port > 65535) {
    showToast("Please enter a port between 1 and 65535.");
    return;
  }
  if (servers.some((server) => Number(server.port) === port)) {
    showToast(`Port ${port} is already in use.`);
    return;
  }

  const server = normalizeServer({
    id: `srv-${Date.now()}`,
    name,
    port,
    standbyEnabled,
    standbyModel,
  });
  servers.push(server);
  selectedServerId = server.id;
  persistServers();
  appendLog("INFO", server.name, server.id, `server added ${serverLabel(server)} · shell only`);
  closeAddModal();
  renderInstances();
  showToast(`${serverLabel(server)} added.`);
}

function initUploadShell() {
  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("gguf-file");
  if (!dropzone || !fileInput) return;

  const notice = () => showToast("Model upload arrives in v1.2.");

  dropzone.addEventListener("click", (event) => {
    event.preventDefault();
    notice();
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      notice();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-hover");
    });
  });

  ["dragleave", "drop"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-hover");
      if (type === "drop") notice();
    });
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length) notice();
    fileInput.value = "";
  });
}

function init() {
  applyTheme(localStorage.getItem(THEME_KEY) || "copper");
  servers = loadServers();
  selectedServerId = localStorage.getItem(SELECTED_KEY) || servers[0]?.id;
  persistServers();

  const initial = window.location.hash.replace("#", "") || "dashboard";
  switchTab(initial, { updateHash: false });

  document.querySelector(".tabs")?.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-tab]");
    if (btn) switchTab(btn.dataset.tab);
  });

  window.addEventListener("hashchange", () => {
    switchTab(window.location.hash.replace("#", "") || "dashboard", {
      updateHash: false,
    });
  });

  document.body.addEventListener("click", (event) => {
    const rename = event.target.closest("[data-rename-server]");
    if (rename) {
      event.preventDefault();
      event.stopPropagation();
      beginRename(rename.dataset.renameServer);
      return;
    }

    const load = event.target.closest("[data-open-load-menu]");
    if (load) {
      event.preventDefault();
      event.stopPropagation();
      openLoadMenu(load);
      return;
    }

    if (!event.target.closest("#app-menu")) closeMenu();
    if (!event.target.closest(".help-tip, #float-tip")) hideTip();

    const closeModal = event.target.closest("[data-close-modal]");
    if (closeModal) {
      event.preventDefault();
      closeAddModal();
    }

    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn) {
      event.preventDefault();
      event.stopPropagation();
      if (tipAnchor === tipBtn && !document.getElementById("float-tip")?.hidden) hideTip();
      else {
        hideTip();
        placeTip(tipBtn);
      }
      return;
    }

    const trigger = event.target.closest("[data-toast]");
    if (trigger) {
      event.preventDefault();
      showToast(trigger.dataset.toast);
    }
  });

  document.body.addEventListener("mouseover", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn && window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      placeTip(tipBtn);
    }
  });
  document.body.addEventListener("mouseout", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (!tipBtn) return;
    if (window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      const next = event.relatedTarget;
      if (next && (tipBtn.contains(next) || next.closest?.("#float-tip"))) return;
      hideTip();
    }
  });
  document.body.addEventListener("focusin", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn) placeTip(tipBtn);
  });
  document.body.addEventListener("focusout", (event) => {
    const tipBtn = event.target.closest(".help-tip");
    if (tipBtn && !event.relatedTarget?.closest?.(".help-tip, #float-tip")) hideTip();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    hideTip();
    closeMenu();
    if (!document.getElementById("add-server-modal")?.hidden) closeAddModal();
  });

  window.addEventListener("resize", () => {
    if (tipAnchor && !document.getElementById("float-tip")?.hidden) placeTip(tipAnchor);
    paintIdleCharts();
  });

  document.querySelectorAll("form").forEach((form) => {
    form.addEventListener("submit", (event) => event.preventDefault());
  });

  document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
  });

  document.querySelectorAll("[data-backend]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-backend]").forEach((other) => {
        const active = other === btn;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-checked", active ? "true" : "false");
      });
    });
  });

  document.querySelector(".market-toolbar .chip-row")?.addEventListener("click", (event) => {
    const chip = event.target.closest(".chip");
    if (!chip) return;
    chip.parentElement.querySelectorAll(".chip").forEach((other) => {
      const active = other === chip;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-pressed", active ? "true" : "false");
    });
  });

  document.querySelector(".chip-row-levels")?.addEventListener("click", (event) => {
    const chip = event.target.closest("[data-level]");
    if (!chip) return;
    logState.level = chip.dataset.level;
    chip.parentElement.querySelectorAll("[data-level]").forEach((other) => {
      const active = other === chip;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-pressed", active ? "true" : "false");
    });
    renderLogs();
  });

  document.getElementById("log-filter")?.addEventListener("change", (event) => {
    logState.instance = event.target.value;
    renderLogs();
  });

  document.getElementById("log-search")?.addEventListener("input", (event) => {
    logState.query = event.target.value;
    renderLogs();
  });

  document.getElementById("log-pause")?.addEventListener("click", (event) => {
    event.preventDefault();
    logState.paused = !logState.paused;
    event.currentTarget.textContent = logState.paused ? "Resume" : "Pause";
    showToast(
      logState.paused
        ? "Log viewer paused. Live streaming arrives in v1.4."
        : "Log viewer resumed. Live streaming arrives in v1.4.",
    );
  });

  document.getElementById("log-clear")?.addEventListener("click", () => clearLogs());
  document.getElementById("settings-clear-logs")?.addEventListener("click", () => clearLogs());

  document.getElementById("log-copy")?.addEventListener("click", async () => {
    try {
      await copyText(logPlainText());
      showToast("Log copied to clipboard.");
    } catch {
      showToast("Unable to copy the log.");
    }
  });

  const onDownload = () => {
    downloadLogs();
    showToast("Downloaded the current UI log. Persistent log files arrive in v1.4.");
  };
  document.getElementById("log-download")?.addEventListener("click", onDownload);
  document.getElementById("settings-download-logs")?.addEventListener("click", onDownload);

  document.getElementById("router-port")?.addEventListener("input", updateRouterPreview);
  document.getElementById("log-retention")?.addEventListener("change", persistLogSettings);

  document.getElementById("add-server-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    openAddModal();
  });
  document.getElementById("add-server-form")?.addEventListener("submit", addServer);
  document.getElementById("new-server-standby")?.addEventListener("change", (event) => {
    document.getElementById("new-standby-wrap").hidden = !event.target.checked;
  });

  initUploadShell();
  applyLogSettings();
  bindSliders(document);
  updateRouterPreview();
  logState.lines.push({
    time: nowStamp(),
    level: "INFO",
    source: servers[0].name,
    instance: servers[0].id,
    msg: `status=stopped · ${serverLabel(servers[0])}`,
  });
  renderInstances();
  paintIdleCharts();
}

init();
