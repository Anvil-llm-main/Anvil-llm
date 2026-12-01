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
    subtitle: "Appearance, routing, security, and updates.",
  },
};

const THEME_KEY = "llm-dash-theme";
const THEMES = new Set(["copper", "steel", "high-contrast"]);

const STANDBY_LOGS = [
  { time: "02:54:01", level: "INFO", source: "system", instance: "all", msg: "dashboard shell online" },
  { time: "02:54:01", level: "INFO", source: "system", instance: "all", msg: "waiting for live stream · v1.4" },
  { time: "02:54:02", level: "INFO", source: "default-instance", instance: "default-instance", msg: "status=stopped · process control arrives in v1.3" },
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
      row.innerHTML = `<span class="log-time">${line.time}</span>  <span class="log-level">${line.level.padEnd(5, " ")}</span>  <span class="log-source">${line.source.padEnd(18, " ")}</span>  ${line.msg}`;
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

function updateRouterPreview() {
  const port = document.getElementById("router-port")?.value || "8080";
  const host = window.location.hostname || "localhost";
  const base = `http://${host}:${port}/v1`;
  const endpoint = document.getElementById("router-endpoint");
  const chat = document.getElementById("router-endpoint-chat");
  if (endpoint) endpoint.textContent = base;
  if (chat) chat.textContent = `${base}/chat/completions`;
}

function initSliders() {
  document.querySelectorAll("input[data-slider]").forEach((input) => {
    updateSlider(input);
    input.addEventListener("input", () => updateSlider(input));
  });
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
    const trigger = event.target.closest("[data-toast]");
    if (!trigger) return;
    event.preventDefault();
    showToast(trigger.dataset.toast);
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

  document.getElementById("log-clear")?.addEventListener("click", () => {
    logState.lines = [];
    renderLogs();
  });

  document.getElementById("log-copy")?.addEventListener("click", async () => {
    try {
      await copyText(logPlainText());
      showToast("Log copied to clipboard.");
    } catch {
      showToast("Unable to copy the log.");
    }
  });

  document.getElementById("log-download")?.addEventListener("click", () => {
    const blob = new Blob([`${logPlainText()}\n`], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "llm-dash-logs.txt";
    document.body.append(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  });

  document.getElementById("router-port")?.addEventListener("input", updateRouterPreview);

  initSliders();
  initUploadShell();
  updateRouterPreview();
  renderLogs();

  window.addEventListener("resize", paintIdleCharts);
  paintIdleCharts();
}

init();
