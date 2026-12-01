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
    subtitle: "Router, access control, accent theme, and updates.",
  },
};

const THEME_KEY = "llm-dash-theme";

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

const THEMES = new Set(["copper", "steel", "high-contrast"]);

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
  const accent = getComputedStyle(document.documentElement)
    .getPropertyValue("--accent")
    .trim() || "#d97736";
  const grid = "#262b33";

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

  document.querySelectorAll(".settings-form").forEach((form) => {
    form.addEventListener("submit", (event) => event.preventDefault());
  });

  document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
  });

  document.getElementById("log-clear")?.addEventListener("click", () => {
    const viewer = document.getElementById("log-viewer");
    if (viewer) viewer.textContent = "—  log cleared";
  });

  document.getElementById("log-copy")?.addEventListener("click", async () => {
    const viewer = document.getElementById("log-viewer");
    const text = viewer?.textContent?.trim() || "";
    try {
      await copyText(text);
      showToast("Log copied to clipboard.");
    } catch {
      showToast("Unable to copy the log.");
    }
  });

  window.addEventListener("resize", paintIdleCharts);
  paintIdleCharts();
}

init();
