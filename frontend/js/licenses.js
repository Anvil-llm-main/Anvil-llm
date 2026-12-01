const THEME_KEY = "llm-dash-theme";
const THEMES = new Set(["copper", "steel", "emerald", "high-contrast"]);

function applyTheme(theme) {
  const next = THEMES.has(theme) ? theme : "copper";
  document.documentElement.dataset.theme = next;
}

applyTheme(localStorage.getItem(THEME_KEY) || "copper");

fetch("/api/health")
  .then((response) => (response.ok ? response.json() : null))
  .then((data) => {
    const label = document.getElementById("licenses-version");
    if (label && data?.version) label.textContent = `Anvil-LLM v${data.version}`;
  })
  .catch(() => {});
