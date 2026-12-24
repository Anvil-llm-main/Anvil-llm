/* v1.6.1: Token usage card (Settings → Servers & API). Totals on every tier; per-day and
 * per-model tables on Pro (the server only sends them when feature "token_tracking" is on). */

let api = null;
let showToast = () => {};
let loaded = false;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function n(value) {
  const num = Number(value) || 0;
  if (num >= 1e9) return `${(num / 1e9).toFixed(2)}B`;
  if (num >= 1e6) return `${(num / 1e6).toFixed(2)}M`;
  if (num >= 1e4) return `${(num / 1e3).toFixed(1)}k`;
  return num.toLocaleString();
}

function tile(label, sums) {
  return el("div", { class: "token-tile" },
    el("span", { class: "token-tile-label", text: label }),
    el("strong", { text: n(sums.total_tokens) }),
    el("small", { class: "hint", text: `${n(sums.prompt_tokens)} prompt · ${n(sums.completion_tokens)} completion · ${n(sums.requests)} requests` }));
}

function table(head, rows, empty = "No requests recorded yet in this period.") {
  const body = rows.length
    ? rows.map((cells) => el("tr", {}, ...cells.map((c) => el("td", { text: c }))))
    : [el("tr", { class: "token-empty-row" }, el("td", { class: "token-empty", colspan: head.length, text: empty }))];
  return el("div", { class: "table-scroll" },
    el("table", { class: "token-table" },
      el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col", text: h })))),
      el("tbody", {}, ...body)));
}

async function load() {
  if (!api) return;
  const days = document.getElementById("token-usage-days")?.value || "30";
  const totals = document.getElementById("token-usage-totals");
  const detail = document.getElementById("token-usage-detail");
  const hint = document.getElementById("token-usage-hint");
  const pro = document.getElementById("token-usage-pro");
  try {
    const data = await api(`/api/usage/tokens?days=${encodeURIComponent(days)}`);
    loaded = true;
    totals?.replaceChildren(tile("Today", data.today), tile("Last 7 days", data.last_7_days), tile(`Last ${data.days} days`, data.period));
    if (pro) pro.hidden = Boolean(data.pro);
    if (!data.pro) {
      detail?.replaceChildren();
      if (hint) hint.textContent = "Per-day and per-model breakdowns are a Pro feature.";
      return;
    }
    if (hint) hint.textContent = (data.per_day || []).length ? "Image requests are counted per request (stable-diffusion.cpp reports no token counts)." : "";
    detail?.replaceChildren(
      el("h3", { text: "Per model" }),
      table(["Model", "Requests", "Prompt", "Completion", "Total"], (data.per_model || []).map((r) => [
        `${r.model}${(r.kinds || []).includes("image") ? " (image)" : ""}`, n(r.requests), n(r.prompt_tokens), n(r.completion_tokens), n(r.total_tokens),
      ])),
      el("h3", { text: "Per day" }),
      table(["Day", "Requests", "Prompt", "Completion", "Total"], (data.per_day || []).map((r) => [r.day, n(r.requests), n(r.prompt_tokens), n(r.completion_tokens), n(r.total_tokens)])),
      el("h3", { text: "Per client" }),
      table(["Client", "Requests", "Prompt", "Completion", "Total"], (data.per_client || []).map((r) => [r.client, n(r.requests), n(r.prompt_tokens), n(r.completion_tokens), n(r.total_tokens)])),
    );
  } catch (error) {
    if (hint) hint.textContent = error.message || "Could not load token usage.";
  }
}

export function initTokenUsage(ctx) {
  api = ctx.api;
  showToast = ctx.showToast || showToast;
  const card = document.getElementById("token-usage-card");
  if (!card) return;
  document.getElementById("token-usage-refresh")?.addEventListener("click", load);
  document.getElementById("token-usage-days")?.addEventListener("change", load);
  document.getElementById("token-usage-clear")?.addEventListener("click", async () => {
    if (!window.confirm("Reset all recorded token counts?")) return;
    try {
      await api("/api/usage/tokens", { method: "DELETE" });
      showToast("Token counts reset.", "info");
      load();
    } catch (error) {
      showToast(error.message, "error");
    }
  });
  // Load on first open (the card starts collapsed) and whenever the licence changes.
  card.addEventListener("click", () => { if (!loaded) load(); });
  window.addEventListener("anvil:license", () => { if (loaded) load(); });
}

export function refreshTokenUsage() {
  return load();
}
