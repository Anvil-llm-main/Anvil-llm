/* v1.5.6: zero-downtime updates — "Updating…" banner + automatic reconnect.
 *
 * Any open tab (not just the one that pressed Update) learns about a restart from the
 * telemetry socket ("restarting" event sent just before the service restarts) or from the
 * socket dropping while /api/health stops answering. It shows a small banner instead of
 * failing requests, polls /api/health, and reloads once the dashboard is back (always after
 * an announced restart, so the new version's UI is loaded). llama-server keeps running.
 */
const POLL_MS = 1500;
const GIVE_UP_MS = 5 * 60 * 1000;
let banner = null;
let pollTimer = null;
let state = null; // { reason, toVersion, since, announced }
let loadedVersion = "";

function el() {
  if (banner) return banner;
  banner = document.createElement("div");
  banner.className = "restart-banner";
  banner.id = "restart-banner";
  banner.setAttribute("role", "status");
  banner.setAttribute("aria-live", "polite");
  banner.hidden = true;
  const dot = document.createElement("span");
  dot.className = "spinner-dot";
  const text = document.createElement("span");
  text.className = "restart-banner-text";
  banner.append(dot, text);
  document.body.append(banner);
  return banner;
}

function show(message) {
  // The tab that pressed Update already shows the full update overlay.
  const overlay = document.getElementById("anvil-update-overlay");
  if (overlay && !overlay.hidden) return;
  const node = el();
  node.querySelector(".restart-banner-text").textContent = message;
  node.hidden = false;
}

function hide() {
  if (banner) banner.hidden = true;
}

function label() {
  if (!state) return "Reconnecting to Anvil-LLM…";
  const target = state.toVersion ? ` to v${String(state.toVersion).replace(/^v/i, "")}` : "";
  if (state.reason === "update") return `Updating Anvil-LLM${target}… your models stay loaded. Reconnecting automatically.`;
  if (state.reason === "rollback") return `Rolling back Anvil-LLM${target}… reconnecting automatically.`;
  if (state.announced) return "Anvil-LLM is restarting… reconnecting automatically.";
  return "Lost connection to Anvil-LLM — reconnecting…";
}

async function healthVersion() {
  const res = await fetch(`/api/health?t=${Date.now()}`, { cache: "no-store", credentials: "same-origin" });
  if (!res.ok) throw new Error(String(res.status));
  const data = await res.json().catch(() => ({}));
  return String(data.version || "").replace(/^v/i, "").trim();
}

async function poll() {
  clearTimeout(pollTimer);
  pollTimer = null;
  if (!state) return;
  try {
    const version = await healthVersion();
    const changed = Boolean(version && loadedVersion && version !== loadedVersion);
    if (changed || state.announced) {
      // An announced restart can still answer from the old process for a moment.
      if (!changed && Date.now() - state.since < 4000) throw new Error("old process");
      show(version ? `Back online on v${version} — reloading…` : "Back online — reloading…");
      setTimeout(() => window.location.reload(), 600);
      state = null;
      return;
    }
    state = null;
    hide();
    window.dispatchEvent(new CustomEvent("anvil:reconnected"));
    return;
  } catch {
    if (Date.now() - state.since > GIVE_UP_MS) {
      show("Anvil-LLM has not come back yet. Check the service, then reload this page.");
      return;
    }
    show(label());
  }
  pollTimer = setTimeout(poll, POLL_MS);
}

export function setLoadedVersion(version) {
  loadedVersion = String(version || "").replace(/^v/i, "").trim();
}

/** The server announced a restart (telemetry "restarting" event). */
export function noteRestarting(payload = {}) {
  state = { reason: payload.reason || "restart", toVersion: payload.to_version || "", since: Date.now(), announced: true };
  show(label());
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, POLL_MS);
}

/** The telemetry socket dropped: check health before saying anything. */
export async function noteConnectionLost() {
  if (state) return;
  try {
    await healthVersion();
  } catch {
    state = { reason: "lost", since: Date.now(), announced: false };
    show(label());
    clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, POLL_MS);
  }
}

export function isReconnecting() {
  return Boolean(state);
}
