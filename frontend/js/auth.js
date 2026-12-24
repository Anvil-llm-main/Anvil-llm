let hooks = {};
let authState = {
  login_required: false,
  has_account: false,
  authenticated: false,
  username: null,
};
let bound = false;
let setupEnablesLogin = false;

function api(path, options) {
  return hooks.api(path, options);
}

function $(id) {
  return document.getElementById(id);
}

function setText(id, value) {
  const el = $(id);
  if (el) el.textContent = value ?? "";
}

function setHidden(id, hidden) {
  const el = $(id);
  if (el) el.hidden = Boolean(hidden);
}

function setToggle(id, on) {
  const btn = $(id);
  if (!btn) return;
  btn.classList.toggle("is-on", on);
  btn.setAttribute("aria-checked", on ? "true" : "false");
}

function setHint(id, message) {
  const el = $(id);
  if (!el) return;
  const text = String(message || "");
  el.textContent = text;
  el.hidden = !text;
}

function notice(message, kind, detail) {
  hooks.showToast?.(message, kind, detail, { notify: false });
}

export function currentAuth() {
  return { ...authState };
}

export function applyAuthState(payload) {
  if (!payload) return authState;
  authState = {
    login_required: Boolean(payload.login_required),
    has_account: Boolean(payload.has_account),
    authenticated: Boolean(payload.authenticated),
    username: payload.username || null,
  };
  renderAuthChrome();
  return authState;
}

function renderAuthChrome() {
  const signedIn = Boolean(authState.authenticated && authState.username);
  const status = $("user-status");
  if (status) {
    if (signedIn) status.textContent = `Signed in as ${authState.username}`;
    else if (!authState.login_required) status.textContent = "Login off (LAN mode)";
    else status.textContent = "Sign in required";
  }
  setHidden("user-change-password", !signedIn);
  setHidden("user-recovery-key", !signedIn);
  setHidden("user-logout", !signedIn);
  const setup = $("user-setup");
  if (setup) {
    if (!authState.has_account) {
      setup.hidden = false;
      setup.textContent = "Set up admin account";
    } else if (!signedIn) {
      setup.hidden = false;
      setup.textContent = "Sign In";
    } else {
      setup.hidden = true;
    }
  }
  const btn = $("user-btn");
  if (btn) {
    btn.title = signedIn ? `Signed in as ${authState.username}` : "Account";
    btn.setAttribute("aria-label", signedIn ? `Account menu, signed in as ${authState.username}` : "Account menu");
  }
  setToggle("toggle-auth", authState.login_required);
  const indicator = $("auth-settings-status");
  if (indicator) {
    if (signedIn) indicator.textContent = `Signed in as ${authState.username}`;
    else if (!authState.login_required) indicator.textContent = "Login off (LAN mode)";
    else indicator.textContent = "Sign in required";
  }
}

function openModal(id) {
  const modal = $(id);
  if (modal) modal.hidden = false;
}

function closeModal(id) {
  const modal = $(id);
  if (modal) modal.hidden = true;
}

function closeAccountModal() {
  closeModal("account-modal");
  $("auth-setup-form")?.reset();
  $("auth-login-form")?.reset();
  setHint("account-modal-error", "");
}

function openAccountModal(mode) {
  const isSetup = mode === "setup";
  setText("account-modal-title", isSetup ? "Set up admin account" : "Sign In");
  setText("account-modal-kicker", isSetup ? "Create the local admin account for this dashboard." : "Sign in to manage this account.");
  if ($("auth-setup-form")) $("auth-setup-form").hidden = !isSetup;
  if ($("auth-login-form")) $("auth-login-form").hidden = isSetup;
  setHint("account-modal-error", "");
  closeUserMenu();
  openModal("account-modal");
}

function openPasswordModal() {
  const form = $("auth-password-form");
  form?.reset();
  ["password-current", "password-new", "password-confirm"].forEach((id) => {
    const input = $(id);
    if (input) input.value = "";
  });
  setHint("password-modal-error", "");
  closeUserMenu();
  openModal("password-modal");
}

function showRecovery(key) {
  if (!key) return;
  setText("auth-recovery-key", key);
  setHint("recovery-modal-error", "");
  closeUserMenu();
  openModal("recovery-modal");
}

async function copyText(value) {
  const text = String(value || "");
  if (!text) return false;
  try {
    await navigator.clipboard.writeText(text);
    hooks.showToast?.("Recovery key copied.");
    return true;
  } catch {
    const field = document.createElement("textarea");
    field.value = text;
    field.setAttribute("readonly", "readonly");
    field.style.setProperty("position", "fixed");
    field.style.setProperty("opacity", "0");
    document.body.append(field);
    field.select();
    const ok = document.execCommand("copy");
    field.remove();
    hooks.showToast?.(ok ? "Recovery key copied." : "Could not copy the recovery key.");
    return ok;
  }
}

async function refreshStatus() {
  const data = await api("/api/auth/status");
  applyAuthState(data);
  return data;
}

export async function handleUnauthorized() {
  applyAuthState({ ...authState, authenticated: false, username: null });
  if (authState.login_required) {
    window.location.replace("/login");
  }
}

function formValues(form) {
  const data = {};
  form.querySelectorAll("input").forEach((input) => {
    data[input.name || input.id] = input.value;
  });
  return data;
}

async function onLogin(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setHint("account-modal-error", "");
  try {
    const data = await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username: values.username, password: values.password }),
    });
    applyAuthState(data);
    form.reset();
    closeAccountModal();
    notice(`Signed in as ${data.username}.`);
    hooks.onAuthenticated?.();
  } catch (error) {
    setHint("account-modal-error", error.message || "Could not sign in.");
  }
}

async function onSetup(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setHint("account-modal-error", "");
  if (values.password !== values.confirm) {
    setHint("account-modal-error", "Passwords do not match.");
    return;
  }
  try {
    const data = await api("/api/auth/setup", {
      method: "POST",
      body: JSON.stringify({
        username: values.username,
        password: values.password,
        login_required: Boolean(setupEnablesLogin),
      }),
    });
    applyAuthState(data);
    form.reset();
    closeAccountModal();
    showRecovery(data.recovery_key);
    hooks.onAuthenticated?.();
  } catch (error) {
    setHint("account-modal-error", error.message || "Could not create the admin account.");
  }
}

async function onLogout() {
  try {
    const data = await api("/api/auth/logout", { method: "POST", body: "{}" });
    applyAuthState({ ...data, authenticated: false, username: null });
    closeUserMenu();
    if (data.login_required) {
      window.location.replace("/login");
      return;
    }
    notice("Signed out.");
  } catch (error) {
    hooks.showToast?.(error.message || "Could not sign out.", "error");
  }
}

async function onToggleLoginRequired(event) {
  event.preventDefault();
  const want = !authState.login_required;
  if (want && !authState.has_account) {
    setupEnablesLogin = true;
    openAccountModal("setup");
    return;
  }
  if (want && !authState.authenticated) {
    openAccountModal("login");
    hooks.showToast?.("Sign in first, then turn on Login Required.");
    return;
  }
  try {
    const settings = await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({ login_required: want }),
    });
    applyAuthState({ ...authState, login_required: Boolean(settings.login_required) });
    hooks.showToast?.(want ? "Login Required is on." : "Login Required is off (LAN mode).");
  } catch (error) {
    hooks.showToast?.(error.message || "Could not update Login Required.");
  }
}

async function onChangePassword(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const current = $("password-current")?.value || "";
  const next = $("password-new")?.value || "";
  const confirm = $("password-confirm")?.value || "";
  if (next !== confirm) {
    setHint("password-modal-error", "New passwords do not match.");
    return;
  }
  try {
    await api("/api/auth/change-password", {
      method: "POST",
      body: JSON.stringify({ current_password: current, new_password: next }),
    });
    form.reset();
    closeModal("password-modal");
    hooks.showToast?.("Password saved.");
  } catch (error) {
    setHint("password-modal-error", error.message || "Could not change the password.");
  }
}

async function onRegenerateKey(event) {
  event.preventDefault();
  setHint("recovery-modal-error", "");
  try {
    const data = await api("/api/auth/regenerate-recovery-key", { method: "POST", body: "{}" });
    showRecovery(data.recovery_key);
  } catch (error) {
    setHint("recovery-modal-error", error.message || "Could not generate a new recovery key.");
    openModal("recovery-modal");
  }
}

/* v1.8.1e: the mobile top bar clips overflow, so the account menu is moved to
   document.body and positioned like the notifications popover. */
function mountUserPopover() {
  const pop = $("user-popover");
  if (pop && pop.parentElement !== document.body) {
    document.body.append(pop);
  }
}

function isMobileUserMenu() {
  return window.matchMedia("(max-width: 768px)").matches;
}

function positionUserPopover() {
  const btn = $("user-btn");
  const pop = $("user-popover");
  if (!btn || !pop || pop.hidden) return;
  mountUserPopover();
  const rect = btn.getBoundingClientRect();
  const topbar = document.querySelector(".topbar");
  const topAnchor = isMobileUserMenu()
    ? (topbar?.getBoundingClientRect().bottom ?? rect.bottom)
    : rect.bottom;
  const width = Math.min(Math.max(pop.offsetWidth || 220, 220), window.innerWidth - 16);
  let left = Math.round(rect.right - width);
  if (left < 8) left = 8;
  if (left + width > window.innerWidth - 8) left = Math.max(8, window.innerWidth - width - 8);
  pop.style.setProperty("--user-top", `${Math.round(topAnchor + 8)}px`);
  pop.style.setProperty("--user-left", `${left}px`);
}

function closeUserMenu() {
  const pop = $("user-popover");
  const btn = $("user-btn");
  if (pop) pop.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function openUserMenu() {
  const pop = $("user-popover");
  const btn = $("user-btn");
  if (!pop || !btn) return;
  mountUserPopover();
  pop.hidden = false;
  btn.setAttribute("aria-expanded", "true");
  hooks.closeNotifications?.();
  positionUserPopover();
}

function toggleUserMenu() {
  const pop = $("user-popover");
  if (!pop) return;
  if (pop.hidden) openUserMenu();
  else closeUserMenu();
}

function bindCloser(selector, closer) {
  document.querySelectorAll(selector).forEach((el) => {
    el.addEventListener("click", (event) => {
      event.preventDefault();
      closer();
    });
  });
}

/* v1.5.10j: "Stay signed in for" (Settings → Access & Security). */
const SESSION_LENGTH_LABELS = { "1": "1 day", "7": "7 days", "30": "30 days", "90": "90 days", never: "never expire" };

async function loadSessionLength() {
  const select = $("session-length");
  if (!select) return;
  try {
    const settings = await api("/api/settings");
    const value = String(settings.session_length || "7");
    select.value = SESSION_LENGTH_LABELS[value] ? value : "7";
  } catch {
    /* keep the HTML default (7 days) */
  }
}

async function loadTrustedProxies() {
  const input = $("trusted-proxies");
  if (!input) return;
  try {
    const settings = await api("/api/settings");
    if (document.activeElement !== input) input.value = String(settings.trusted_proxies || "");
  } catch {
    /* keep empty default */
  }
}

async function onTrustedProxiesChange(event) {
  const input = event.currentTarget;
  try {
    const settings = await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({ trusted_proxies: input.value }),
    });
    input.value = String(settings.trusted_proxies || "");
    hooks.showToast?.("Trusted proxies saved.");
  } catch (error) {
    hooks.showToast?.(error.message || "Could not save trusted proxies.", "error");
    loadTrustedProxies();
  }
}

async function onSessionLengthChange(event) {
  const select = event.currentTarget;
  const value = select.value;
  try {
    const settings = await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({ session_length: value }),
    });
    const saved = String(settings.session_length || value);
    select.value = SESSION_LENGTH_LABELS[saved] ? saved : "7";
    hooks.showToast?.(`Stay signed in for: ${SESSION_LENGTH_LABELS[saved] || saved}. Applies to new sign-ins and renewals.`);
  } catch (error) {
    hooks.showToast?.(error.message || "Could not save Stay signed in for.", "error");
    loadSessionLength();
  }
}

function bindAuth() {
  if (bound) return;
  bound = true;
  mountUserPopover();
  $("session-length")?.addEventListener("change", onSessionLengthChange);
  loadSessionLength();
  $("trusted-proxies")?.addEventListener("change", onTrustedProxiesChange);
  loadTrustedProxies();
  $("auth-login-form")?.addEventListener("submit", onLogin);
  $("auth-setup-form")?.addEventListener("submit", onSetup);
  $("auth-password-form")?.addEventListener("submit", onChangePassword);
  $("user-btn")?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    toggleUserMenu();
  });
  $("user-logout")?.addEventListener("click", (event) => {
    event.preventDefault();
    onLogout();
  });
  $("user-setup")?.addEventListener("click", (event) => {
    event.preventDefault();
    closeUserMenu();
    setupEnablesLogin = false;
    if (!authState.has_account) openAccountModal("setup");
    else openAccountModal("login");
  });
  $("user-change-password")?.addEventListener("click", (event) => {
    event.preventDefault();
    openPasswordModal();
  });
  $("user-recovery-key")?.addEventListener("click", (event) => {
    event.preventDefault();
    onRegenerateKey(event);
  });
  $("toggle-auth")?.addEventListener("click", onToggleLoginRequired);
  $("auth-recovery-copy")?.addEventListener("click", (event) => {
    event.preventDefault();
    copyText($("auth-recovery-key")?.textContent);
  });
  bindCloser("[data-close-password]", () => closeModal("password-modal"));
  bindCloser("[data-close-recovery]", () => closeModal("recovery-modal"));
  bindCloser("[data-close-account]", closeAccountModal);
  document.addEventListener("click", (event) => {
    const pop = $("user-popover");
    if (!pop || pop.hidden) return;
    if (event.target.closest("#user-wrap, #user-popover, #user-btn")) return;
    closeUserMenu();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const pop = $("user-popover");
    if (pop && !pop.hidden) closeUserMenu();
  });
  window.addEventListener("resize", () => {
    if (!$("user-popover")?.hidden) positionUserPopover();
  });
}

export { closeUserMenu };

export async function initAuth(nextHooks) {
  hooks = nextHooks || {};
  bindAuth();
  try {
    const status = await refreshStatus();
    if (status.login_required && !status.authenticated) {
      window.location.replace("/login");
    }
    return currentAuth();
  } catch (error) {
    hooks.showToast?.(error.message || "Could not load sign-in status.");
    return currentAuth();
  }
}
