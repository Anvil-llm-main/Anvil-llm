const CLI_HINT = "Lost your recovery key? Run this on the host: cd /opt/llm-dash && python3 -m backend.reset_password --disable-login";

let hooks = {};
let authState = {
  login_required: false,
  has_account: false,
  authenticated: false,
  username: null,
};
let bound = false;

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
  const signedIn = authState.authenticated && authState.username;
  const status = $("user-status");
  const setup = $("user-setup");
  const logout = $("user-logout");
  const btn = $("user-btn");
  if (status) {
    if (signedIn) status.textContent = `Signed in as ${authState.username}`;
    else if (!authState.login_required) status.textContent = "Login disabled (LAN mode)";
    else status.textContent = "Sign in required";
  }
  if (setup) {
    setup.hidden = Boolean(authState.has_account && authState.login_required && signedIn);
    setup.textContent = authState.has_account ? "Sign In" : "Set up login";
    if (authState.has_account && !authState.login_required && !signedIn) {
      setup.hidden = false;
      setup.textContent = "Sign In";
    }
    if (!authState.has_account) {
      setup.hidden = false;
      setup.textContent = "Set up login";
    }
    if (signedIn) setup.hidden = true;
  }
  if (logout) logout.hidden = !signedIn;
  if (btn) {
    btn.title = signedIn ? `Signed in as ${authState.username}` : "Account";
    btn.setAttribute("aria-label", signedIn ? `Account menu, signed in as ${authState.username}` : "Account menu");
  }

  setToggle("toggle-auth", authState.login_required);
  const indicator = $("auth-settings-status");
  if (indicator) {
    if (signedIn && authState.login_required) indicator.textContent = `Login required · signed in as ${authState.username}`;
    else if (authState.login_required) indicator.textContent = "Login required · not signed in";
    else if (authState.has_account) indicator.textContent = `Login disabled (LAN mode)${signedIn ? ` · signed in as ${authState.username}` : ""}`;
    else indicator.textContent = "Login disabled (LAN mode) · no admin account yet";
  }
  const secured = $("auth-secured-actions");
  if (secured) secured.hidden = !signedIn;

  const screen = $("auth-screen");
  if (authState.login_required && !authState.authenticated) {
    document.body.classList.add("auth-locked");
    if (screen && screen.hidden) showAuthScreen(authState.has_account ? "login" : "setup");
  } else if (!recoveryVisible()) {
    document.body.classList.remove("auth-locked");
    if (screen) screen.hidden = true;
  }
}

function recoveryVisible() {
  const panel = $("auth-recovery");
  return Boolean(panel && !panel.hidden);
}

function showAuthScreen(mode) {
  const screen = $("auth-screen");
  if (!screen) return;
  screen.hidden = false;
  document.body.classList.add("auth-locked");
  $("auth-login-form") && ($("auth-login-form").hidden = mode !== "login");
  $("auth-setup-form") && ($("auth-setup-form").hidden = mode !== "setup");
  $("auth-reset-form") && ($("auth-reset-form").hidden = mode !== "reset");
  if ($("auth-recovery")) $("auth-recovery").hidden = mode !== "recovery";
  const titles = {
    login: "Sign In",
    setup: "Set up admin account",
    reset: "Reset password",
    recovery: "Save your recovery key",
  };
  setText("auth-title", titles[mode] || "AnvilLLM");
  setText("auth-error", "");
  const forgot = $("auth-forgot");
  if (forgot) forgot.hidden = mode !== "login";
  const back = $("auth-back-login");
  if (back) back.hidden = mode === "login" || mode === "recovery";
  const cli = $("auth-cli-hint");
  if (cli) cli.hidden = mode !== "reset" && mode !== "login";
  closeUserMenu();
}

function hideAuthScreen() {
  if (authState.login_required && !authState.authenticated) return;
  const screen = $("auth-screen");
  if (screen) screen.hidden = true;
  document.body.classList.remove("auth-locked");
}

function showRecovery(key, { stayOnScreen = false } = {}) {
  if (!key) return;
  setText("auth-recovery-key", key);
  setText("auth-settings-recovery-key", key);
  const settingsPanel = $("auth-settings-recovery");
  if (settingsPanel) settingsPanel.hidden = false;
  if (stayOnScreen || authState.login_required) {
    showAuthScreen("recovery");
    const panel = $("auth-recovery");
    if (panel) panel.hidden = false;
  }
  hooks.showToast?.("Save this one-time recovery key in a safe place.");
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
    field.style.position = "fixed";
    field.style.opacity = "0";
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
  if (authState.login_required) showAuthScreen(authState.has_account ? "login" : "setup");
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
  setText("auth-error", "");
  try {
    const data = await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username: values.username, password: values.password }),
    });
    applyAuthState(data);
    form.reset();
    hideAuthScreen();
    hooks.showToast?.(`Signed in as ${data.username}.`);
    hooks.onAuthenticated?.();
  } catch (error) {
    setText("auth-error", error.message || "Could not sign in.");
  }
}

async function onSetup(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setText("auth-error", "");
  if (values.password !== values.confirm) {
    setText("auth-error", "Passwords do not match.");
    return;
  }
  try {
    const data = await api("/api/auth/setup", {
      method: "POST",
      body: JSON.stringify({
        username: values.username,
        password: values.password,
        login_required: true,
      }),
    });
    applyAuthState(data);
    form.reset();
    showRecovery(data.recovery_key, { stayOnScreen: true });
    hooks.onAuthenticated?.();
  } catch (error) {
    setText("auth-error", error.message || "Could not create the admin account.");
  }
}

async function onReset(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setText("auth-error", "");
  if (values.password !== values.confirm) {
    setText("auth-error", "Passwords do not match.");
    return;
  }
  try {
    const data = await api("/api/auth/reset-password", {
      method: "POST",
      body: JSON.stringify({
        username: values.username,
        recovery_key: values.recovery_key,
        new_password: values.password,
      }),
    });
    applyAuthState(data);
    form.reset();
    showRecovery(data.recovery_key, { stayOnScreen: true });
    hooks.showToast?.("Password reset. Save the new recovery key.");
    hooks.onAuthenticated?.();
  } catch (error) {
    setText("auth-error", error.message || "Could not reset the password.");
  }
}

async function onLogout() {
  try {
    const data = await api("/api/auth/logout", { method: "POST", body: "{}" });
    applyAuthState({ ...data, authenticated: false, username: null });
    hooks.showToast?.("Signed out.");
    if (data.login_required) showAuthScreen("login");
    closeUserMenu();
  } catch (error) {
    hooks.showToast?.(error.message || "Could not sign out.");
  }
}

async function onToggleLoginRequired(event) {
  event.preventDefault();
  const want = !authState.login_required;
  if (want && !authState.has_account) {
    showAuthScreen("setup");
    return;
  }
  if (want && !authState.authenticated) {
    showAuthScreen("login");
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
    hooks.showToast?.("New passwords do not match.", "error");
    return;
  }
  try {
    await api("/api/auth/change-password", {
      method: "POST",
      body: JSON.stringify({ current_password: current, new_password: next }),
    });
    form.reset();
    hooks.showToast?.("Password saved.");
  } catch (error) {
    hooks.showToast?.(error.message || "Could not change the password.", "error");
  }
}

async function onRegenerateKey(event) {
  event.preventDefault();
  try {
    const data = await api("/api/auth/regenerate-recovery-key", { method: "POST", body: "{}" });
    showRecovery(data.recovery_key);
  } catch (error) {
    hooks.showToast?.(error.message || "Could not regenerate the recovery key.", "error");
  }
}

function closeUserMenu() {
  const pop = $("user-popover");
  const btn = $("user-btn");
  if (pop) pop.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function toggleUserMenu() {
  const pop = $("user-popover");
  const btn = $("user-btn");
  if (!pop || !btn) return;
  const open = pop.hidden;
  pop.hidden = !open;
  btn.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) hooks.closeNotifications?.();
}

function bindAuth() {
  if (bound) return;
  bound = true;
  $("auth-login-form")?.addEventListener("submit", onLogin);
  $("auth-setup-form")?.addEventListener("submit", onSetup);
  $("auth-reset-form")?.addEventListener("submit", onReset);
  $("auth-forgot")?.addEventListener("click", (event) => {
    event.preventDefault();
    showAuthScreen("reset");
  });
  $("auth-back-login")?.addEventListener("click", (event) => {
    event.preventDefault();
    showAuthScreen(authState.has_account ? "login" : "setup");
  });
  $("auth-recovery-copy")?.addEventListener("click", (event) => {
    event.preventDefault();
    copyText($("auth-recovery-key")?.textContent);
  });
  $("auth-settings-recovery-copy")?.addEventListener("click", (event) => {
    event.preventDefault();
    copyText($("auth-settings-recovery-key")?.textContent);
  });
  $("auth-recovery-done")?.addEventListener("click", (event) => {
    event.preventDefault();
    if ($("auth-recovery")) $("auth-recovery").hidden = true;
    hideAuthScreen();
  });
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
    if (!authState.has_account) showAuthScreen("setup");
    else showAuthScreen("login");
  });
  $("toggle-auth")?.addEventListener("click", onToggleLoginRequired);
  $("auth-password-form")?.addEventListener("submit", onChangePassword);
  $("auth-regenerate-key")?.addEventListener("click", onRegenerateKey);
  document.addEventListener("click", (event) => {
    const wrap = $("user-wrap");
    if (wrap && !wrap.contains(event.target)) closeUserMenu();
  });
  const cli = $("auth-cli-hint");
  if (cli) cli.textContent = CLI_HINT;
}

export { closeUserMenu };

export async function initAuth(nextHooks) {
  hooks = nextHooks || {};
  bindAuth();
  try {
    await refreshStatus();
  } catch (error) {
    hooks.showToast?.(error.message || "Could not load sign-in status.");
  }
  return currentAuth();
}
