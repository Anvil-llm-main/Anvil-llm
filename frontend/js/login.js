const CLI_HINT = "Lost your recovery key? Run this on the host: cd /opt/llm-dash && python3 -m backend.reset_password --disable-login";
const THEME_KEY = "llm-dash-theme";
const THEMES = new Set(["copper", "steel", "emerald", "high-contrast"]);

function applyTheme() {
  const saved = localStorage.getItem(THEME_KEY) || "copper";
  document.documentElement.dataset.theme = THEMES.has(saved) ? saved : "copper";
}

function $(id) {
  return document.getElementById(id);
}

function setText(id, value) {
  const el = $(id);
  if (el) el.textContent = value ?? "";
}

function setError(message) {
  const el = $("auth-error");
  if (!el) return;
  const text = String(message || "");
  el.textContent = text;
  el.hidden = !text;
}

function showView(mode) {
  $("auth-login-form") && ($("auth-login-form").hidden = mode !== "login");
  $("auth-setup-form") && ($("auth-setup-form").hidden = mode !== "setup");
  $("auth-reset-form") && ($("auth-reset-form").hidden = mode !== "reset");
  if ($("auth-recovery")) $("auth-recovery").hidden = mode !== "recovery";
  const titles = {
    login: "Sign In",
    setup: "Create Admin Account",
    reset: "Reset Password",
    recovery: "Save your recovery key",
  };
  setText("auth-title", titles[mode] || "AnvilLLM");
  setError("");
  const forgot = $("auth-forgot");
  if (forgot) forgot.hidden = mode !== "login";
  const back = $("auth-back-login");
  if (back) back.hidden = mode !== "reset";
  const cli = $("auth-cli-hint");
  if (cli) {
    cli.textContent = CLI_HINT;
    cli.hidden = mode !== "reset";
  }
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { ...options, headers, credentials: "same-origin" });
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!response.ok) {
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg || JSON.stringify(item)).join("; ")
      : (detail && typeof detail === "object" ? detail.message : detail) || data?.message || response.statusText;
    throw new Error(message || "Request failed.");
  }
  return data;
}

function formValues(form) {
  const data = {};
  form.querySelectorAll("input").forEach((input) => {
    data[input.name || input.id] = input.value;
  });
  return data;
}

async function copyText(value) {
  const text = String(value || "");
  if (!text) return false;
  try {
    await navigator.clipboard.writeText(text);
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
    return ok;
  }
}

function goHome() {
  window.location.replace("/");
}

async function onLogin(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setError("");
  try {
    await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username: values.username, password: values.password }),
    });
    goHome();
  } catch (error) {
    setError(error.message || "Could not sign in.");
  }
}

async function onSetup(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setError("");
  if (values.password !== values.confirm) {
    setError("Passwords do not match.");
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
    form.reset();
    setText("auth-recovery-key", data.recovery_key || "");
    showView("recovery");
  } catch (error) {
    setError(error.message || "Could not create the admin account.");
  }
}

async function onReset(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  setError("");
  if (values.password !== values.confirm) {
    setError("Passwords do not match.");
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
    form.reset();
    setText("auth-recovery-key", data.recovery_key || "");
    showView("recovery");
  } catch (error) {
    setError(error.message || "Could not reset the password.");
  }
}

async function initLogin() {
  applyTheme();
  $("auth-login-form")?.addEventListener("submit", onLogin);
  $("auth-setup-form")?.addEventListener("submit", onSetup);
  $("auth-reset-form")?.addEventListener("submit", onReset);
  $("auth-forgot")?.addEventListener("click", (event) => {
    event.preventDefault();
    showView("reset");
  });
  $("auth-back-login")?.addEventListener("click", (event) => {
    event.preventDefault();
    showView("login");
  });
  $("auth-recovery-copy")?.addEventListener("click", async (event) => {
    event.preventDefault();
    await copyText($("auth-recovery-key")?.textContent);
  });
  $("auth-recovery-done")?.addEventListener("click", (event) => {
    event.preventDefault();
    goHome();
  });
  const cli = $("auth-cli-hint");
  if (cli) cli.textContent = CLI_HINT;

  try {
    const status = await api("/api/auth/status");
    if (status.authenticated || (!status.login_required && status.has_account)) {
      goHome();
      return;
    }
    showView(status.has_account ? "login" : "setup");
  } catch {
    showView("login");
  }
}

initLogin();
