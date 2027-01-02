/* MCP tools panel (built-in plugin). No inline scripts or styles (CSP). */

function esc(value) {
  return String(value == null ? "" : value)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

function parsePairs(text, sep) {
  const out = {};
  String(text || "").split(/\r?\n/).forEach((line) => {
    const i = line.indexOf(sep);
    if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  });
  return out;
}

export default function mount(el, api) {
  el.innerHTML = `
    <div class="mcp-panel">
      <p class="mcp-hint">Add MCP servers here. Their tools are offered to your models on <code>/v1/chat/completions</code>
        (see <strong>Plugin tools</strong> on this page for when). Tools that change things need approval unless you allow them.</p>
      <h4 class="mcp-heading">Servers</h4>
      <div class="mcp-list" data-mcp-list>Loading…</div>
      <details class="mcp-add" data-mcp-form-wrap>
        <summary class="btn btn-accent-outline mcp-add-btn"><span aria-hidden="true">+</span> <span data-mcp-form-title>Add an MCP server</span></summary>
        <form class="mcp-form" data-mcp-form autocomplete="off">
          <input type="hidden" name="id">
          <label class="form-row"><span>Name</span><input name="name" required maxlength="60" placeholder="e.g. Files"></label>
          <label class="form-row"><span>Connection</span>
            <select name="transport">
              <option value="auto">URL (auto: Streamable HTTP, then SSE)</option>
              <option value="http">URL (Streamable HTTP)</option>
              <option value="sse">URL (older HTTP + SSE)</option>
              <option value="stdio">Local program on the Anvil machine (stdio)</option>
            </select></label>
          <div data-mcp-url>
            <label class="form-row"><span>URL</span><input name="url" placeholder="https://example.com/mcp"></label>
            <label class="form-row"><span>Auth</span>
              <select name="auth_type">
                <option value="none">None</option>
                <option value="bearer">Bearer header</option>
                <option value="oauth">OAuth</option>
              </select></label>
            <label class="form-row"><span>Headers (one per line, Name: value)</span>
              <textarea name="headers" rows="2" placeholder="Authorization: Bearer YOUR_TOKEN"></textarea></label>
            <p class="mcp-small" data-mcp-headers-note hidden>Saved headers are hidden. Leave this empty to keep them, or type new ones to replace them.</p>
            <div data-mcp-oauth hidden>
              <label class="form-row"><span>Client id (optional if the server allows registration)</span><input name="oauth_client_id"></label>
              <label class="form-row"><span>Client secret (optional)</span><input name="oauth_client_secret" type="password" autocomplete="off"></label>
              <label class="form-row"><span>Scopes (optional)</span><input name="oauth_scopes" placeholder="optional scopes"></label>
              <p class="mcp-small">Redirect URI: <code data-mcp-redirect></code></p>
            </div>
          </div>
          <div data-mcp-stdio hidden>
            <label class="form-row"><span>Command line</span><input name="cmdline" placeholder="npx -y @modelcontextprotocol/server-filesystem /path/to/folder"></label>
            <label class="form-row"><span>Working folder (optional)</span><input name="cwd"></label>
            <label class="form-row"><span>Environment (one per line, KEY=value)</span>
              <textarea name="env" rows="2" placeholder="API_KEY=YOUR_TOKEN"></textarea></label>
            <p class="mcp-small" data-mcp-env-note hidden>Saved values are hidden. Leave this empty to keep them, or type new ones to replace them.</p>
            <p class="mcp-small">The program runs on the Anvil-LLM machine with Anvil's user account. Only add programs you trust.</p>
          </div>
          <label class="mcp-check"><span>Connected (switch off to keep it saved but off)</span><input type="checkbox" class="switch-input" role="switch" name="enabled" checked></label>
          <label class="mcp-check"><span>Let this server's tools run without approval (treat them as read-only)</span><input type="checkbox" class="switch-input" role="switch" name="trusted"></label>
          <div class="mcp-actions">
            <button type="submit" class="btn btn-accent">Save and connect</button>
            <button type="button" class="btn btn-ghost" data-mcp-cancel>Cancel</button>
          </div>
        </form>
      </details>
    </div>`;

  const list = el.querySelector("[data-mcp-list]");
  const form = el.querySelector("[data-mcp-form]");
  const wrap = el.querySelector("[data-mcp-form-wrap]");
  const title = el.querySelector("[data-mcp-form-title]");
  let servers = [];

  function showTransport() {
    const stdio = form.transport.value === "stdio";
    el.querySelector("[data-mcp-url]").hidden = stdio;
    el.querySelector("[data-mcp-stdio]").hidden = !stdio;
  }
  form.transport.addEventListener("change", showTransport);
  form.auth_type.addEventListener("change", () => {
    el.querySelector("[data-mcp-oauth]").hidden = form.auth_type.value !== "oauth";
  });
  window.addEventListener("message", (event) => {
    if (event.origin === window.location.origin && event.data?.source === "anvil-mcp-oauth") refresh();
  });
  window.setInterval(() => {
    if (servers.some((server) => server.auth_type === "oauth" && server.oauth_status !== "connected")) refresh();
  }, 3000);

  function resetForm() {
    form.reset();
    form.id.value = "";
    form.enabled.checked = true;
    title.textContent = "Add an MCP server";
    el.querySelector("[data-mcp-headers-note]").hidden = true;
    el.querySelector("[data-mcp-env-note]").hidden = true;
    showTransport();
    el.querySelector("[data-mcp-oauth]").hidden = form.auth_type.value !== "oauth";
  }

  function oauthLabel(server) {
    if (server.oauth_status === "connected") {
      const when = server.oauth_expires_at ? new Date(server.oauth_expires_at * 1000).toLocaleString() : "";
      return when ? `OAuth connected, expires ${when}` : "OAuth connected";
    }
    return "OAuth needs sign-in";
  }

  function render() {
    if (!servers.length) {
      list.innerHTML = '<p class="mcp-small">No MCP servers yet.</p>';
      return;
    }
    list.innerHTML = servers.map((s) => {
      const where = s.transport === "stdio" ? esc([s.command, ...(s.args || [])].join(" ")) : esc(s.url);
      const tools = (s.tools || []).map((t) => `<li><code>${esc(t.name)}</code>${t.read_only ? "" : ' <span class="badge">changes things</span>'} <span class="mcp-small">${esc(t.description)}</span></li>`).join("");
      return `<div class="card mcp-server" data-id="${esc(s.id)}">
        <div class="mcp-row"><strong>${esc(s.name)}</strong>
          <span class="badge mcp-status mcp-${esc(s.status)}">${esc(s.status)}</span>
          <span class="mcp-small">${(s.tools || []).length} tool(s)</span></div>
        <div class="mcp-small mcp-where">${where}</div>
        ${s.error ? `<div class="mcp-error">${esc(s.error)}</div>` : ""}
        ${tools ? `<details><summary>Tools</summary><ul class="mcp-tools">${tools}</ul></details>` : ""}
        <div class="mcp-small">${s.auth_type === "oauth" ? esc(oauthLabel(s)) : ""}</div>
        <div class="mcp-actions">
          ${s.auth_type === "oauth" ? `<button type="button" class="btn btn-ghost btn-compact" data-act="oauth">${s.oauth_status === "connected" ? "Reconnect" : "Connect"}</button>
          <button type="button" class="btn btn-ghost btn-compact" data-act="oauth-off">Disconnect</button>` : ""}
          <button type="button" class="btn btn-ghost btn-compact" data-act="reconnect">Reconnect</button>
          <button type="button" class="btn btn-ghost btn-compact" data-act="edit">Edit</button>
          <button type="button" class="btn btn-danger btn-compact" data-act="delete">Remove</button>
        </div></div>`;
    }).join("");
  }

  async function refresh() {
    try {
      const data = await api.get("servers");
      servers = data.servers || [];
      render();
    } catch (err) {
      list.textContent = `Could not load MCP servers: ${err.message || err}`;
    }
  }

  list.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-act]");
    if (!btn) return;
    const id = btn.closest("[data-id]")?.dataset.id;
    const server = servers.find((s) => s.id === id);
    if (!server) return;
    if (btn.dataset.act === "oauth") {
      btn.disabled = true;
      try {
        const started = await api.post(`servers/${encodeURIComponent(id)}/oauth/start`, {});
        if (started.authorization_url) window.open(started.authorization_url, "anvil-mcp-oauth", "popup,width=520,height=720");
      } catch (err) { api.notify(err.message || "Could not start sign-in"); }
      btn.disabled = false;
      return;
    }
    if (btn.dataset.act === "oauth-off") {
      await api.post(`servers/${encodeURIComponent(id)}/oauth/disconnect`, {});
      await refresh();
      return;
    }
    if (btn.dataset.act === "reconnect") {
      btn.disabled = true;
      try { await api.post(`servers/${encodeURIComponent(id)}/reconnect`, {}); } catch (err) { api.notify(err.message || "Reconnect failed"); }
      await refresh();
    } else if (btn.dataset.act === "delete") {
      if (!window.confirm(`Remove ${server.name}? Its tools stop being offered to models.`)) return;
      await api.del(`servers/${encodeURIComponent(id)}`);
      await refresh();
    } else if (btn.dataset.act === "edit") {
      resetForm();
      form.id.value = server.id;
      form.name.value = server.name;
      form.transport.value = server.transport || "auto";
      form.url.value = server.url || "";
      form.cmdline.value = [server.command, ...(server.args || [])].filter(Boolean).map((a) => (/\s/.test(a) ? `"${a}"` : a)).join(" ");
      form.cwd.value = server.cwd || "";
      form.enabled.checked = server.enabled !== false;
      form.trusted.checked = Boolean(server.trusted);
      form.auth_type.value = server.auth_type || ((server.header_names || []).length ? "bearer" : "none");
      form.oauth_client_id.value = server.oauth_client_id || "";
      form.oauth_scopes.value = server.oauth_scopes || "";
      el.querySelector("[data-mcp-oauth]").hidden = form.auth_type.value !== "oauth";
      el.querySelector("[data-mcp-headers-note]").hidden = !(server.header_names || []).length;
      el.querySelector("[data-mcp-env-note]").hidden = !(server.env_names || []).length;
      title.textContent = `Edit ${server.name}`;
      showTransport();
      wrap.open = true;
      form.name.focus();
    }
  });

  el.querySelector("[data-mcp-cancel]").addEventListener("click", () => {
    resetForm();
    wrap.open = false;
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const body = {
      id: form.id.value || null,
      name: form.name.value.trim(),
      transport: form.transport.value,
      url: form.url.value.trim(),
      cwd: form.cwd.value.trim(),
      enabled: form.enabled.checked,
      trusted: form.trusted.checked,
      auth_type: form.transport.value === "stdio" ? "none" : form.auth_type.value,
      oauth_client_id: form.oauth_client_id.value.trim(),
      oauth_scopes: form.oauth_scopes.value.trim(),
      command: "",
      args: [],
    };
    if (form.headers.value.trim() || !form.id.value) body.headers = parsePairs(form.headers.value, ":");
    if (form.oauth_client_secret.value) body.oauth_client_secret = form.oauth_client_secret.value;
    if (form.env.value.trim() || !form.id.value) body.env = parsePairs(form.env.value, "=");
    if (body.transport === "stdio") {
      try {
        const parsed = await api.post("parse-command", { line: form.cmdline.value, windows: /^[A-Za-z]:\\/.test(form.cmdline.value) });
        body.command = parsed.command;
        body.args = parsed.args;
      } catch (err) {
        api.notify(err.message || "Could not read the command line");
        return;
      }
    }
    const submit = form.querySelector("button[type=submit]");
    submit.disabled = true;
    try {
      const res = await api.post("servers", body);
      const s = res.server || {};
      api.notify(s.status === "connected" ? `${s.name}: connected, ${(s.tools || []).length} tool(s)` : `${s.name}: ${s.error || s.status}`);
      resetForm();
      wrap.open = false;
    } catch (err) {
      api.notify(err.message || "Save failed");
    } finally {
      submit.disabled = false;
      await refresh();
    }
  });

  resetForm();
  api.get("oauth/redirect").then((data) => {
    const slot = el.querySelector("[data-mcp-redirect]");
    if (slot) slot.textContent = data.redirect_uri || "";
  }).catch(() => {});
  refresh();
  const timer = window.setInterval(refresh, 15000);
  return () => window.clearInterval(timer);
}
