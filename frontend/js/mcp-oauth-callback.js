(function () {
  var ok = document.body && document.body.getAttribute("data-ok") === "true";
  if (window.opener) {
    try {
      window.opener.postMessage({ source: "anvil-mcp-oauth", ok: ok }, window.location.origin);
    } catch (err) {
      /* the dashboard also polls MCP status */
    }
  }
  window.close();
})();
