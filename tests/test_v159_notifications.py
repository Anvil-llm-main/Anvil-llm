"""v1.5.9a: Notifications → Clear really clears, and stays cleared after a reload.

Reported on a live v1.5.8 install: "Clear notifications doesn't work". Root cause: Recent Activity
lived only in memory, and Copy to Local re-announced every finished copy job on each page load
(the server keeps finished jobs; the browser forgot it had shown them), so cleared items and their
badge came straight back. Fix: the list and Clear persist (localStorage), event notifications carry
a stable key that is never re-added once cleared, finished copies are acknowledged on the server
(like downloads since v1.5.5), and repeats are counted instead of listed again."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "frontend" / "js"
NODE = shutil.which("node")

PRELUDE = r"""
const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
const noop = () => {};
globalThis.document = {
  getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
  addEventListener: noop, body: { append: noop },
};
globalThis.window = globalThis;
globalThis.addEventListener = noop;
globalThis.matchMedia = () => ({ matches: false });
"""

STUB_MARKET = """export const beginDownloadPoll = () => {}, cancelMarketplaceDownload = () => {}, getActiveDownloads = () => [],
  getDownloadJobs = () => [], onDownloadsChange = () => {}, setDownloadPollKeepAlive = () => {};"""
STUB_COPY = """export const beginCopyPoll = () => {}, cancelCopy = () => {}, getActiveCopies = () => [],
  onCopiesChange = () => {}, setCopyPollKeepAlive = () => {};"""


def _run(script: str):
    if not NODE:
        pytest.skip("node is required")
    with tempfile.TemporaryDirectory(prefix="anvil-notify-") as tmp:
        root = Path(tmp)
        (root / "notifications.js").write_text((JS / "notifications.js").read_text())
        (root / "marketplace.js").write_text(STUB_MARKET)
        (root / "copy_local.js").write_text(STUB_COPY)
        (root / "run.mjs").write_text(PRELUDE + script)
        result = subprocess.run([NODE, "run.mjs"], cwd=tmp, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_clear_stays_cleared_after_reload():
    out = _run(r"""
const a = await import("./notifications.js?load=1");
a.initNotifications({});
a.pushNotification({ title: "Copied Qwen to local disk", kind: "success", key: "copy:c1:done" });
a.pushNotification({ title: "Server A stopped with an error", kind: "error" });
const before = a.getActivity().length;
a.clearActivity();
const afterClear = a.getActivity().length;
// "reload": a fresh module instance with the same localStorage, then the copy poller re-announces.
const b = await import("./notifications.js?load=2");
b.initNotifications({});
const afterReload = b.getActivity().length;
const readded = b.pushNotification({ title: "Copied Qwen to local disk", kind: "success", key: "copy:c1:done" });
const fresh = b.pushNotification({ title: "Copied Llama to local disk", kind: "success", key: "copy:c2:done" });
console.log(JSON.stringify({ before, afterClear, afterReload, readded, fresh, final: b.getActivity().map((i) => i.title) }));
""")
    assert out["before"] == 2 and out["afterClear"] == 0 and out["afterReload"] == 0
    assert out["readded"] is False and out["fresh"] is True
    assert out["final"] == ["Copied Llama to local disk"]


def test_uncleared_activity_survives_reload_and_repeats_are_counted():
    out = _run(r"""
const a = await import("./notifications.js?load=1");
a.initNotifications({});
for (let i = 0; i < 3; i += 1) a.pushNotification({ title: "Download failed", detail: "x.gguf", kind: "error" });
a.pushNotification({ title: "Server B started", kind: "success" });
const b = await import("./notifications.js?load=2");
b.initNotifications({});
console.log(JSON.stringify(b.getActivity().map((i) => [i.title, i.count || 1])));
""")
    assert out == [["Server B started", 1], ["Download failed", 3]]


def test_frontend_wiring():
    notify = (JS / "notifications.js").read_text()
    copy = (JS / "copy_local.js").read_text()
    index = (ROOT / "frontend" / "index.html").read_text()
    assert 'id="notify-clear"' in index
    assert 'getElementById("notify-clear")?.addEventListener("click"' in notify
    assert "rememberClearedKeys(activity.map((item) => item.key)" in notify and "loadActivity();" in notify
    assert 'window.addEventListener("storage"' in notify  # Clear in one tab clears the others
    assert "isCopyAcknowledged(job)" in copy and "/ack`" in copy and copy.count("      key,\n") == 3
    assert ".notify-count" in (ROOT / "frontend" / "css" / "styles.css").read_text()


def test_copy_job_ack_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_DASH_DATA_DIR", str(tmp_path))
    from fastapi.testclient import TestClient

    from backend.main import app
    from backend.models import copy_local

    client = TestClient(app)
    with copy_local._lock:
        copy_local._jobs["jdone"] = {"id": "jdone", "model_id": "m", "name": "Qwen.gguf", "status": "done", "started": time.monotonic()}
        copy_local._jobs["jrun"] = {"id": "jrun", "model_id": "m", "name": "Big.gguf", "status": "copying", "started": time.monotonic()}
    try:
        listed = {job["id"]: job for job in client.get("/api/models/copy-local/jobs").json()["jobs"]}
        assert listed["jdone"]["acknowledged"] is False
        res = client.post("/api/models/copy-local/jobs/jdone/ack")
        assert res.status_code == 200 and res.json()["job"]["acknowledged"] is True
        listed = {job["id"]: job for job in client.get("/api/models/copy-local/jobs").json()["jobs"]}
        assert listed["jdone"]["acknowledged"] is True
        assert client.post("/api/models/copy-local/jobs/jrun/ack").status_code == 409
        assert client.post("/api/models/copy-local/jobs/nope/ack").status_code == 404
    finally:
        with copy_local._lock:
            copy_local._jobs.pop("jdone", None)
            copy_local._jobs.pop("jrun", None)
