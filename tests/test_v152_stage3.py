"""v1.5.2 Stage 3: server-bar accordion, Library pills, Settings polish, telemetry history,
llama.cpp + Anvil-LLM updates / auto-updates, network drives, backup & restore, first-run
wizard, factory reset, and multi-modal engines (embeddings, image, STT, TTS)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sqlite3
import stat
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import __version__, config  # noqa: E402
from backend import backups, setup_wizard  # noqa: E402
from backend.engines import registry, runners  # noqa: E402
from backend.runner import llama, manager  # noqa: E402
from backend.runner.base import ServerRuntime  # noqa: E402
from backend.storage import mounts  # noqa: E402
from backend.telemetry import history  # noqa: E402
from backend.updater import anvil, core  # noqa: E402
from test_v150_stage1 import _free_port, _LiveServer, call  # noqa: E402

PROC_MOUNTS = textwrap.dedent(
    """\
    /dev/sda1 / ext4 rw,relatime 0 0
    systemd-1 /mnt/models autofs rw,relatime,fd=61 0 0
    //192.168.1.115/general/AI/models /mnt/models cifs ro,relatime,vers=3.1.1,username=aibackend-models 0 0
    tmpfs /run tmpfs rw,nosuid 0 0
    nas:/export/llm /srv/llm nfs4 rw,relatime 0 0
    """
)


def _run(coro):
    return asyncio.run(coro)


class _IsolatedData(unittest.TestCase):
    """Point the SQLite database and data dir at a temp folder (in-process app)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.models = self.root / "models"
        self.models.mkdir(parents=True)
        self._patches = [
            mock.patch.object(config, "DATA_DIR", self.data),
            mock.patch.object(config, "DB_PATH", self.data / "llm_dash.db"),
            mock.patch.object(config, "default_models_dir", lambda: self.models),
            mock.patch.dict(os.environ, {
                "LLM_DASH_DATA_DIR": str(self.data),
                "LLM_DASH_LLAMA_CORE_DIR": str(self.root / "llama-core"),
                "LLM_DASH_MOUNT_ROOT": str(self.root / "anvil-mounts"),
                "LLM_DASH_ENGINES_DIR": str(self.root / "engines"),
                "LLM_DASH_GITHUB_API": "http://127.0.0.1:9",
                "LLM_DASH_UPDATE_SCHEDULER": "0",
                "LLM_DASH_NO_SELF_RESTART": "1",
            }),
        ]
        for patch in self._patches:
            patch.start()
        config.ensure_layout()
        from backend.main import app

        self.client = TestClient(app)

    def tearDown(self):
        for patch in reversed(self._patches):
            patch.stop()
        with manager._LOCK:
            for key in [k for k in manager._RUNTIMES if k.startswith("t152-")]:
                manager._RUNTIMES.pop(key, None)
        self.tmp.cleanup()

    def db_mode(self, path: Path) -> int:
        return stat.S_IMODE(path.stat().st_mode)


# =============================================================================================
# 1. UI & Quality-of-Life polish (static frontend contract)
# =============================================================================================
class FrontendContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = (ROOT / "frontend/js/app.js").read_text()
        cls.stage3 = (ROOT / "frontend/js/stage3.js").read_text()
        cls.notify = (ROOT / "frontend/js/notifications.js").read_text()
        cls.index = (ROOT / "frontend/index.html").read_text()
        cls.css = (ROOT / "frontend/css/styles.css").read_text()
        cls.licenses = (ROOT / "frontend/licenses.html").read_text()

    def test_version_strings(self):
        self.assertEqual(__version__, f"{__version__}")
        self.assertIn(f'version = "{__version__}"', (ROOT / "pyproject.toml").read_text())
        self.assertIn(f'id="version-pill">v{__version__}', self.index)
        self.assertIn(f'id="dashboard-version">v{__version__}', self.index)
        self.assertIn(f'id="footer-version">Anvil-LLM v{__version__}', self.index)
        self.assertIn(f"Anvil-LLM v{__version__}", self.licenses)
        self.assertIn(f'"v{__version__}"', self.app)
        self.assertNotIn("Anvil LLM", self.index)
        self.assertNotIn("v1.5.1<", self.index)

    def test_server_bar_accordion(self):
        self.assertNotIn('settings.textContent = "Settings"', self.app)
        self.assertNotIn("dataset.settingsServer", self.app)
        self.assertIn("function makeServerChevron", self.app)
        self.assertIn("function isServerBarControl", self.app)
        self.assertIn("if (isServerBarControl(event.target, row)) return;", self.app)
        self.assertIn("toggleServerSettings(server.id);", self.app)
        # Interactive controls in the bar never toggle the drawer.
        for needle in ("button", "input", "select", "[data-capability]", ".cap-icon", ".radar-badge"):
            self.assertIn(needle, self.app.split("const SERVER_BAR_CONTROLS =", 1)[1].split(";", 1)[0])
        # Chevron comes right after Stop / Start.
        body = self.app.split("function renderInstances()", 1)[1].split("function ", 1)[0]
        self.assertLess(body.index('start.textContent = "Start"'), body.index("actions.append(makeServerChevron(server))"))
        self.assertLess(body.index('stop.textContent = "Stop"'), body.index("actions.append(makeServerChevron(server))"))
        self.assertIn(".server-chevron.is-open svg", self.css)
        self.assertIn("transform: rotate(180deg)", self.css)
        self.assertIn('row.setAttribute("aria-expanded"', self.app)

    def test_subtitle_updated(self):
        self.assertNotIn("saved on this device", self.index)
        self.assertIn("synced on the Anvil-LLM server", self.index)

    def test_library_pills_and_no_folder_column(self):
        self.assertNotIn("<th>Folder</th>", self.index)
        self.assertNotIn("folder.textContent = model.folder", self.app)
        self.assertIn("tr.append(checkCell, name, quant, size, actionsCell);", self.app)
        self.assertIn("pills.append(radarBadge(model.radar, { compact: true }), makeLocationPill(model));", self.app)
        self.assertIn("function makeLocationPill", self.app)
        self.assertIn("pill.title = `${where === \"LOCAL\" ? \"Local disk\" : \"Network share\"}: ${model?.path || model?.folder || \"\"}`", self.app)
        self.assertIn(".location-pill.is-nas", self.css)
        self.assertIn("td.colSpan = 5;", self.app)

    def test_settings_updates_card_polish(self):
        self.assertNotIn('id="updates-notes"', self.index)
        self.assertIn('id="updates-notes-btn"', self.index)
        self.assertIn('id="anvil-notes-btn"', self.index)
        self.assertIn('id="notes-modal"', self.index)
        self.assertIn("What's Changed", self.index)
        self.assertIn(".updates-actions {\n  margin-top: 18px;", self.css)
        self.assertIn(".updates-card #primary-gpu-field {\n  margin: 16px 0 18px;", self.css)
        self.assertIn(".updates-meta div {\n    flex-direction: column;", self.css)
        self.assertIn("export function openReleaseNotes", self.stage3)

    def test_telemetry_sparklines_clickable(self):
        self.assertIn('canvas.idle-chart[data-series]', self.stage3)
        self.assertIn('wrap.classList.add("is-history-link")', self.stage3)
        self.assertIn(".chart-wrap.is-history-link {\n  cursor: pointer;", self.css)
        self.assertIn('id="telemetry-history-modal"', self.index)
        for window in ('data-window="300"', 'data-window="900"', 'data-window="3600"'):
            self.assertIn(window, self.index)
        self.assertIn("/api/telemetry/history?window=", self.stage3)
        self.assertIn('tps: "tg"', self.stage3)

    def test_notifications_and_auto_updates_ui(self):
        self.assertIn('id="notify-updates-section"', self.index)
        self.assertIn("export function setUpdateNotices", self.notify)
        self.assertIn('apply.textContent = "Update"', self.notify)
        self.assertIn('info.textContent = "Info"', self.notify)
        for needle in ('id="auto-update-enabled"', 'id="auto-update-day"', 'id="auto-update-time"', 'id="auto-update-llama"', 'id="auto-update-anvil"', '<option value="daily">Daily</option>', '<option value="sat">Saturday</option>'):
            self.assertIn(needle, self.index)
        self.assertNotIn('id="auto-update-enabled" checked', self.index)
        self.assertIn("/api/updates/check-all", self.stage3)

    def test_storage_backup_wizard_reset_engine_ui(self):
        for needle in ('id="mount-form"', 'id="mount-readonly" checked', 'id="mount-guest"', 'id="mount-password"', 'id="backup-export"', 'id="backup-file"',
                       'id="setup-wizard-modal"', 'id="wizard-rerun"', 'id="factory-reset-modal"', 'id="reset-remove-models" />', 'id="reset-confirm"',
                       'id="engines-card"', 'id="image-test-btn"', 'id="tts-test-btn"', 'id="stt-test-btn"', 'id="embed-test-btn"'):
            self.assertIn(needle, self.index)
        self.assertNotIn('id="reset-remove-models" checked', self.index)
        self.assertIn('event.target.value !== "RESET"', self.stage3)
        self.assertIn("if (status?.show_wizard)", self.stage3)
        self.assertIn('import { applyOverview, checkAllUpdates, initStage3 } from "./stage3.js";', self.app)

    def test_themes_and_mobile_rules_present(self):
        for theme in ("copper", "steel", "emerald", "high-contrast"):
            self.assertIn(f'[data-theme="{theme}"]', self.css)
        self.assertIn('[data-theme="high-contrast"] .server-chevron', self.css)
        self.assertIn('[data-theme="high-contrast"] .location-pill', self.css)
        self.assertIn("@media (max-width: 640px) {\n  .mount-grid {", self.css)

    def test_csp_allows_inline_audio_preview(self):
        from backend.main import CSP

        self.assertIn("media-src 'self' data: blob:", CSP)
        self.assertIn("script-src 'self'", CSP)


# =============================================================================================
# 1b. LOCAL / NAS location detection
# =============================================================================================
class LocationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mounts_file = Path(self.tmp.name) / "mounts"
        self.mounts_file.write_text(PROC_MOUNTS)
        self.entries = mounts.read_proc_mounts(str(self.mounts_file))

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_location(self):
        self.assertEqual(mounts.model_location("/mnt/models/qwen", self.entries), "NAS")
        self.assertEqual(mounts.model_location("/srv/llm/foo", self.entries), "NAS")  # nfs4 outside /mnt
        self.assertEqual(mounts.model_location("/opt/llm-dash/models", self.entries), "LOCAL")
        self.assertEqual(mounts.model_location("/media/usb/models", self.entries), "NAS")

    def test_system_mounts_listed_as_managed_by_host(self):
        rows = mounts.system_mounts(self.entries)
        points = {row["mount_point"]: row for row in rows}
        self.assertIn("/mnt/models", points)
        self.assertTrue(points["/mnt/models"]["system_managed"])
        self.assertTrue(points["/mnt/models"]["read_only"])
        self.assertEqual(points["/mnt/models"]["fstype"], "cifs")

    def test_scanner_reports_location(self):
        from backend.models.scanner import describe_model

        folder = Path(self.tmp.name) / "local-models"
        folder.mkdir()
        model = folder / "tiny-Q4_K_M.gguf"
        model.write_bytes(b"GGUF" + b"\0" * 64)
        info = describe_model(model, str(folder))
        self.assertEqual(info["location"], "LOCAL")
        self.assertEqual(info["folder"], str(folder.resolve()))


# =============================================================================================
# 2. Telemetry history
# =============================================================================================
def _snapshot(ts, cpu=10.0, ram=40.0, tg=0.0, pp=0.0, gpus=None):
    gpus = gpus if gpus is not None else [{"index": 0, "util_percent": 50.0, "memory": {"used_mb": 4000, "total_mb": 8000, "percent": 50.0}}]
    return {
        "ts": ts,
        "host": {"cpu_percent": cpu, "memory": {"percent": ram}},
        "gpus": gpus,
        "gpu": gpus[0] if gpus else {},
        "throughput": {"tokens_per_sec": tg, "prompt_tokens_per_sec": pp},
    }


class TelemetryHistoryTests(unittest.TestCase):
    def setUp(self):
        history.clear()

    def tearDown(self):
        history.clear()

    def test_ring_buffer_window_and_stats(self):
        base = 1_000_000.0
        for i in range(600):
            history.record(_snapshot(base + i, cpu=float(i % 100), tg=float(i % 7), pp=100.0))
        data = history.get_history(300, series="cpu", max_points=1000)
        self.assertEqual(data["sample_count"], 301)
        self.assertEqual(data["series"], ["cpu"])
        self.assertEqual(data["stats"]["cpu"]["max"], 99.0)
        self.assertEqual(data["stats"]["cpu"]["min"], 0.0)
        self.assertEqual(data["stats"]["cpu"]["current"], 99.0)
        self.assertAlmostEqual(data["sample_interval_seconds"], 1.0)
        self.assertEqual(set(data["points"][0]), {"ts", "cpu"})
        full = history.get_history(3600)
        self.assertEqual(full["sample_count"], 600)
        self.assertEqual(set(full["stats"]), set(history.SERIES))
        self.assertEqual(full["stats"]["pp"]["avg"], 100.0)

    def test_downsampling_and_aliases(self):
        for i in range(2000):
            history.record(_snapshot(5000.0 + i, cpu=50.0))
        data = history.get_history(7200, series="tps", max_points=100)
        self.assertEqual(data["series"], ["tg"])
        self.assertEqual(len(data["points"]), 100)
        self.assertEqual(data["sample_count"], 2000)

    def test_buffer_is_bounded(self):
        with mock.patch.dict(os.environ, {"LLM_DASH_TELEMETRY_HISTORY_SECONDS": "120"}):
            for i in range(500):
                history.record(_snapshot(float(i)))
            self.assertEqual(history.get_history(86400)["sample_count"], 120)

    def test_gpu_filter_multi_gpu(self):
        gpus = [
            {"index": 0, "util_percent": 20.0, "memory": {"used_mb": 1000, "total_mb": 10000, "percent": 10.0}},
            {"index": 1, "util_percent": 80.0, "memory": {"used_mb": 9000, "total_mb": 10000, "percent": 90.0}},
        ]
        history.record(_snapshot(10.0, gpus=gpus))
        allp = history.get_history(60, gpu="all")["points"][0]
        self.assertEqual(allp["gpu"], 50.0)
        self.assertEqual(allp["vram"], 50.0)
        one = history.get_history(60, gpu="1")["points"][0]
        self.assertEqual((one["gpu"], one["vram"]), (80.0, 90.0))


# =============================================================================================
# 3. Updates: llama.cpp + Anvil-LLM, notices, schedule, apply/rollback
# =============================================================================================
class _FakeGitHub:
    """Tiny GitHub REST stand-in served from a background thread."""

    def __init__(self):
        self.routes: dict[str, tuple[int, bytes, str]] = {}
        self.requests: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                outer.requests.append((path, dict(self.headers)))
                status, body, ctype = outer.routes.get(path, (404, b'{"message":"Not Found"}', "application/json"))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def json(self, path, payload, status=200):
        self.routes[path] = (status, json.dumps(payload).encode(), "application/json")

    def raw(self, path, body: bytes, ctype="application/octet-stream", status=200):
        self.routes[path] = (status, body, ctype)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _release_tarball(version: str, marker: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        files = {
            "Anvil-llm-abc123/backend/__init__.py": f'"""Anvil-LLM"""\n\n__version__ = "{version}"\n',
            "Anvil-llm-abc123/backend/new_module.py": f"MARKER = '{marker}'\n",
            "Anvil-llm-abc123/frontend/index.html": f"<html>{marker}</html>",
            "Anvil-llm-abc123/requirements.txt": "fastapi>=0.115\n",
            "Anvil-llm-abc123/data/llm_dash.db": "SHOULD-NOT-BE-INSTALLED",
        }
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class AnvilUpdateTests(_IsolatedData):
    def setUp(self):
        super().setUp()
        self.gh = _FakeGitHub()
        self.install = self.root / "install"
        (self.install / "backend").mkdir(parents=True)
        (self.install / "frontend").mkdir()
        (self.install / "data").mkdir()
        (self.install / "backend" / "__init__.py").write_text('__version__ = "1.5.3a"\n')
        (self.install / "backend" / "old_module.py").write_text("OLD = True\n")
        (self.install / "frontend" / "index.html").write_text("<html>old</html>")
        (self.install / "requirements.txt").write_text("fastapi>=0.115\n")
        (self.install / "data" / "keep.txt").write_text("user data")
        self.env = mock.patch.dict(os.environ, {
            "LLM_DASH_GITHUB_API": self.gh.base,
            "LLM_DASH_INSTALL_ROOT": str(self.install),
            "LLM_DASH_ANVIL_REPO": "Benny254565/Anvil-llm",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.gh.close()
        super().tearDown()

    def _publish(self, version="1.6.0"):
        self.gh.raw("/repos/Benny254565/Anvil-llm/contents/backend/__init__.py", f'__version__ = "{version}"\n'.encode(), "text/plain")
        self.gh.json("/repos/Benny254565/Anvil-llm/releases/latest", {"tag_name": f"v{version}", "body": "## Changes\n- Faster things\n- Fixed bugs", "html_url": "https://github.com/x"})
        self.gh.json("/repos/Benny254565/Anvil-llm/commits", [{"sha": "abcdef1234", "commit": {"message": "Stage 4\n\nbody"}}])

    def test_version_helpers(self):
        self.assertGreater(anvil.parse_version("1.6.0"), anvil.parse_version("1.5.2"))
        self.assertEqual(anvil.parse_version("v1.5.10"), (1, 5, 10))
        self.assertEqual(anvil.llama_build_number("b7215"), 7215)
        self.assertEqual(anvil.llama_build_number("version: 7100 (abc123)"), 7100)
        self.assertIsNone(anvil.llama_build_number("Not installed"))

    def test_check_finds_newer_version(self):
        self._publish("9.9.0")
        result = _run(anvil.check_anvil())
        self.assertTrue(result["update_available"])
        self.assertEqual(result["latest_version"], "9.9.0")
        self.assertEqual(result["status"], "update-available")
        self.assertIn("Faster things", result["notes"])
        self.assertEqual(result["commits"], ["abcdef1 Stage 4"])
        status = self.client.get("/api/updates/status").json()
        self.assertEqual(status["app_version"], f"{__version__}")
        self.assertTrue(status["anvil"]["update_available"])
        self.assertIn("schedule", status)
        notices = [n for n in status["notices"] if n["component"] == "Anvil-LLM"]
        self.assertEqual(len(notices), 1)
        self.assertEqual(notices[0]["apply_url"], "/api/updates/anvil/apply")

    def test_check_up_to_date(self):
        self._publish(__version__)
        result = _run(anvil.check_anvil())
        self.assertFalse(result["update_available"])
        self.assertEqual(result["status"], "up-to-date")

    def test_private_repo_and_token(self):
        result = _run(anvil.check_anvil())  # 404 from fake GitHub
        self.assertEqual(result["status"], "private")
        self.assertIn("token", result["message"])
        resp = self.client.post("/api/updates/anvil/token", json={"token": "github_pat_" + "A" * 40})
        self.assertEqual(resp.json(), {"token_configured": True})
        token_file = self.data / "creds" / "github_token"
        self.assertEqual(self.db_mode(token_file), 0o600)
        self.assertNotIn("github_pat_", json.dumps(self.client.get("/api/updates/status").json()))
        self._publish("9.9.0")
        _run(anvil.check_anvil())
        auth = [h.get("Authorization") for p, h in self.gh.requests if p.endswith("__init__.py")]
        self.assertEqual(auth[-1], "Bearer github_pat_" + "A" * 40)
        self.assertEqual(self.client.post("/api/updates/anvil/token", json={"token": "bad token!"}).status_code, 400)
        self.client.post("/api/updates/anvil/token", json={"token": ""})
        self.assertFalse(token_file.exists())

    def test_offline_is_graceful(self):
        with mock.patch.dict(os.environ, {"LLM_DASH_GITHUB_API": "http://127.0.0.1:9"}):
            result = _run(anvil.check_anvil())
        self.assertEqual(result["status"], "offline")
        self.assertFalse(result["update_available"])
        payload = self.client.post("/api/updates/check-all").json()
        self.assertIn("anvil", payload)
        self.assertTrue(payload["llama_error"])  # llama.cpp check also offline, but no 5xx

    def test_apply_tarball_backs_up_and_preserves_data(self):
        self._publish("9.9.0")
        self.gh.raw("/repos/Benny254565/Anvil-llm/tarball/main", _release_tarball("9.9.0", "NEWCODE"), "application/x-gzip")
        result = _run(anvil.apply_anvil(restart=True))
        self.assertEqual(result["to_version"], "9.9.0")
        self.assertFalse(result["restarting"])  # not under systemd in tests
        self.assertTrue(result["restart_required"])
        self.assertIn('"9.9.0"', (self.install / "backend" / "__init__.py").read_text())
        self.assertTrue((self.install / "backend" / "new_module.py").exists())
        self.assertFalse((self.install / "backend" / "old_module.py").exists())
        self.assertEqual((self.install / "data" / "keep.txt").read_text(), "user data")
        self.assertFalse((self.install / "data" / "llm_dash.db").exists())
        snap = Path(result["db_snapshot"])
        self.assertTrue(snap.exists())
        self.assertEqual(self.db_mode(snap), 0o600)
        backup = Path(result["code_backup"])
        self.assertEqual(self.db_mode(backup), 0o600)
        self.assertTrue(anvil.anvil_status()["backup_available"])
        rolled = _run(anvil.rollback_anvil(restart=False))
        self.assertEqual(rolled["to_version"], "1.5.3a")
        self.assertTrue((self.install / "backend" / "old_module.py").exists())
        self.assertFalse((self.install / "backend" / "new_module.py").exists())

    def test_apply_rejects_non_anvil_archive(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            data = b"hello"
            info = tarfile.TarInfo("x/readme.txt")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        self.gh.raw("/repos/Benny254565/Anvil-llm/tarball/main", buf.getvalue())
        with self.assertRaises(HTTPException) as ctx:
            _run(anvil.apply_anvil(restart=False))
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("old", (self.install / "frontend" / "index.html").read_text())


class LlamaUpdateTests(_IsolatedData):
    def test_llama_update_info(self):
        status = {"release": {"tag": "b7300", "asset": {"name": "x.tgz"}, "notes": "n"}, "llama_server": {"status": "installed", "version": "version: 7200 (abc)"}}
        info = anvil.llama_update_info(status)
        self.assertTrue(info["update_available"])
        status["llama_server"]["version"] = "version: 7300 (abc)"
        self.assertFalse(anvil.llama_update_info(status)["update_available"])
        status["llama_server"] = {"status": "missing"}
        self.assertTrue(anvil.llama_update_info(status)["update_available"])
        status["release"]["asset"] = None
        self.assertFalse(anvil.llama_update_info(status)["update_available"])

    def test_core_apply_stops_and_restarts_real_servers(self):
        calls = []

        async def fake_stage(body=None):
            calls.append("stage")
            return {"ok": True}

        async def fake_stop(sid, user=True):
            calls.append(("stop", sid, user))
            return {}

        async def fake_start(sid, body):
            calls.append(("start", sid, body.model))
            return {}

        rt = ServerRuntime(id="t152-real", status="running", emulated=False, model="/m/a.gguf", port=1234)
        from backend import servers_store

        servers_store.upsert_card({"id": "t152-real", "name": "Real", "port": 1234, "model": "/m/a.gguf"})
        servers_store.record_start("t152-real", {"id": "t152-real", "model": "/m/a.gguf", "port": 1234})
        with mock.patch.object(core, "_read_cache", lambda: {"release": {"tag": "b1"}}), \
             mock.patch.object(core, "_real_llama_running", lambda: True), \
             mock.patch.object(core, "updates_stage", fake_stage), \
             mock.patch.object(core, "_status_payload", lambda cache=None: {}), \
             mock.patch.object(manager, "running_servers", lambda: [rt]), \
             mock.patch.object(manager, "stop_runtime", fake_stop), \
             mock.patch.object(manager, "start_server", fake_start):
            result = _run(anvil.apply_core(restart_servers=True))
        self.assertEqual(calls[0], ("stop", "t152-real", False))  # desired_running kept
        self.assertEqual(calls[1], "stage")
        self.assertEqual(calls[2], ("start", "t152-real", "/m/a.gguf"))
        self.assertEqual(result["restarted"], ["t152-real"])
        self.assertTrue(Path(result["db_snapshot"]).exists())


class ScheduleTests(_IsolatedData):
    def test_defaults_off(self):
        schedule = self.client.get("/api/updates/schedule").json()
        self.assertFalse(schedule["enabled"])
        self.assertEqual(schedule["day"], "sun")
        self.assertEqual(schedule["time"], "03:00")
        self.assertTrue(schedule["llama"])
        self.assertTrue(schedule["anvil"])
        self.assertIsNone(schedule["next_run"])

    def test_set_and_validate(self):
        ok = self.client.post("/api/updates/schedule", json={"enabled": True, "day": "daily", "time": "04:30", "anvil": False}).json()
        self.assertTrue(ok["enabled"])
        self.assertEqual((ok["day"], ok["time"], ok["anvil"], ok["llama"]), ("daily", "04:30", False, True))
        self.assertTrue(ok["next_run"])
        self.assertEqual(self.client.post("/api/updates/schedule", json={"time": "25:00"}).status_code, 400)
        self.assertEqual(self.client.post("/api/updates/schedule", json={"day": "funday"}).status_code, 400)
        self.assertEqual(self.client.post("/api/updates/schedule", json={"day": "Monday"}).json()["day"], "mon")

    def test_is_due(self):
        schedule = {"enabled": True, "day": "sun", "time": "03:00", "last_run": None}
        sunday = datetime(2026, 12, 6, 3, 5)  # a Sunday
        self.assertTrue(anvil.is_due(schedule, sunday))
        self.assertFalse(anvil.is_due(schedule, datetime(2026, 12, 6, 2, 59)))
        self.assertFalse(anvil.is_due(schedule, datetime(2026, 12, 6, 4, 30)))  # > 1h late
        self.assertFalse(anvil.is_due(schedule, datetime(2026, 12, 7, 3, 5)))  # Monday
        self.assertFalse(anvil.is_due({**schedule, "last_run": "2026-12-06 03:00"}, sunday))
        self.assertFalse(anvil.is_due({**schedule, "enabled": False}, sunday))
        self.assertTrue(anvil.is_due({**schedule, "day": "daily"}, datetime(2026, 12, 9, 3, 0)))

    def test_run_auto_update_backs_up_db_first(self):
        self.client.post("/api/updates/schedule", json={"enabled": True, "day": "daily", "time": "03:00"})
        order = []

        async def fake_check():
            order.append("llama-check")
            return {"release": {"tag": "b9", "asset": {"name": "a"}}, "llama_server": {"status": "missing"}}

        async def fake_apply_core(restart_servers=True):
            order.append(("apply-core", restart_servers))
            return {}

        async def fake_check_anvil():
            order.append("anvil-check")
            return {"update_available": False, "message": "Anvil-LLM v1.5.4 is up to date."}

        real_snapshot = backups.snapshot_db

        def spy_snapshot(label, **kw):
            order.append(("snapshot", label))
            return real_snapshot(label, **kw)

        with mock.patch.object(core, "updates_check", fake_check), mock.patch.object(anvil, "apply_core", fake_apply_core), \
             mock.patch.object(anvil, "check_anvil", fake_check_anvil), mock.patch.object(backups, "snapshot_db", spy_snapshot):
            result = _run(anvil.run_auto_update(now=datetime(2026, 12, 6, 3, 1)))
        self.assertEqual(order[0], ("snapshot", "pre-auto-update"))
        self.assertIn(("apply-core", True), order)
        self.assertEqual(result["llama"], "updated to b9")
        self.assertIn("up to date", result["anvil"])
        schedule = self.client.get("/api/updates/schedule").json()
        self.assertEqual(schedule["last_run"], "2026-12-06 03:01")
        self.assertEqual(schedule["last_result"]["llama"], "updated to b9")
        snaps = list((self.data / "backups").glob("llm_dash.db.pre-auto-update-*"))
        self.assertEqual(len(snaps), 1)
        self.assertEqual(self.db_mode(snaps[0]), 0o600)


# =============================================================================================
# 4. Network drives
# =============================================================================================
class MountTests(_IsolatedData):
    def setUp(self):
        super().setUp()
        self.mounts_file = self.root / "proc-mounts"
        self.mounts_file.write_text(PROC_MOUNTS)
        real = mounts.read_proc_mounts
        self._read = mock.patch.object(mounts, "read_proc_mounts", lambda path=None: real(str(self.mounts_file)))
        self._read.start()
        self.commands: list[list[str]] = []
        self.fail_mount = False

        def fake_run(argv, timeout=30.0):
            self.commands.append(list(argv))
            core_argv = argv[2:] if argv[:2] and argv[0].endswith("sudo") else argv
            if core_argv and core_argv[0] == "mount":
                if self.fail_mount:
                    return mock.Mock(returncode=32, stdout="", stderr="mount error(13): Permission denied secretpw")
                point = core_argv[-1]
                with open(self.mounts_file, "a") as handle:
                    handle.write(f"//{core_argv[-2]} {point} cifs ro,relatime 0 0\n")
            if core_argv and core_argv[0] == "umount":
                lines = [l for l in self.mounts_file.read_text().splitlines() if f" {core_argv[1]} " not in l]
                self.mounts_file.write_text("\n".join(lines) + "\n")
            if core_argv and core_argv[0] == "mkdir":
                Path(core_argv[-1]).mkdir(parents=True, exist_ok=True)
            return mock.Mock(returncode=0, stdout="", stderr="")

        self._runp = mock.patch.object(mounts, "run_command", fake_run)
        self._runp.start()

    def tearDown(self):
        self._runp.stop()
        self._read.stop()
        super().tearDown()

    def body(self, **kw):
        data = {"name": "nas1", "protocol": "smb", "host": "192.168.1.50", "share": "media/models", "username": "ben", "password": "secretpw"}
        data.update(kw)
        return data

    def test_validation_rules(self):
        bad = [
            dict(name="../evil"),
            dict(protocol="ftp"),
            dict(host="bad host;rm"),
            dict(share="a,b"),
            dict(mount_point="/mnt/models"),
            dict(mount_point="/etc/x"),
            dict(username="", guest=False),
            dict(options="exec"),
        ]
        for patch in bad:
            with self.subTest(patch=patch):
                with self.assertRaises(ValueError):
                    mounts.validate_body(mounts.MountBody(**self.body(**patch)), mounts.read_proc_mounts())
        spec = mounts.validate_body(mounts.MountBody(**self.body()), mounts.read_proc_mounts())
        self.assertTrue(spec["read_only"])  # default ON
        self.assertEqual(spec["mount_point"], str(self.root / "anvil-mounts" / "nas1"))
        nfs = mounts.validate_body(mounts.MountBody(**self.body(protocol="nfs", share="export/llm")), [])
        self.assertEqual((nfs["share"], nfs["username"], nfs["password"]), ("/export/llm", "", ""))

    def test_mount_command_never_contains_password(self):
        spec = mounts.validate_body(mounts.MountBody(**self.body()), [])
        cred = mounts.write_credentials("nas1", "ben", "secretpw")
        self.assertEqual(self.db_mode(cred), 0o600)
        self.assertEqual(self.db_mode(cred.parent), 0o700)
        argv = mounts.build_mount_command(spec, cred)
        self.assertNotIn("secretpw", " ".join(argv))
        self.assertIn(f"credentials={cred}", argv[4])
        self.assertTrue(argv[4].startswith("ro,"))
        guest = mounts.build_mount_command(mounts.validate_body(mounts.MountBody(**self.body(guest=True)), []), None)
        self.assertIn("guest", guest[4])
        nfs = mounts.build_mount_command(mounts.validate_body(mounts.MountBody(**self.body(protocol="nfs", share="/x", read_only=False)), []), None)
        self.assertEqual(nfs[:4], ["mount", "-t", "nfs", "-o"])
        self.assertTrue(nfs[4].startswith("rw,"))

    def test_create_list_delete_mount(self):
        resp = self.client.post("/api/storage/mounts", json=self.body())
        self.assertEqual(resp.status_code, 200, resp.text)
        payload = resp.json()
        self.assertNotIn("secretpw", resp.text)
        self.assertTrue(payload["mount"]["mounted"])
        self.assertTrue(payload["mount"]["has_credentials"])
        point = payload["mount"]["mount_point"]
        self.assertIn(point, [f["path"] for f in config.get_folders()])
        self.assertTrue((self.data / "creds" / "mount-nas1.cred").exists())
        listing = self.client.get("/api/storage/mounts").json()
        self.assertEqual([m["name"] for m in listing["managed"]], ["nas1"])
        self.assertIn("/mnt/models", [m["mount_point"] for m in listing["system"]])
        self.assertEqual(self.client.post("/api/storage/mounts", json=self.body()).status_code, 409)
        resp = self.client.delete("/api/storage/mounts/nas1")
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn(point, [f["path"] for f in config.get_folders()])
        self.assertFalse((self.data / "creds" / "mount-nas1.cred").exists())
        # /mnt/models was never targeted by any command.
        self.assertFalse(any("/mnt/models" in " ".join(cmd) for cmd in self.commands))
        self.assertEqual(self.client.delete("/api/storage/mounts/models").status_code, 404)

    def test_failed_mount_scrubs_password_and_cleans_up(self):
        self.fail_mount = True
        resp = self.client.post("/api/storage/mounts", json=self.body())
        self.assertEqual(resp.status_code, 502)
        self.assertNotIn("secretpw", resp.text)
        self.assertIn("********", resp.text)
        self.assertFalse((self.data / "creds" / "mount-nas1.cred").exists())
        self.assertEqual(self.client.get("/api/storage/mounts").json()["managed"], [])


# =============================================================================================
# 5. Backup & restore
# =============================================================================================
class BackupTests(_IsolatedData):
    def _seed(self):
        from backend import servers_store

        config.set_setting("inference_api_key", "sk-anvil-SECRET")
        config.set_setting("gpu_backend", "cuda")
        servers_store.upsert_card({"id": "srv-1", "name": "Primary 24/7", "port": 1234, "model": "/mnt/models/a.gguf", "enabledCapabilities": {"Thinking": False}})
        from backend.auth import create_admin

        create_admin("ben", "password123")

    def test_export_excludes_secrets(self):
        self._seed()
        resp = self.client.get("/api/backup/export")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("attachment; filename=\"anvil-llm-backup-", resp.headers["content-disposition"])
        data = resp.json()
        text = resp.text
        self.assertEqual(data["format"], "anvil-llm-backup")
        self.assertEqual(data["app_version"], f"{__version__}")
        self.assertNotIn("sk-anvil-SECRET", text)
        self.assertNotIn("password_hash", text)
        self.assertNotIn("ben", json.dumps(data["settings"]))
        self.assertIn("inference_api_key", data["excluded"]["settings"])
        self.assertEqual(data["settings"]["gpu_backend"], "cuda")
        self.assertEqual(data["servers"][0]["name"], "Primary 24/7")
        self.assertEqual(data["servers"][0]["enabled_capabilities"], {"Thinking": False})
        self.assertNotIn("setup_completed", data["settings"])

    def test_restore_validates_and_snapshots(self):
        self._seed()
        exported = self.client.get("/api/backup/export").json()
        self.assertEqual(self.client.post("/api/backup/restore", content=b"not json").status_code, 400)
        self.assertEqual(self.client.post("/api/backup/restore", json={"format": "other"}).status_code, 400)
        self.assertEqual(self.client.post("/api/backup/restore", json={**exported, "schema_version": 99}).status_code, 400)
        self.assertEqual(self.client.post("/api/backup/restore", json={**exported, "servers": [{"name": "x"}]}).status_code, 400)
        # mutate state, then restore
        from backend import servers_store

        servers_store.upsert_card({"id": "srv-2", "name": "Scratch", "port": 2000})
        config.set_setting("gpu_backend", "cpu")
        exported["settings"]["inference_api_key"] = "sk-injected"
        resp = self.client.post("/api/backup/restore", json=exported)
        self.assertEqual(resp.status_code, 200, resp.text)
        result = resp.json()
        self.assertEqual(result["restored"]["servers"], 1)
        snap = Path(result["pre_restore_snapshot"])
        self.assertTrue(snap.exists())
        self.assertEqual(self.db_mode(snap), 0o600)
        self.assertEqual([c["id"] for c in servers_store.list_configs()], ["srv-1"])
        self.assertEqual(config.get_setting("gpu_backend"), "cuda")
        self.assertEqual(config.get_setting("inference_api_key"), "sk-anvil-SECRET")  # secrets never restored
        # pre-restore snapshot still holds the scratch server
        with sqlite3.connect(snap) as conn:
            ids = [row[0] for row in conn.execute("SELECT id FROM server_configs")]
        self.assertIn("srv-2", ids)
        from backend.auth import has_account

        self.assertTrue(has_account())  # users untouched


# =============================================================================================
# 6. First-run wizard + factory reset
# =============================================================================================
class SetupWizardTests(_IsolatedData):
    def test_fresh_install_shows_wizard(self):
        status = self.client.get("/api/setup/status").json()
        self.assertFalse(status["setup_completed"])
        self.assertTrue(status["show_wizard"])
        self.assertIn("cpu", status["hardware"])
        self.assertGreaterEqual(len(status["starter_models"]), 4)
        self.assertTrue(any(item["id"] == "qwen4-35b-a3b" for item in status["starter_models"]))
        done = self.client.post("/api/setup/complete", json={"models_folder": str(self.root / "more-models"), "gpu_backend": "cpu"}).json()
        self.assertTrue(done["setup_completed"])
        self.assertFalse(done["show_wizard"])
        self.assertIn(str(self.root / "more-models"), [f["path"] for f in done["folders"]])
        self.assertEqual(self.client.post("/api/setup/complete", json={"models_folder": "relative"}).status_code, 400)

    def test_existing_install_never_shows_wizard(self):
        # Simulate Ben's live v1.5.1 DB: tier row + a saved server, no setup_completed key.
        db = self.data / "legacy.db"
        with sqlite3.connect(db) as conn:
            conn.executescript(config.SCHEMA)
            conn.execute("INSERT INTO settings VALUES ('tier', 'free')")
        with mock.patch.object(config, "DB_PATH", db):
            config.ensure_layout()
            self.assertEqual(config.get_setting("setup_completed"), "true")
            self.assertTrue(setup_wizard.setup_completed())
            self.assertFalse(self.client.get("/api/setup/status").json()["show_wizard"])

    def test_existing_servers_without_tier_also_count(self):
        db = self.data / "servers-only.db"
        from backend.servers_store import init_schema

        with sqlite3.connect(db) as conn:
            conn.executescript(config.SCHEMA)
            init_schema(conn)
            conn.execute("INSERT INTO server_configs (id, name) VALUES ('s1', 'Primary')")
        with mock.patch.object(config, "DB_PATH", db):
            config.ensure_layout()
            self.assertEqual(config.get_setting("setup_completed"), "true")

    def test_empty_default_card_does_not_hide_wizard(self):
        # The dashboard syncs an empty default card on first load; that is still a fresh install.
        from backend import servers_store

        servers_store.upsert_card({"id": "srv-default", "name": "Primary 24/7", "port": 1234, "model": ""})
        self.assertTrue(self.client.get("/api/setup/status").json()["show_wizard"])
        servers_store.upsert_card({"id": "srv-default", "name": "Primary 24/7", "port": 1234, "model": "/m/a.gguf"})
        self.assertFalse(self.client.get("/api/setup/status").json()["show_wizard"])

    def test_flag_not_overwritten_on_restart(self):
        config.set_setting("setup_completed", "false")
        config.ensure_layout()
        self.assertEqual(config.get_setting("setup_completed"), "false")


class FactoryResetTests(_IsolatedData):
    def test_requires_exact_reset(self):
        for word in ("reset", "RESET ", "", "yes"):
            resp = self.client.post("/api/system/factory-reset", json={"confirm": word})
            self.assertEqual(resp.status_code, 400 if len(word) <= 16 else 422)

    def test_reset_clears_state_and_keeps_models_by_default(self):
        from backend import servers_store

        servers_store.upsert_card({"id": "srv-1", "name": "Primary", "port": 1234})
        config.set_setting("setup_completed", "true")
        config.set_setting("gpu_backend", "cuda")
        model = self.models / "keep-Q4_K_M.gguf"
        model.write_bytes(b"GGUF")
        resp = self.client.post("/api/system/factory-reset", json={"confirm": "RESET"})
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertIsNone(data["models"])
        self.assertTrue(model.exists())
        self.assertEqual(servers_store.count_configs(), 0)
        self.assertEqual(config.get_setting("setup_completed"), "false")
        self.assertEqual(config.get_setting("gpu_backend"), "auto")
        self.assertEqual(config.get_setting("tier"), "free")
        snap = Path(data["pre_reset_snapshot"])
        self.assertEqual(self.db_mode(snap), 0o600)
        self.assertTrue(self.client.get("/api/setup/status").json()["show_wizard"])

    def test_remove_local_models_never_follows_links_or_mounts(self):
        nas = self.root / "nas-share"
        nas.mkdir()
        nas_model = nas / "remote-Q4.gguf"
        nas_model.write_bytes(b"GGUF-on-NAS")
        (self.models / "sub").mkdir()
        local_a = self.models / "a-Q4_K_M.gguf"
        local_b = self.models / "sub" / "b.gguf"
        notes = self.models / "README.txt"
        for path in (local_a, local_b, notes):
            path.write_bytes(b"x")
        (self.models / "link-to-nas.gguf").symlink_to(nas_model)
        (self.models / "nas-dir").symlink_to(nas, target_is_directory=True)
        result = setup_wizard.remove_local_model_files(self.models)
        self.assertEqual(result["removed"], 2)
        self.assertFalse(local_a.exists())
        self.assertFalse(local_b.exists())
        self.assertTrue(notes.exists())
        self.assertTrue(nas_model.exists())
        self.assertEqual(nas_model.read_bytes(), b"GGUF-on-NAS")

    def test_refuses_mnt_and_network_roots(self):
        for root in (Path("/mnt/models"), Path("/mnt")):
            with self.subTest(root=root):
                with mock.patch.object(Path, "is_dir", lambda self: True), mock.patch.object(Path, "is_symlink", lambda self: False), \
                     mock.patch.object(Path, "resolve", lambda self, strict=False: self):
                    result = setup_wizard.remove_local_model_files(root)
                self.assertEqual(result["removed"], 0)
                self.assertTrue(result["skipped"])
        with mock.patch("backend.storage.mounts.is_network_path", lambda path, entries=None: True):
            result = setup_wizard.remove_local_model_files(self.models)
        self.assertEqual(result["removed"], 0)
        self.assertIn("network share", result["skipped"][0])

    def test_reset_with_model_removal(self):
        (self.models / "z.gguf").write_bytes(b"x")
        data = self.client.post("/api/system/factory-reset", json={"confirm": "RESET", "remove_local_models": True}).json()
        self.assertEqual(data["models"]["removed"], 1)


# =============================================================================================
# 7. Multi-modal engines
# =============================================================================================
PNG_1X1 = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
    path.chmod(0o755)
    return path


class EngineTests(_IsolatedData):
    def setUp(self):
        super().setUp()
        self.client.post("/api/settings", json={"unified_router_enabled": True})
        self.bin = self.root / "bin"
        png_b64 = base64.b64encode(PNG_1X1).decode()
        self.sd = _script(self.bin / "sd", f"""
            import sys, base64, json, pathlib
            args = sys.argv[1:]
            out = args[args.index("-o") + 1]
            pathlib.Path(out).write_bytes(base64.b64decode("{png_b64}"))
            pathlib.Path(out + ".args.json").write_text(json.dumps(args))
        """)
        self.whisper = _script(self.bin / "whisper-cli", """
            import sys, pathlib
            args = sys.argv[1:]
            base = args[args.index("-of") + 1]
            audio = pathlib.Path(args[args.index("-f") + 1]).read_bytes()
            pathlib.Path(base + ".txt").write_text(f"hello anvil {len(audio)} bytes\\n")
        """)
        self.piper = _script(self.bin / "piper", """
            import sys, pathlib
            args = sys.argv[1:]
            text = sys.stdin.read()
            out = args[args.index("--output_file") + 1]
            pathlib.Path(out).write_bytes(b"RIFF" + text.encode())
        """)
        self.sd_model = self.root / "sd.safetensors"
        self.sd_model.write_bytes(b"x")
        self.wmodel = self.root / "ggml-base.en.bin"
        self.wmodel.write_bytes(b"x")
        self.voice = self.root / "voice.onnx"
        self.voice.write_bytes(b"x")

    def configure(self):
        self.assertEqual(self.client.post("/api/engines/image/config", json={"binary": str(self.sd), "model": str(self.sd_model)}).status_code, 200)
        self.client.post("/api/engines/stt/config", json={"binary": str(self.whisper), "model": str(self.wmodel)})
        self.client.post("/api/engines/tts/config", json={"binary": str(self.piper), "model": str(self.voice), "backend": "piper"})

    def test_not_installed_reports_clearly(self):
        with mock.patch("shutil.which", lambda name: None):
            data = self.client.get("/api/engines").json()
            self.assertFalse(data["image"]["installed"])
            self.assertIn("stable-diffusion.cpp", data["image"]["message"])
            self.assertTrue(data["image"]["can_install_binary"])
            self.assertFalse(data["stt"]["installed"])
            self.assertIn("whisper.cpp", data["stt"]["help"])
            self.assertFalse(data["embeddings"]["ready"])
            for path, body in (("/v1/images/generations", {"prompt": "x"}), ("/v1/audio/speech", {"input": "hi"})):
                resp = self.client.post(path, json=body)
                self.assertEqual(resp.status_code, 503)
                self.assertIn("not ready", resp.json()["detail"])

    def test_image_generation_route_and_tester(self):
        self.configure()
        resp = self.client.post("/v1/images/generations", json={"prompt": "an anvil", "size": "256x256", "steps": 4, "n": 1})
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(base64.b64decode(data["data"][0]["b64_json"]), PNG_1X1)
        self.assertIn("created", data)
        tester = self.client.post("/api/engines/image/test", json={"prompt": "an anvil", "size": "512x512", "steps": 2}).json()
        self.assertTrue(tester["image"].startswith("data:image/png;base64,"))
        self.assertEqual((tester["size"], tester["steps"]), ("512x512", 2))
        self.assertEqual(self.client.post("/v1/images/generations", json={"prompt": ""}).status_code, 400)
        self.assertEqual(self.client.post("/v1/images/generations", json={"prompt": "x", "size": "9999x1"}).status_code, 400)

    def test_transcription_multipart_and_raw(self):
        self.configure()
        audio = b"RIFF" + b"\0" * 100
        resp = self.client.post("/v1/audio/transcriptions", files={"file": ("clip.wav", audio, "audio/wav")}, data={"model": "whisper-1", "language": "en"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json(), {"text": f"hello anvil {len(audio)} bytes"})
        text = self.client.post("/v1/audio/transcriptions", files={"file": ("clip.wav", audio, "audio/wav")}, data={"response_format": "text"})
        self.assertEqual(text.text, f"hello anvil {len(audio)} bytes")
        raw = self.client.post("/api/engines/stt/test", content=audio, headers={"Content-Type": "audio/wav"})
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(raw.json()["task"], "transcribe")
        self.assertEqual(self.client.post("/v1/audio/transcriptions", json={"x": 1}).status_code, 400)

    def test_speech_route(self):
        self.configure()
        resp = self.client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hello Ben", "voice": "alloy"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "audio/wav")
        self.assertEqual(resp.content, b"RIFFHello Ben")
        tester = self.client.post("/api/engines/tts/test", json={"input": "Hi"}).json()
        self.assertTrue(tester["audio"].startswith("data:audio/wav;base64,"))
        self.assertEqual(self.client.post("/v1/audio/speech", json={"input": ""}).status_code, 400)

    def test_routes_respect_unified_router_toggle(self):
        self.configure()
        self.client.post("/api/settings", json={"unified_router_enabled": False})
        for path in ("/v1/embeddings", "/v1/images/generations", "/v1/audio/speech"):
            self.assertEqual(self.client.post(path, json={"input": "x", "prompt": "x"}).status_code, 503)

    def test_config_validation(self):
        self.assertEqual(self.client.post("/api/engines/image/config", json={"binary": "relative/sd"}).status_code, 400)
        self.assertEqual(self.client.post("/api/engines/image/config", json={"extra_args": "--x; rm -rf /"}).status_code, 400)
        self.assertEqual(self.client.post("/api/engines/image/config", json={"backend": "kokoro"}).status_code, 400)
        self.assertEqual(self.client.post("/api/engines/nope/config", json={}).status_code, 404)
        self.assertEqual(self.client.post("/api/engines/stt/install", json={"action": "binary"}).status_code, 400)

    def test_embeddings(self):
        resp = self.client.post("/v1/embeddings", json={"input": "hello"})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("No embedding server is running", resp.json()["detail"])
        rt = ServerRuntime(id="t152-embed", name="Embed", status="running", emulated=True, model="/m/nomic-embed-text-v1.5.Q8_0.gguf",
                           model_name="nomic-embed-text-v1.5", detected_capabilities=["Embedding"])
        chat = ServerRuntime(id="t152-chat", name="Chat", status="running", emulated=True, model="/m/llama.gguf", detected_capabilities=["Chat"])
        with manager._LOCK:
            manager._RUNTIMES[rt.id] = rt
            manager._RUNTIMES[chat.id] = chat
        data = self.client.post("/v1/embeddings", json={"input": ["a", "b"], "model": "nomic-embed-text-v1.5"}).json()
        self.assertEqual(len(data["data"]), 2)
        self.assertEqual(len(data["data"][0]["embedding"]), 384)
        self.assertEqual(data["model"], "nomic-embed-text-v1.5")
        self.assertEqual(self.client.post("/v1/embeddings", json={"input": 5}).status_code, 400)
        tester = self.client.post("/api/engines/embeddings/test", json={"input": "x"}).json()
        self.assertEqual(tester["dimensions"], 384)
        engines = self.client.get("/api/engines").json()
        self.assertTrue(engines["embeddings"]["ready"])
        self.assertEqual([s["id"] for s in engines["embeddings"]["servers"]], ["t152-embed"])

    def test_embedding_models_launch_with_embedding_flag(self):
        binary = Path("/usr/bin/llama-server")
        embed = ServerRuntime(id="e", model="/m/nomic-embed-text-v1.5.Q8_0.gguf", detected_capabilities=["Embedding"], port=1300)
        chat = ServerRuntime(id="c", model="/m/Llama-3.1-8B-Instruct-Q4_K_M.gguf", detected_capabilities=["Chat"], port=1301)
        nodetect = ServerRuntime(id="n", model="/m/bge-m3-Q8_0.gguf", port=1302)
        user = ServerRuntime(id="u", model="/m/nomic-embed-text.gguf", detected_capabilities=["Embedding"], extra_flags="--embeddings --pooling mean")
        off = ServerRuntime(id="o", model="/m/nomic-embed-text.gguf", detected_capabilities=["Embedding"], enabled_capabilities={"Embedding": False})
        self.assertIn("--embedding", llama.build_command(binary, embed))
        self.assertNotIn("--embedding", llama.build_command(binary, chat))
        self.assertIn("--embedding", llama.build_command(binary, nodetect))
        cmd = llama.build_command(binary, user)
        self.assertNotIn("--embedding", cmd)
        self.assertEqual(cmd.count("--embeddings"), 1)
        self.assertNotIn("--embedding", llama.build_command(binary, off))

    def test_pick_engine_asset_and_multipart(self):
        assets = [
            {"name": "sd-master-abc-bin-win-avx2-x64.zip"},
            {"name": "sd-master-abc-bin-Darwin-macOS-arm64.zip"},
            {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip"},
            {"name": "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"},
        ]
        self.assertEqual(registry.pick_engine_asset(assets, "image", "cpu")["name"], "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64.zip")
        self.assertEqual(registry.pick_engine_asset(assets, "image", "vulkan")["name"], "sd-master-abc-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip")
        self.assertEqual(registry.pick_engine_asset([{"name": "piper_linux_x86_64.tar.gz"}, {"name": "piper_linux_aarch64.tar.gz"}], "tts")["name"], "piper_linux_x86_64.tar.gz")
        body = (b"--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n"
                b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\nID3DATA\r\n--XyZ--\r\n")
        fields, files = runners.parse_multipart("multipart/form-data; boundary=XyZ", body)
        self.assertEqual(fields, {"model": "whisper-1"})
        self.assertEqual(files["file"], ("a.mp3", b"ID3DATA"))

    def test_install_helper_downloads_and_extracts(self):
        gh = _FakeGitHub()
        try:
            buf = io.BytesIO()
            import zipfile

            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("build/bin/sd", "#!/bin/sh\necho sd\n")
            gh.raw("/dl/sd-linux.zip", buf.getvalue(), "application/zip")
            gh.json("/repos/leejet/stable-diffusion.cpp/releases/latest", {
                "tag_name": "master-123",
                "assets": [{"name": "sd-master-123-bin-Linux-Ubuntu-24.04-x86_64.zip", "browser_download_url": f"{gh.base}/dl/sd-linux.zip"}],
            })

            async def scenario():
                with mock.patch.dict(os.environ, {"LLM_DASH_GITHUB_API": gh.base}), mock.patch("shutil.which", lambda name: None):
                    registry.start_install("image", "binary")
                    await registry.wait_install("image")
                    return registry.engine_status("image")

            status = _run(scenario())
            self.assertEqual(status["install"]["state"], "done", status["install"])
            self.assertTrue(status["installed"])
            self.assertTrue(status["binary"].endswith("/sd"))
            self.assertTrue(os.access(status["binary"], os.X_OK))
        finally:
            gh.close()


# =============================================================================================
# 8. Live service: health, history, backup, updates, wizard guard
# =============================================================================================
class LiveServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.server = None

    def tearDown(self):
        if self.server:
            self.server.stop()
        self.tmp.cleanup()

    def start(self):
        env = {"LLM_DASH_UPDATE_SCHEDULER": "0", "LLM_DASH_GITHUB_API": "http://127.0.0.1:9", "LLM_DASH_ENGINES_DIR": str(self.root / "engines")}
        self.server = _LiveServer(self.root, _free_port(), extra_env=env)
        self.server.start()
        return self.server.base

    def test_fresh_install_endpoints(self):
        base = self.start()
        self.assertEqual(call(base, "/api/health")[1]["version"], f"{__version__}")
        time.sleep(2.5)
        status, hist, _ = call(base, "/api/telemetry/history?window=300&series=cpu")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(hist["sample_count"], 2)
        self.assertIn("cpu", hist["stats"])
        status, backup, headers = call(base, "/api/backup/export")
        self.assertEqual(status, 200)
        self.assertEqual(backup["format"], "anvil-llm-backup")
        status, updates, _ = call(base, "/api/updates/status")
        self.assertEqual(status, 200)
        self.assertEqual(updates["app_version"], f"{__version__}")
        self.assertIn("anvil", updates)
        self.assertFalse(updates["schedule"]["enabled"])
        self.assertTrue(call(base, "/api/setup/status")[1]["show_wizard"])
        import urllib.request

        with urllib.request.urlopen(base + "/", timeout=10) as resp:
            csp = resp.headers.get("Content-Security-Policy", "")
            page = resp.read().decode()
        self.assertIn("media-src 'self' data: blob:", csp)
        self.assertIn(f'src="/js/app.js?v={__version__}"', page)

    def test_existing_install_does_not_trigger_wizard(self):
        data = self.root / "data"
        data.mkdir()
        db = data / "llm_dash.db"
        from backend.servers_store import init_schema

        with sqlite3.connect(db) as conn:
            conn.executescript(config.SCHEMA)
            init_schema(conn)
            conn.execute("INSERT INTO settings VALUES ('tier', 'free')")
            conn.execute("INSERT INTO server_configs (id, name, port, model) VALUES ('srv-1', 'Primary 24/7', 1234, '/mnt/models/x.gguf')")
        os.chmod(db, 0o600)
        base = self.start()
        status = call(base, "/api/setup/status")[1]
        self.assertTrue(status["setup_completed"])
        self.assertFalse(status["show_wizard"])
        self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
        cards = call(base, "/api/servers/config")[1]
        self.assertIn("srv-1", json.dumps(cards))


if __name__ == "__main__":
    unittest.main()
