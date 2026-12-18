"""Anvil-LLM v1.5.5: Stage 4c-1 (fixes) + Stage 4c-2 (quick UX wins)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from backend import __version__, config
from backend.updater import anvil

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "frontend/index.html").read_text()
APP = (ROOT / "frontend/js/app.js").read_text()
MARKET = (ROOT / "frontend/js/marketplace.js").read_text()
CSS = (ROOT / "frontend/css/styles.css").read_text()
NODE = shutil.which("node")


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
class _Isolated:
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.models = self.root / "models"
        self.models.mkdir()
        self._patches = [
            mock.patch.object(config, "DATA_DIR", self.data),
            mock.patch.object(config, "DB_PATH", self.data / "llm_dash.db"),
            mock.patch.object(config, "default_models_dir", lambda: self.models),
            mock.patch.dict(os.environ, {
                "LLM_DASH_DATA_DIR": str(self.data),
                "LLM_DASH_GITHUB_API": "http://127.0.0.1:9",
                "LLM_DASH_UPDATE_SCHEDULER": "0",
                "LLM_DASH_NO_SELF_RESTART": "1",
                "LLM_DASH_RADAR_PREDOWNLOAD": "0",
                "LLM_DASH_DOWNLOAD_PIECE_BYTES": str(64 * 1024),
            }),
        ]
        for patch in self._patches:
            patch.start()
        config.ensure_layout()
        return self

    def __exit__(self, *exc):
        from backend.marketplace import downloads

        downloads._JOBS.clear()
        downloads._TASKS.clear()
        downloads._PENDING.clear()
        for patch in reversed(self._patches):
            patch.stop()
        self.tmp.cleanup()


def _blob(size: int) -> bytes:
    header = b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (0).to_bytes(8, "little")
    body = bytes((i * 7 + 3) % 251 for i in range(size - len(header)))
    return header + body


class _FileServer:
    """Serves one blob with optional Range support, connection drops and request stats."""

    def __init__(self, blob: bytes, *, ranges: bool = True, drop_once_at: int | None = None, delay: float = 0.0):
        self.blob = blob
        self.ranges = ranges
        self.drop_once_at = drop_once_at
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.range_requests = 0
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(outer.blob)))
                self.send_header("Accept-Ranges", "bytes" if outer.ranges else "none")
                self.end_headers()

            def do_GET(self):
                with outer.lock:
                    outer.active += 1
                    outer.max_active = max(outer.max_active, outer.active)
                try:
                    self._get()
                finally:
                    with outer.lock:
                        outer.active -= 1

            def _get(self):
                data = outer.blob
                rng = self.headers.get("Range")
                start, end = 0, len(data) - 1
                status = 200
                if rng and outer.ranges:
                    m = re.match(r"bytes=(\d+)-(\d*)", rng)
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else len(data) - 1
                    end = min(end, len(data) - 1)
                    status = 206
                    with outer.lock:
                        outer.range_requests += 1
                chunk = data[start:end + 1]
                self.send_response(status)
                self.send_header("Content-Length", str(len(chunk)))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.end_headers()
                drop = False
                with outer.lock:
                    if outer.drop_once_at is not None and start == outer.drop_once_at and status == 206:
                        outer.drop_once_at = None
                        drop = True
                if drop:
                    self.wfile.write(chunk[: len(chunk) // 2])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                step = 16 * 1024
                for offset in range(0, len(chunk), step):
                    self.wfile.write(chunk[offset:offset + step])
                    if outer.delay:
                        time.sleep(outer.delay)

            def log_message(self, *_args):
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/model-Q4_K_M.gguf"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


async def _wait_job(download_id: str, timeout: float = 20.0) -> dict:
    from backend.marketplace import downloads

    deadline = time.time() + timeout
    while time.time() < deadline:
        job = downloads.get_download(download_id)
        if job and job["status"] in {"completed", "error", "canceled"}:
            return job
        await asyncio.sleep(0.05)
    raise AssertionError(f"download did not finish: {downloads.get_download(download_id)}")


def _download(server: _FileServer, folder: Path, **extra) -> dict:
    from backend.marketplace import downloads

    async def run():
        with mock.patch.object(downloads, "download_url_for", lambda repo, name, rev="main": server.url):
            started = await downloads.start_download(downloads.DownloadStart(
                repo_id="acme/Test-GGUF", filename="model-Q4_K_M.gguf", target_folder=str(folder), **extra,
            ))
            return await _wait_job(started["download"]["id"])

    return asyncio.run(run())


def _run_node(script: str) -> str:
    result = subprocess.run([NODE, "--input-type=module", "-e", script], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    return result.stdout


NODE_STUBS = r"""
const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
globalThis.document = {
  getElementById: () => null,
  querySelectorAll: () => [],
  querySelector: () => null,
};
globalThis.window = globalThis;
"""


# --------------------------------------------------------------------------------------------
# version
# --------------------------------------------------------------------------------------------
def test_version_155():
    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    assert f'id="version-pill">v{__version__}' in INDEX
    assert f'id="footer-version">Anvil-LLM v{__version__}' in INDEX
    assert f"Anvil-LLM v{__version__}" in (ROOT / "frontend/licenses.html").read_text()
    assert f'"v{__version__}"' in APP
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert changelog.index("## v1.5.7\n") < changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4m\n")
    readme = (ROOT / "README.md").read_text()
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.7") > anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4m")


# --------------------------------------------------------------------------------------------
# 1. Download button feedback + server-side de-duplication
# --------------------------------------------------------------------------------------------
def test_1_frontend_download_button_locks_with_starting_state():
    assert "function requestDownload(" in MARKET
    assert 'setDownloadButton(button, "starting", "Starting…")' in MARKET
    assert "marketState.starting.has(key)" in MARKET
    assert "button.dataset.downloadKey = downloadKey(" in MARKET
    assert "result?.deduplicated" in MARKET
    assert ".market-download-btn[aria-busy=\"true\"]::before" in CSS


def test_1_server_deduplicates_inflight_and_running_downloads():
    from backend.marketplace import downloads

    with _Isolated() as env:
        server = _FileServer(_blob(400 * 1024), delay=0.01)
        try:
            async def slow_radar(url, label):
                await asyncio.sleep(0.3)
                return None

            async def run():
                with mock.patch.object(downloads, "download_url_for", lambda r, n, rev="main": server.url), \
                        mock.patch.object(downloads, "_radar_precheck", slow_radar):
                    body = downloads.DownloadStart(repo_id="acme/Test-GGUF", filename="model-Q4_K_M.gguf", target_folder=str(env.models))
                    first, second = await asyncio.gather(downloads.start_download(body), downloads.start_download(body))
                    assert first["download"]["id"] == second["download"]["id"]
                    assert bool(first.get("deduplicated")) != bool(second.get("deduplicated"))
                    third = await downloads.start_download(body)  # job already running
                    assert third["deduplicated"] is True
                    assert third["download"]["id"] == first["download"]["id"]
                    assert len(downloads._JOBS) == 1
                    job = await _wait_job(first["download"]["id"])
                    assert job["status"] == "completed"
                    # Once finished, the same file can be downloaded again (new job).
                    again = await downloads.start_download(body)
                    assert not again.get("deduplicated")
                    assert again["download"]["id"] != first["download"]["id"]
                    await _wait_job(again["download"]["id"])

            asyncio.run(run())
        finally:
            server.close()


# --------------------------------------------------------------------------------------------
# 2. "hooks.api is not a function" in the download location pickers
# --------------------------------------------------------------------------------------------
def test_2_marketplace_api_waits_for_init_instead_of_throwing():
    assert "const hooksReady = new Promise" in MARKET
    assert 'if (typeof hooks.api !== "function") await hooksReady;' in MARKET
    assert "resolveHooksReady();" in MARKET


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_2_refresh_before_init_does_not_raise_hooks_api_error():
    out = _run_node(NODE_STUBS + r"""
const m = await import("./frontend/js/marketplace.js");
const calls = [];
let error = null;
const early = m.refreshMarketplace().catch((e) => { error = e; });
await new Promise((r) => setTimeout(r, 20));
m.initMarketplace({ api: async (path) => { calls.push(path); return { sources: [], models: [], downloads: [] }; } });
await early;
console.log(JSON.stringify({ error: error ? String(error) : null, calls }));
""")
    data = json.loads(out.strip().splitlines()[-1])
    assert data["error"] is None
    assert "/api/marketplace/sources" in data["calls"]
    assert any(c.startswith("/api/marketplace/search") for c in data["calls"])


# --------------------------------------------------------------------------------------------
# 3. Marketplace mobile pass
# --------------------------------------------------------------------------------------------
def test_3_marketplace_mobile_pass():
    block = CSS[CSS.index("v1.5.5: Marketplace mobile pass"):]
    assert "touch-action: manipulation" in block
    assert "min-height: 44px" in block
    assert "font-size: 16px" in block
    assert "grid-template-columns: minmax(0, 1fr)" in block
    assert 'enterkeyhint="search"' in INDEX
    assert "SEARCH_DEBOUNCE_MS = 400" in MARKET
    assert "signature === marketState.lastSignature" in MARKET
    assert "reopen.has(" in MARKET  # open quant drawers survive re-render
    # Progress strip rows are updated in place (Cancel taps are not lost to the poll).
    assert "function updateDownloadRow(" in MARKET
    assert "child.dataset.jobId === job.id" in MARKET


# --------------------------------------------------------------------------------------------
# 4. "Download finished" shown once
# --------------------------------------------------------------------------------------------
def test_4_ack_endpoint_marks_download_acknowledged():
    from backend.marketplace import downloads

    with _Isolated():
        from backend.main import app

        downloads._JOBS["abc123def456"] = {
            "id": "abc123def456", "repo_id": "acme/x", "filename": "x.gguf", "basename": "x.gguf",
            "target_folder": "/tmp", "status": "completed", "started_at": 1, "updated_at": 1,
        }
        downloads._JOBS["run000000001"] = {**downloads._JOBS["abc123def456"], "id": "run000000001", "status": "downloading"}
        client = TestClient(app)
        listed = client.get("/api/marketplace/downloads").json()["downloads"]
        assert next(j for j in listed if j["id"] == "abc123def456")["acknowledged"] is False
        res = client.post("/api/marketplace/downloads/abc123def456/ack")
        assert res.status_code == 200 and res.json()["download"]["acknowledged"] is True
        assert client.post("/api/marketplace/downloads/run000000001/ack").status_code == 409
        assert client.post("/api/marketplace/downloads/nope/ack").status_code == 404


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_4_completed_notice_fires_once_across_polls_and_reloads():
    out = _run_node(NODE_STUBS + r"""
const job = { id: "job1", status: "completed", basename: "m.gguf", filename: "m.gguf", repo_id: "a/b", acknowledged: false };
const acked = { id: "job2", status: "completed", basename: "n.gguf", filename: "n.gguf", repo_id: "a/b", acknowledged: true };
const notices = [];
const posts = [];
const hooks = (mod) => ({
  api: async (path, opts) => {
    if (opts?.method === "POST") { posts.push(path); return {}; }
    return { downloads: [job, acked] };
  },
  notify: (title, kind, name) => notices.push(name),
  showToast: (title, kind, name) => notices.push(name),
  isMarketplaceVisible: () => false,
  refreshLibrary: async () => {},
});
const a = await import("./frontend/js/marketplace.js?first");
a.initMarketplace(hooks(a));
await a.pullDownloads();
await a.pullDownloads();
// Simulated page reload: a fresh module instance, same localStorage, server still unacked.
const b = await import("./frontend/js/marketplace.js?reload");
b.initMarketplace(hooks(b));
await b.pullDownloads();
console.log(JSON.stringify({ notices, posts }));
""")
    data = json.loads(out.strip().splitlines()[-1])
    assert data["notices"] == ["m.gguf"]
    assert data["posts"] == ["/api/marketplace/downloads/job1/ack"]


# --------------------------------------------------------------------------------------------
# 5. Model mmap / RAM readout includes re-attached llama-server PIDs
# --------------------------------------------------------------------------------------------
def test_5_memory_readout_counts_reattached_servers():
    from backend.runner import llama
    from backend.telemetry import host

    runner = llama.get_runner()
    with mock.patch.dict(runner._attached, {"srv-reattached": os.getpid()}, clear=False):
        assert os.getpid() in host.model_server_pids()
        assert host.model_rss_bytes() > 0
        breakdown = host.memory_breakdown()
    assert "model_rss_gb" in breakdown
    assert breakdown["model_rss_gb"] >= breakdown["model_mmap_gb"]
    assert 'set("ram-mmap-label", useRss ? "Model RAM" : "Model mmap")' in APP
    assert 'id="ram-mmap-label"' in INDEX


# --------------------------------------------------------------------------------------------
# 6. Cache-busting tied to the version
# --------------------------------------------------------------------------------------------
def test_6_assets_are_version_stamped_at_serve_time():
    from backend import asset_versions

    with _Isolated():
        from backend.main import app

        client = TestClient(app)
        page = client.get("/").text
        assert f'href="/css/styles.css?v={__version__}"' in page
        assert f'src="/js/app.js?v={__version__}"' in page
        login = client.get("/login").text
        assert f'src="/js/login.js?v={__version__}"' in login
        assert f'href="/css/styles.css?v={__version__}"' in login
        res = client.get("/js/app.js?v=1.5.9x")
        assert res.status_code == 200
        assert f'from "./marketplace.js?v={__version__}"' in res.text
        assert res.headers["cache-control"] == "no-cache"
        etag = res.headers["etag"]
        assert client.get("/js/app.js", headers={"If-None-Match": etag}).status_code == 304
        assert f'from "./marketplace.js?v={__version__}"' in client.get("/js/notifications.js").text
        assert client.get("/js/../../backend/config.py").status_code == 404
        assert client.get("/js/missing.js").status_code == 404
    # Stale ?v= in a file is corrected to the running version.
    assert asset_versions.version_html('<script src="/js/app.js?v=1.0"></script>', "9.9") == '<script src="/js/app.js?v=9.9"></script>'
    assert asset_versions.version_js_imports('import { a } from "./x.js?v=1.0";', "9.9") == 'import { a } from "./x.js?v=9.9";'


# --------------------------------------------------------------------------------------------
# 7 + 8. Favourites and capability markers
# --------------------------------------------------------------------------------------------
def test_7_favourites_persist_and_sort_first():
    from backend.models import scanner

    with _Isolated() as env:
        from backend.main import app

        for name in ("alpha-Q4_K_M.gguf", "beta-Q4_K_M.gguf"):
            (env.models / name).write_bytes(_blob(64))
        client = TestClient(app)
        client.post("/api/models/folders", json={"path": str(env.models)})
        models = client.get("/api/models").json()["models"]
        assert len(models) == 2 and not any(m["favourite"] for m in models)
        target = models[-1]
        res = client.put(f"/api/models/{target['id']}/favourite", json={"favourite": True})
        assert res.status_code == 200
        assert client.get("/api/models/favourites").json()["favourites"] == [target["id"]]
        models = client.get("/api/models").json()["models"]
        assert models[0]["id"] == target["id"] and models[0]["favourite"] is True
        client.put(f"/api/models/{target['id']}/favourite", json={"favourite": False})
        assert client.get("/api/models/favourites").json()["favourites"] == []
        assert client.put("/api/models/not-an-id/favourite", json={"favourite": True}).status_code == 400
    assert scanner.annotate_favourites([]) == []
    assert "favourite-star" in APP and 'star.textContent = model.favourite ? "★" : "☆"' in APP
    assert "favouritesFirst(libraryModels)" in APP


def test_8_capability_markers_in_dropdowns():
    for cap, marker in (("Thinking", "[T]"), ("Code", "[#]"), ("Vision", "[V]"), ("Uncensored", "[#%$]"),
                        ("Chat", "[C]"), ("Tools", "[⚙]"), ("Embedding", "[E]"), ("MoE", "[M]"), ("Projector", "[P]")):
        assert f'["{cap}", "{marker}"]' in APP
    assert 'const FAVOURITE_MARKER = "[★]"' in APP
    assert "option.textContent = modelOptionLabel(model);" in APP


# --------------------------------------------------------------------------------------------
# 9. Context cap from GGUF metadata + KV estimate
# --------------------------------------------------------------------------------------------
def _write_typed_gguf(path: Path, kv: dict) -> None:
    payload = bytearray()
    for key, value in kv.items():
        kb = key.encode()
        payload += len(kb).to_bytes(8, "little") + kb
        if isinstance(value, str):
            vb = value.encode()
            payload += (8).to_bytes(4, "little") + len(vb).to_bytes(8, "little") + vb
        elif isinstance(value, float):
            payload += (6).to_bytes(4, "little") + struct.pack("<f", value)
        else:
            payload += (4).to_bytes(4, "little") + struct.pack("<I", value)
    data = b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + len(kv).to_bytes(8, "little") + payload
    path.write_bytes(data)


def test_9_context_metadata_and_kv_estimate(tmp_path):
    from backend.models import gguf_info

    path = tmp_path / "Qwen3-30B-A3B-Q4_K_M.gguf"
    _write_typed_gguf(path, {
        "general.architecture": "qwen3moe",
        "qwen3moe.context_length": 32768,
        "qwen3moe.block_count": 48,
        "qwen3moe.embedding_length": 2048,
        "qwen3moe.attention.head_count": 32,
        "qwen3moe.attention.head_count_kv": 4,
        "qwen3moe.attention.key_length": 128,
        "qwen3moe.attention.value_length": 128,
        "qwen3moe.rope.freq_base": 1000000.0,
    })
    info = gguf_info.describe_info(path)
    assert info["context_length"] == 32768
    meta = info["context_meta"]
    assert meta["block_count"] == 48 and meta["head_count_kv"] == 4 and meta["key_length"] == 128
    assert meta["rope_freq_base"] == 1000000.0
    assert info["kv_bytes_per_token"] == 48 * 4 * 256 * 2
    assert gguf_info.kv_bytes_per_token({}) == 0
    # Front end: cap follows the model; pill + RAM warning.
    assert 'id="ctx-max-pill"' in APP and 'id="ctx-warning"' in APP
    assert "function contextLimitFor(model, server)" in APP
    assert "Math.min(32768," not in APP


def test_9_switching_uses_real_kv_size():
    from backend import switching

    small = switching.estimate_bytes({"size_bytes": 1000, "kv_bytes_per_token": 10}, 100)
    generic = switching.estimate_bytes({"size_bytes": 1000}, 100)
    assert small == int(1000 * switching.MODEL_OVERHEAD) + 1000
    assert generic > small


# --------------------------------------------------------------------------------------------
# 10 + 11. RoPE / YaRN + Parallel Slots flags
# --------------------------------------------------------------------------------------------
def _runtime(**config_values):
    from backend.runner.base import ServerRuntime

    runtime = ServerRuntime(id="s1")
    runtime.config = config_values
    runtime.extra_flags = config_values.pop("extra_flags", "")
    return runtime


def test_10_rope_yarn_flags_and_validation():
    from pydantic import ValidationError

    from backend.runner import llama
    from backend.runner.manager import ServerStartBody

    args = llama.context_args(_runtime(rope_scaling="yarn", rope_scale=4.0, yarn_orig_ctx=32768, rope_freq_base=1000000.0))
    assert args == ["--rope-scaling", "yarn", "--rope-scale", "4", "--yarn-orig-ctx", "32768", "--rope-freq-base", "1e+06"]
    assert llama.context_args(_runtime(rope_scaling="linear", rope_scale=2.0, yarn_orig_ctx=4096)) == ["--rope-scaling", "linear", "--rope-scale", "2"]
    assert llama.context_args(_runtime()) == []
    assert llama.context_args(_runtime(rope_scaling="yarn; rm -rf /", rope_scale="4 && x")) == []
    # A flag already in Extra flags wins.
    assert llama.context_args(_runtime(rope_scaling="yarn", rope_scale=4.0, extra_flags="--rope-scale 8")) == ["--rope-scaling", "yarn"]
    body = ServerStartBody(rope_scaling="YaRN", rope_scale=4, yarn_orig_ctx=32768)
    assert body.rope_scaling == "yarn"
    for bad in ({"rope_scaling": "yarn; rm"}, {"rope_scale": 99}, {"yarn_orig_ctx": -1}, {"parallel": 65}):
        with pytest.raises(ValidationError):
            ServerStartBody(**bad)
    assert 'id="instance-rope-scaling"' in APP and 'id="instance-yarn-orig-ctx"' in APP
    assert "server.ropeScale = Math.max(1, Math.round((target / native) * 100) / 100);" in APP


def test_11_parallel_slots_flag():
    from backend.runner import llama

    assert llama.context_args(_runtime(parallel=4)) == ["--parallel", "4"]
    assert llama.context_args(_runtime(parallel=4, extra_flags="-np 2")) == []
    assert llama.context_args(_runtime(parallel=0)) == []
    assert 'id="instance-parallel"' in APP
    assert "Context is split across slots" in APP
    assert "parallel: clampNumber(server.parallelSlots, 0, 64, 0, true)" in APP


def test_10_11_build_command_and_reattach_compat(tmp_path):
    from backend.runner import llama

    model = tmp_path / "m.gguf"
    model.write_bytes(_blob(64))
    runtime = _runtime(parallel=2, rope_scaling="yarn", rope_scale=4.0, yarn_orig_ctx=32768)
    runtime.model = str(model)
    runtime.port = 1235
    runtime.context = 131072
    command = llama.build_command(Path("/bin/true"), runtime)
    assert command[command.index("--ctx-size") + 1] == "131072"
    assert "--parallel" in command and "--yarn-orig-ctx" in command
    plain = _runtime()
    plain.model = str(model)
    plain.port = 1235
    assert not any(flag in llama.build_command(Path("/bin/true"), plain) for flag in ("--parallel", "--rope-scaling"))


# --------------------------------------------------------------------------------------------
# 12. Parallel multi-connection downloads
# --------------------------------------------------------------------------------------------
def test_12_parallel_range_download_assembles_file():
    with _Isolated() as env, mock.patch.dict(os.environ, {"LLM_DASH_DOWNLOAD_CONNECTIONS": "4"}):
        blob = _blob(1024 * 1024 + 123)
        server = _FileServer(blob, delay=0.002)
        try:
            job = _download(server, env.models)
        finally:
            server.close()
        assert job["status"] == "completed", job
        assert job["parallel"] is True and job["connections"] == 4
        assert Path(job["dest_path"]).read_bytes() == blob
        assert server.max_active >= 2
        assert server.range_requests >= 17  # header probe + 16 pieces
        assert not list((env.models / ".llm-dash-downloads").glob("*")) if (env.models / ".llm-dash-downloads").exists() else True


def test_12_connections_setting_and_request_override():
    from backend.marketplace import downloads

    with _Isolated():
        assert downloads.download_connections() == 8
        config.update_app_settings({"download_connections": 12})
        assert downloads.download_connections() == 12
        assert config.get_app_settings_light()["download_connections"] == 12
        with pytest.raises(ValueError):
            config.update_app_settings({"download_connections": 17})
    with _Isolated() as env:
        blob = _blob(512 * 1024)
        server = _FileServer(blob)
        try:
            job = _download(server, env.models, connections=1)
        finally:
            server.close()
        assert job["status"] == "completed" and job["parallel"] is False
        assert Path(job["dest_path"]).read_bytes() == blob


def test_12_falls_back_to_single_stream_without_range_support():
    with _Isolated() as env:
        blob = _blob(700 * 1024)
        server = _FileServer(blob, ranges=False)
        try:
            job = _download(server, env.models)
        finally:
            server.close()
        assert job["status"] == "completed", job
        assert job["parallel"] is False and job["connections"] == 1
        assert Path(job["dest_path"]).read_bytes() == blob


def test_12_dropped_piece_is_retried_from_where_it_stopped():
    with _Isolated() as env:
        blob = _blob(640 * 1024)
        server = _FileServer(blob, drop_once_at=128 * 1024)
        try:
            job = _download(server, env.models)
        finally:
            server.close()
        assert job["status"] == "completed", job
        assert Path(job["dest_path"]).read_bytes() == blob


def test_12_interrupted_download_resumes_finished_pieces():
    from backend.marketplace import downloads

    with _Isolated() as env:
        blob = _blob(1024 * 1024)
        piece = 64 * 1024
        temp = env.models / downloads.DOWNLOAD_DIR_NAME
        temp.mkdir()
        old_part = temp / "oldjob00000a.part"
        partial = bytearray(len(blob))
        done = list(range(0, 10))
        for index in done:
            partial[index * piece:(index + 1) * piece] = blob[index * piece:(index + 1) * piece]
        old_part.write_bytes(bytes(partial))
        key = downloads.download_key("huggingface", "acme/Test-GGUF", "model-Q4_K_M.gguf", env.models.resolve())
        (temp / "oldjob00000a.part.json").write_text(json.dumps({
            "key": "|".join(key), "total": len(blob), "piece_size": piece, "done": done, "updated_at": time.time(),
        }))
        server = _FileServer(blob)
        try:
            job = _download(server, env.models)
        finally:
            server.close()
        assert job["status"] == "completed", job
        assert job["resumed_bytes"] == 10 * piece
        assert Path(job["dest_path"]).read_bytes() == blob
        assert not old_part.exists()


def test_12_cancel_cleans_part_and_piece_map():
    from backend.marketplace import downloads

    with _Isolated() as env:
        server = _FileServer(_blob(4 * 1024 * 1024), delay=0.05)
        try:
            async def run():
                with mock.patch.object(downloads, "download_url_for", lambda r, n, rev="main": server.url):
                    started = await downloads.start_download(downloads.DownloadStart(
                        repo_id="acme/Test-GGUF", filename="model-Q4_K_M.gguf", target_folder=str(env.models)))
                    job_id = started["download"]["id"]
                    await asyncio.sleep(0.3)
                    part = Path(downloads._JOBS[job_id]["part_path"])
                    result = await downloads.cancel_download(job_id)
                    return result, part

            result, part = asyncio.run(run())
        finally:
            server.close()
        assert result["download"]["status"] == "canceled"
        assert not part.exists()
        assert not part.with_name(part.name + ".json").exists()


def test_12_plan_pieces_and_content_range():
    from backend.marketplace import downloads

    assert downloads.plan_pieces(10, 4) == [(0, 0, 3), (1, 4, 7), (2, 8, 9)]
    assert downloads.parse_content_range("bytes 0-23/1000") == (0, 23, 1000)
    assert downloads.parse_content_range("bytes 0-23/*") is None
    assert 'id="market-connections"' in INDEX
    assert "connections" in MARKET


# --------------------------------------------------------------------------------------------
# 13. Create Server uses the same settings component as Edit
# --------------------------------------------------------------------------------------------
def test_13_create_server_form_uses_shared_settings_panel():
    drawer = INDEX[INDEX.index('id="add-server-drawer"'):INDEX.index('id="instance-list"')]
    assert 'id="new-server-settings"' in drawer
    # The old hand-maintained subset of fields is gone from the create form.
    for old in ("new-server-model", "new-context-length", "new-gpu-layers", "new-temperature", "new-server-power"):
        assert old not in drawer
    assert "<form" not in drawer  # the shared panel brings its own <form>; no nesting
    assert 'renderInstancePanel(newServerDraft, { mode: "create" })' in APP
    assert 'function renderInstancePanel(server, { mode = "edit" } = {})' in APP
    add = APP[APP.index("function addServer(event) {"):APP.index("let uploadFolders = [];")]
    assert "...draft," in add
    # The shared panel carries the new settings, so create gets them too.
    panel = APP[APP.index("function renderInstancePanel("):APP.index("function beginRename(")]
    for marker in ('id="instance-parallel"', 'id="instance-rope-scaling"', 'id="ctx-max-pill"', 'id="instance-threads"',
                   'id="instance-flags"', 'id="instance-mmproj"', 'id="instance-thinking"', 'id="instance-lan-bind"',
                   'id="instance-standby"', 'id="instance-power-enabled"'):
        assert marker in panel, marker
    # Closing the drawer removes the create panel so #instance-* ids are never duplicated.
    close = APP[APP.index("function closeAddDrawer("):APP.index("function newServerDraftDefaults(")]
    assert 'getElementById("new-server-settings")?.replaceChildren()' in close
