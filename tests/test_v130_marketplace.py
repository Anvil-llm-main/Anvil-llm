"""v1.3.0 Hugging Face marketplace, VRAM fit, downloads, and dashboard UX fixes."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import DEVNULL, Popen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend.marketplace.huggingface import infer_quant, vram_fit_badge  # noqa: E402
from backend import __version__


def _request(base: str, path: str, method: str = "GET", payload=None, timeout=30):
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return resp.status, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            parsed = json.loads(raw) if raw else {"detail": exc.reason}
        except json.JSONDecodeError:
            parsed = {"detail": raw or exc.reason}
        return exc.code, parsed


HF_MODELS = [
    {
        "id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "author": "Qwen",
        "downloads": 1200000,
        "likes": 4500,
        "lastModified": "2026-01-02T00:00:00.000Z",
        "tags": ["gguf", "qwen", "text-generation"],
        "pipeline_tag": "text-generation",
    },
    {
        "id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "author": "Qwen",
        "downloads": 800000,
        "likes": 2100,
        "lastModified": "2026-01-03T00:00:00.000Z",
        "tags": ["gguf", "code"],
        "pipeline_tag": "text-generation",
    },
    {
        "id": "bartowski/Llama-3.2-Vision-Instruct-GGUF",
        "author": "bartowski",
        "downloads": 90000,
        "likes": 300,
        "lastModified": "2026-01-04T00:00:00.000Z",
        "tags": ["gguf", "vision"],
        "pipeline_tag": "image-text-to-text",
    },
]


async def fake_hf(url: str, params=None):
    if url.endswith("/models") and "/tree/" not in url:
        query = str((params or {}).get("search") or "").lower()
        rows = HF_MODELS
        if query:
            rows = [item for item in rows if query in item["id"].lower()]
        return rows
    if "/tree/" in url or url.endswith("/tree/main"):
        return [
            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 4 * 1024 * 1024 * 1024},
            {"type": "file", "path": "model-Q8_0.gguf", "lfs": {"size": 9 * 1024 * 1024 * 1024}},
            {"type": "file", "path": "model-F16.gguf", "size": 16 * 1024 * 1024 * 1024},
            {"type": "file", "path": "README.md", "size": 128},
        ]
    raise AssertionError(f"unexpected HF url {url}")


class QuantAndFitUnitTests(unittest.TestCase):
    def test_infer_quant_labels(self):
        self.assertEqual(infer_quant("Qwen2.5-7B-Instruct-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(infer_quant("model.IQ4_XS.gguf"), "IQ4_XS")
        self.assertEqual(infer_quant("llama-q6_k.gguf"), "Q6_K")
        self.assertEqual(infer_quant("weights-Q8_0.gguf"), "Q8_0")

    def test_vram_fit_badges(self):
        gpu = {"has_gpu": True, "vram_bytes": 8 * 1024 * 1024 * 1024, "ram_bytes": 32 * 1024 * 1024 * 1024}
        ram = {"has_gpu": False, "vram_bytes": 0, "ram_bytes": 16 * 1024 * 1024 * 1024}
        self.assertEqual(vram_fit_badge(4 * 1024 * 1024 * 1024, gpu)["label"], "Fits in VRAM")
        self.assertEqual(vram_fit_badge(9 * 1024 * 1024 * 1024, gpu)["label"], "Partial Offload")
        self.assertEqual(vram_fit_badge(16 * 1024 * 1024 * 1024, gpu)["label"], "Too Large for VRAM")
        self.assertEqual(vram_fit_badge(4 * 1024 * 1024 * 1024, ram)["label"], "CPU/RAM fit")



class MarketplaceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        cls.readonly_dir = root / "readonly"
        cls.readonly_dir.mkdir()
        os.chmod(cls.readonly_dir, 0o555)
        cls.valid_name = "tiny-chat-Q4_K_M.gguf"
        cls.valid_path = root / cls.valid_name
        write_gguf_with_metadata(cls.valid_path, {})
        cls.invalid_name = "fake-model.gguf"
        cls.invalid_path = root / cls.invalid_name
        cls.invalid_path.write_bytes(b"NOTGGUF-FILE" * 20)
        cls.slow_event = threading.Event()

        class FileHandler(BaseHTTPRequestHandler):
            def _send(self, path: Path, slow=False):
                data = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command == "HEAD":
                    return
                if slow:
                    self.wfile.write(data[:16])
                    self.wfile.flush()
                    cls.slow_event.wait(timeout=8)
                    if not cls.slow_event.is_set():
                        try:
                            self.wfile.write(data[16:])
                        except BrokenPipeError:
                            return
                    return
                self.wfile.write(data)

            def do_HEAD(self):
                self.do_GET()

            def do_GET(self):
                name = self.path.lstrip("/")
                if name == cls.valid_name:
                    self._send(cls.valid_path)
                elif name == "slow-" + cls.valid_name:
                    self._send(cls.valid_path, slow=True)
                elif name == cls.invalid_name:
                    self._send(cls.invalid_path)
                else:
                    self.send_error(404)

            def log_message(self, *_args):
                return

        class HfHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                from urllib.parse import parse_qs, urlparse

                parsed = urlparse(self.path)
                if parsed.path == "/models" or parsed.path == "/models/":
                    query = parse_qs(parsed.query)
                    needle = (query.get("search") or [""])[0].lower()
                    rows = HF_MODELS
                    if needle:
                        rows = [item for item in rows if needle in item["id"].lower()]
                    payload = json.dumps(rows).encode("utf-8")
                elif "/tree/" in parsed.path:
                    payload = json.dumps(
                        [
                            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 4 * 1024 * 1024 * 1024},
                            {"type": "file", "path": "model-Q8_0.gguf", "lfs": {"size": 9 * 1024 * 1024 * 1024}},
                            {"type": "file", "path": "model-F16.gguf", "size": 16 * 1024 * 1024 * 1024},
                            {"type": "file", "path": "README.md", "size": 128},
                        ]
                    ).encode("utf-8")
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                return

        cls.files_http = ThreadingHTTPServer(("127.0.0.1", 18777), FileHandler)
        cls.hf_http = ThreadingHTTPServer(("127.0.0.1", 18778), HfHandler)
        threading.Thread(target=cls.files_http.serve_forever, daemon=True).start()
        threading.Thread(target=cls.hf_http.serve_forever, daemon=True).start()

        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        env["LLM_DASH_HF_BASE"] = "http://127.0.0.1:18778"
        env["LLM_DASH_DOWNLOAD_BASE"] = "http://127.0.0.1:18777"
        env["LLM_DASH_TEST_VRAM_BYTES"] = str(8 * 1024 * 1024 * 1024)
        env["LLM_DASH_TEST_RAM_BYTES"] = str(32 * 1024 * 1024 * 1024)
        cls.port = 8776
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=DEVNULL,
            stderr=DEVNULL,
        )
        deadline = time.time() + 8
        last = None
        while time.time() < deadline:
            try:
                status, payload = _request(cls.base, "/api/health")
                if status == 200:
                    cls.health = payload
                    break
                last = (status, payload)
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(0.1)
        else:
            cls.proc.terminate()
            cls.files_http.shutdown()
            cls.hf_http.shutdown()
            raise RuntimeError(f"server did not start: {last}")

    @classmethod
    def tearDownClass(cls):
        cls.slow_event.set()
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.files_http.shutdown()
        cls.hf_http.shutdown()
        cls.files_http.server_close()
        cls.hf_http.server_close()
        try:
            os.chmod(cls.readonly_dir, 0o755)
        except Exception:
            pass
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_search_returns_mocked_cards_and_capabilities(self):
        status, payload = _request(self.base, "/api/marketplace/search?q=qwen&sort=downloads&limit=5&source=huggingface")
        self.assertEqual(status, 200, payload)
        ids = [item["repo_id"] for item in payload["models"]]
        self.assertTrue(ids)
        self.assertTrue(all("Qwen/" in repo or "qwen" in repo.lower() for repo in ids))
        coder = next(item for item in payload["models"] if "Coder" in item["repo_id"])
        self.assertIn("Code", coder["capabilities"])
        self.assertTrue(coder["hf_url"].startswith("https://huggingface.co/"))
        self.assertIn("downloads", coder)

    def test_files_include_quants_and_vram_fit(self):
        status, payload = _request(
            self.base,
            "/api/marketplace/files?repo_id=Qwen/Qwen2.5-7B-Instruct-GGUF",
        )
        self.assertEqual(status, 200, payload)
        names = [item["filename"] for item in payload["files"]]
        self.assertIn("model-Q4_K_M.gguf", names)
        self.assertNotIn("README.md", names)
        by_name = {item["filename"]: item for item in payload["files"]}
        self.assertEqual(by_name["model-Q4_K_M.gguf"]["quant"], "Q4_K_M")
        self.assertEqual(by_name["model-Q4_K_M.gguf"]["fit"], "Fits in VRAM")
        self.assertEqual(by_name["model-Q8_0.gguf"]["fit"], "Partial Offload")
        self.assertEqual(by_name["model-F16.gguf"]["fit"], "Too Large for VRAM")
        self.assertGreater(by_name["model-Q4_K_M.gguf"]["size_bytes"], 0)
        self.assertTrue(by_name["model-Q4_K_M.gguf"]["size_human"])

    def test_download_validates_gguf_and_lands_in_folder(self):
        status, started = _request(
            self.base,
            "/api/marketplace/downloads",
            method="POST",
            payload={
                "repo_id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
                "filename": self.valid_name,
                "target_folder": str(self.models_dir),
            },
        )
        self.assertEqual(status, 200, started)
        job_id = started["download"]["id"]
        deadline = time.time() + 8
        job = started["download"]
        while time.time() < deadline:
            status, payload = _request(self.base, "/api/marketplace/downloads")
            self.assertEqual(status, 200)
            job = next((item for item in payload["downloads"] if item["id"] == job_id), None)
            if job and job["status"] in {"completed", "error"}:
                break
            time.sleep(0.1)
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "completed", job)
        dest = Path(job["dest_path"])
        self.assertTrue(dest.is_file())
        self.assertTrue(dest.read_bytes().startswith(b"GGUF"))
        part = self.models_dir / ".llm-dash-downloads" / f"{job_id}.part"
        self.assertFalse(part.exists())

    def test_invalid_header_aborts_and_cleans_part(self):
        status, started = _request(
            self.base,
            "/api/marketplace/downloads",
            method="POST",
            payload={
                "repo_id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
                "filename": self.invalid_name,
                "target_folder": str(self.models_dir),
            },
        )
        self.assertEqual(status, 200, started)
        job_id = started["download"]["id"]
        deadline = time.time() + 8
        job = started["download"]
        while time.time() < deadline:
            status, payload = _request(self.base, "/api/marketplace/downloads")
            job = next((item for item in payload["downloads"] if item["id"] == job_id), None)
            if job and job["status"] in {"completed", "error", "canceled"}:
                break
            time.sleep(0.1)
        self.assertEqual(job["status"], "error", job)
        self.assertIn("GGUF", job["error"])
        part = self.models_dir / ".llm-dash-downloads" / f"{job_id}.part"
        self.assertFalse(part.exists())

    def test_cancel_cleans_part_file(self):
        self.slow_event.clear()
        status, started = _request(
            self.base,
            "/api/marketplace/downloads",
            method="POST",
            payload={
                "repo_id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
                "filename": f"slow-{self.valid_name}",
                "target_folder": str(self.models_dir),
            },
        )
        self.assertEqual(status, 200, started)
        job_id = started["download"]["id"]
        time.sleep(0.2)
        status, canceled = _request(self.base, f"/api/marketplace/downloads/{job_id}", method="DELETE")
        self.slow_event.set()
        self.assertEqual(status, 200, canceled)
        self.assertEqual(canceled["download"]["status"], "canceled")
        part = self.models_dir / ".llm-dash-downloads" / f"{job_id}.part"
        self.assertFalse(part.exists())

    def test_readonly_folder_is_rejected(self):
        status, payload = _request(
            self.base,
            "/api/marketplace/downloads",
            method="POST",
            payload={
                "repo_id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
                "filename": self.valid_name,
                "target_folder": str(self.readonly_dir),
            },
        )
        self.assertEqual(status, 403, payload)
        self.assertIn("read-only", str(payload.get("detail") or payload).lower())

    def test_dashboard_and_marketplace_ux_contracts(self):
        index = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        market = (ROOT / "frontend/js/marketplace.js").read_text()
        self.assertNotIn("tab-badge", index.split("tab-marketplace")[1].split("</button>")[0])
        self.assertNotIn("Coming soon", index)
        self.assertIn('id="dashboard-log-viewer"', index)
        self.assertIn("Live Server Logs", index)
        self.assertIn("Search GGUF models", index)
        self.assertIn("Choose Quant & Download", market)
        self.assertIn("initMarketplace", app)
        self.assertIn("serverTagForLog", app)
        self.assertIn('status: "loading"', app)
        self.assertIn("updateServerLoadDom(server.id)", app)
        self.assertIn("beginRuntimePoll()", app)
        self.assertIn("resolved === \"error\" ? 3000 : 1800", app)
        self.assertIn("instance-title", app)
        self.assertIn("white-space: nowrap", css)
        self.assertIn(".dashboard-log-viewer", css)


if __name__ == "__main__":
    unittest.main()
