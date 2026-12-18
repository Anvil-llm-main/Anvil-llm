"""v1.3.6 marketplace VRAM filter and custom JSON catalog sources."""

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

from backend.marketplace.huggingface import (  # noqa: E402
    apply_vram_filter,
    estimated_min_vram_gb,
    parse_param_billions,
)
from backend.marketplace.sources import parse_catalog, validate_http_url  # noqa: E402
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
        "id": "Qwen/Qwen2.5-14B-Instruct-GGUF",
        "author": "Qwen",
        "downloads": 400000,
        "likes": 1200,
        "lastModified": "2026-01-03T00:00:00.000Z",
        "tags": ["gguf", "qwen"],
        "pipeline_tag": "text-generation",
    },
    {
        "id": "mystery/Unknown-Chat-GGUF",
        "author": "mystery",
        "downloads": 50,
        "likes": 1,
        "lastModified": "2026-01-04T00:00:00.000Z",
        "tags": ["gguf"],
        "pipeline_tag": "text-generation",
    },
    {
        "id": "meta-llama/Llama-3.1-70B-Instruct-GGUF",
        "author": "meta-llama",
        "downloads": 900000,
        "likes": 8000,
        "lastModified": "2026-01-05T00:00:00.000Z",
        "tags": ["gguf", "llama"],
        "pipeline_tag": "text-generation",
    },
]


class VramEstimateTests(unittest.TestCase):
    def test_parse_param_billions_and_vram_estimate(self):
        self.assertEqual(parse_param_billions("Qwen/Qwen2.5-7B-Instruct-GGUF"), 7)
        self.assertEqual(parse_param_billions("Qwen/Qwen2.5-14B-Instruct-GGUF"), 14)
        self.assertEqual(parse_param_billions("meta-llama/Llama-3.1-70B-Instruct-GGUF"), 70)
        self.assertEqual(parse_param_billions("x/Mixtral-8x7B-Instruct-GGUF"), 56)
        self.assertEqual(parse_param_billions("org/Qwen2.5-1.5B"), 1.5)
        self.assertEqual(parse_param_billions("org/Qwen2.5-0.5B"), 0.5)
        self.assertIsNone(parse_param_billions("mystery/Unknown-Chat-GGUF"))
        self.assertEqual(estimated_min_vram_gb(7), 4.5)
        self.assertEqual(estimated_min_vram_gb(14), 9.1)
        self.assertEqual(estimated_min_vram_gb(27), 17.6)
        self.assertEqual(estimated_min_vram_gb(32), 20.8)
        self.assertEqual(estimated_min_vram_gb(70), 45.5)

    def test_apply_vram_filter_keeps_unknown_at_bottom(self):
        models = [
            {"repo_id": "big", "estimated_min_vram_gb": 45.5},
            {"repo_id": "mid", "estimated_min_vram_gb": 9.1},
            {"repo_id": "small", "estimated_min_vram_gb": 4.5},
            {"repo_id": "mystery", "estimated_min_vram_gb": None},
        ]
        filtered = apply_vram_filter(models, 8, 12)
        self.assertEqual([item["repo_id"] for item in filtered], ["small", "mystery"])

    def test_http_url_and_catalog_parsing(self):
        self.assertEqual(validate_http_url("https://example.com/models.json"), "https://example.com/models.json")
        with self.assertRaises(ValueError):
            validate_http_url("file:///tmp/models.json")
        with self.assertRaises(ValueError):
            validate_http_url("javascript:alert(1)")
        with self.assertRaises(ValueError):
            validate_http_url("ftp://example.com/models.json")
        models = parse_catalog(
            {
                "models": [
                    {
                        "id": "me/tiny-7B",
                        "name": "Tiny",
                        "files": [
                            {"filename": "model-Q4_K_M.gguf", "url": "https://example.com/a.gguf", "size_bytes": 100},
                            {"name": "skip.bin", "download_url": "https://example.com/skip.bin"},
                            {"filename": "evil.gguf", "url": "file:///tmp/evil.gguf"},
                        ],
                    }
                ]
            },
            "src_test",
            "Lab",
        )
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["source_id"], "src_test")
        self.assertEqual(models[0]["source_name"], "Lab")
        self.assertEqual(models[0]["param_billions"], 7)
        self.assertEqual(len(models[0]["files"]), 1)
        self.assertEqual(models[0]["files"][0]["filename"], "model-Q4_K_M.gguf")


class MarketplaceVramSourceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        cls.valid_name = "tiny-chat-Q4_K_M.gguf"
        cls.valid_path = root / cls.valid_name
        write_gguf_with_metadata(cls.valid_path, {})
        cls.feed_port = 18779
        cls.hf_port = 18780
        cls.feed_url = f"http://127.0.0.1:{cls.feed_port}/catalog.json"

        class FileAndCatalogHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/catalog.json"):
                    payload = json.dumps(
                        {
                            "models": [
                                {
                                    "id": "lab/Tiny-Chat-7B",
                                    "name": "Tiny Chat",
                                    "author": "lab",
                                    "downloads": 12,
                                    "likes": 3,
                                    "tags": ["gguf"],
                                    "files": [
                                        {
                                            "filename": cls.valid_name,
                                            "url": f"http://127.0.0.1:{cls.feed_port}/{cls.valid_name}",
                                            "size_bytes": cls.valid_path.stat().st_size,
                                        },
                                        {
                                            "filename": "huge-F16.gguf",
                                            "url": f"http://127.0.0.1:{cls.feed_port}/huge-F16.gguf",
                                            "size_bytes": 16 * 1024 * 1024 * 1024,
                                        },
                                    ],
                                },
                                {
                                    "id": "lab/Huge-70B",
                                    "name": "Huge",
                                    "author": "lab",
                                    "downloads": 2,
                                    "files": [],
                                },
                            ]
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path.rstrip("/") == f"/{cls.valid_name}":
                    data = cls.valid_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)

            def do_HEAD(self):
                self.do_GET()

            def log_message(self, *_args):
                return

        class HfHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                from urllib.parse import parse_qs, urlparse

                parsed = urlparse(self.path)
                if parsed.path in {"/models", "/models/"}:
                    needle = (parse_qs(parsed.query).get("search") or [""])[0].lower()
                    rows = HF_MODELS
                    if needle:
                        rows = [item for item in rows if needle in item["id"].lower()]
                    payload = json.dumps(rows).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_error(404)

            def log_message(self, *_args):
                return

        cls.feed_http = ThreadingHTTPServer(("127.0.0.1", cls.feed_port), FileAndCatalogHandler)
        cls.hf_http = ThreadingHTTPServer(("127.0.0.1", cls.hf_port), HfHandler)
        threading.Thread(target=cls.feed_http.serve_forever, daemon=True).start()
        threading.Thread(target=cls.hf_http.serve_forever, daemon=True).start()

        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        env["LLM_DASH_HF_BASE"] = f"http://127.0.0.1:{cls.hf_port}"
        env["LLM_DASH_TEST_VRAM_BYTES"] = str(8 * 1024 * 1024 * 1024)
        env["LLM_DASH_TEST_RAM_BYTES"] = str(32 * 1024 * 1024 * 1024)
        cls.port = 8779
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
            cls.feed_http.shutdown()
            cls.hf_http.shutdown()
            raise RuntimeError(f"server did not start: {last}")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.feed_http.shutdown()
        cls.hf_http.shutdown()
        cls.feed_http.server_close()
        cls.hf_http.server_close()
        cls.tmpdir.cleanup()

    def test_version_is_1_3_6(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")
        init = (ROOT / "backend/__init__.py").read_text()
        index = (ROOT / "frontend/index.html").read_text()
        pyproject = (ROOT / "pyproject.toml").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn(f'version = "{__version__}"', pyproject)
        self.assertIn(f"v{__version__}", index)

    def test_search_filters_by_max_vram_gb(self):
        status, payload = _request(self.base, "/api/marketplace/search?q=qwen&max_vram_gb=8&source=huggingface")
        self.assertEqual(status, 200, payload)
        ids = [item["repo_id"] for item in payload["models"]]
        self.assertIn("Qwen/Qwen2.5-7B-Instruct-GGUF", ids)
        self.assertNotIn("Qwen/Qwen2.5-14B-Instruct-GGUF", ids)
        small = next(item for item in payload["models"] if item["repo_id"].endswith("7B-Instruct-GGUF"))
        self.assertEqual(small["param_billions"], 7)
        self.assertEqual(small["estimated_min_vram_gb"], 4.5)
        self.assertEqual(small["source_id"], "huggingface")
        self.assertIn("budget", payload)

        status, unfiltered = _request(self.base, "/api/marketplace/search?max_vram_gb=8&source=huggingface")
        self.assertEqual(status, 200, unfiltered)
        ids = [item["repo_id"] for item in unfiltered["models"]]
        self.assertIn("Qwen/Qwen2.5-7B-Instruct-GGUF", ids)
        self.assertNotIn("Qwen/Qwen2.5-14B-Instruct-GGUF", ids)
        self.assertNotIn("meta-llama/Llama-3.1-70B-Instruct-GGUF", ids)
        self.assertIn("mystery/Unknown-Chat-GGUF", ids)
        self.assertGreater(ids.index("mystery/Unknown-Chat-GGUF"), ids.index("Qwen/Qwen2.5-7B-Instruct-GGUF"))
        mystery = next(item for item in unfiltered["models"] if item["repo_id"].startswith("mystery/"))
        self.assertTrue(mystery["size_unknown"])

    def test_source_crud_and_custom_search(self):
        status, listed = _request(self.base, "/api/marketplace/sources")
        self.assertEqual(status, 200, listed)
        self.assertEqual(listed["sources"][0]["id"], "huggingface")
        self.assertTrue(listed["sources"][0]["builtin"])

        status, bad = _request(self.base, "/api/marketplace/sources", "POST", {"name": "Bad", "url": "file:///tmp/x.json"})
        self.assertEqual(status, 400, bad)

        status, created = _request(
            self.base,
            "/api/marketplace/sources",
            "POST",
            {"name": "Lab Catalog", "url": self.feed_url},
        )
        self.assertEqual(status, 200, created)
        source_id = created["source"]["id"]
        self.assertTrue(source_id.startswith("src_"))
        self.assertEqual(created["model_count"], 2)

        status, denied = _request(self.base, "/api/marketplace/sources/huggingface", "DELETE")
        self.assertEqual(status, 400, denied)

        status, payload = _request(
            self.base,
            f"/api/marketplace/search?q=tiny&source={source_id}&max_vram_gb=8",
        )
        self.assertEqual(status, 200, payload)
        ids = [item["repo_id"] for item in payload["models"]]
        self.assertEqual(ids, ["lab/Tiny-Chat-7B"])
        self.assertEqual(payload["models"][0]["source_name"], "Lab Catalog")
        self.assertNotIn("lab/Huge-70B", ids)

        status, files = _request(
            self.base,
            f"/api/marketplace/files?repo_id=lab/Tiny-Chat-7B&source={source_id}",
        )
        self.assertEqual(status, 200, files)
        names = [item["filename"] for item in files["files"]]
        self.assertIn(self.valid_name, names)
        self.assertTrue(all("fit" in item and "fit_kind" in item for item in files["files"]))

        status, started = _request(
            self.base,
            "/api/marketplace/downloads",
            "POST",
            {
                "repo_id": "lab/Tiny-Chat-7B",
                "filename": self.valid_name,
                "target_folder": str(self.models_dir),
                "source": source_id,
            },
        )
        self.assertEqual(status, 200, started)
        download_id = started["download"]["id"]
        deadline = time.time() + 8
        job = started["download"]
        while time.time() < deadline:
            status, current = _request(self.base, f"/api/marketplace/downloads/{download_id}")
            self.assertEqual(status, 200, current)
            job = current["download"]
            if job["status"] in {"completed", "error"}:
                break
            time.sleep(0.1)
        self.assertEqual(job["status"], "completed", job)
        dest = Path(job["dest_path"])
        self.assertTrue(dest.is_file())
        self.assertGreater(dest.stat().st_size, 8)

        status, patched = _request(self.base, f"/api/marketplace/sources/{source_id}", "PATCH", {"enabled": False})
        self.assertEqual(status, 200, patched)
        self.assertFalse(patched["source"]["enabled"])
        status, deleted = _request(self.base, f"/api/marketplace/sources/{source_id}", "DELETE")
        self.assertEqual(status, 200, deleted)

    def test_frontend_contracts(self):
        index = (ROOT / "frontend/index.html").read_text()
        css = (ROOT / "frontend/css/styles.css").read_text()
        js = (ROOT / "frontend/js/marketplace.js").read_text()
        self.assertIn('id="market-vram"', index)
        self.assertIn('id="market-vram-hardware">Fits My Hardware', index)
        self.assertIn("≤ 8 GB", index)
        self.assertIn("≤ 80 GB", index)
        self.assertIn('id="market-source"', index)
        self.assertIn('id="market-sources-btn"', index)
        self.assertIn('id="market-sources-drawer"', index)
        self.assertIn("JSON format example", index)
        self.assertIn('"models"', index)
        self.assertIn("max_vram_gb", js)
        self.assertIn("Show all", js)
        self.assertIn("Showing ", js)
        self.assertIn("No quants in this repo fit", js)
        self.assertIn("/api/marketplace/sources", js)
        self.assertIn(".market-toolbar-fields", css)
        self.assertIn("#market-sources-btn", css)
        # Toolbar controls stay 38px on desktop, including the new selects.
        block = css.split(".market-toolbar input[type=\"search\"]")[1].split("::-webkit")[0]
        self.assertIn("height: 38px", block)


if __name__ == "__main__":
    unittest.main()
