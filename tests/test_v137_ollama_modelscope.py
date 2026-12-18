"""v1.3.7 Ollama Library and ModelScope built-in GGUF marketplace sources."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import IsolatedAsyncioTestCase
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import DEVNULL, Popen
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend.marketplace.modelscope import (  # noqa: E402
    _collect_gguf,
    _params_billions,
    modelscope_resolve_url,
)
from backend.marketplace.ollama import (  # noqa: E402
    _ollama_card,
    model_layer,
    ollama_filename,
    parse_search_html,
)
from backend.marketplace.huggingface import clear_hf_cache  # noqa: E402
from backend.marketplace.modelscope import list_modelscope_files  # noqa: E402
from backend.marketplace.sources import RESERVED_IDS  # noqa: E402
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


OLLAMA_SEARCH_HTML = """
<ul data-result-count="3">
  <li>
    <a href="/library/qwen3" class="group grid grid-cols-1">
      <h2 title="qwen3"><span>qwen3</span></h2>
      <span class="text-muted" title="Updated October 10, 2025">1y</span>
      <span class="inline-flex items-center rounded-md bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-600">tools</span>
      <span class="inline-flex items-center rounded-md bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-600">thinking</span>
      <p class="mt-1 line-clamp-2">Qwen3 is the latest generation of large language models.</p>
      <span title="45,334,949 downloads"><span>45.3M</span></span>
      <span>58 tags</span>
      <span class="inline-flex items-center rounded-md bg-[#ddf4ff] px-2 py-0.5 text-xs font-medium text-blue-600">0.6b</span>
      <span class="inline-flex items-center rounded-md bg-[#ddf4ff] px-2 py-0.5 text-xs font-medium text-blue-600">8b</span>
      <span class="inline-flex items-center rounded-md bg-[#ddf4ff] px-2 py-0.5 text-xs font-medium text-blue-600">235b</span>
    </a>
  </li>
  <li>
    <a href="/library/qwen3-vl" class="group grid grid-cols-1">
      <h2 title="qwen3-vl"><span>qwen3-vl</span></h2>
      <span class="text-indigo-600">vision</span>
      <p class="mt-1 line-clamp-2">Qwen3 vision-language model.</p>
      <span title="1,200,000 downloads"><span>1.2M</span></span>
      <span>4 tags</span>
      <span class="bg-[#ddf4ff]">2b</span>
    </a>
  </li>
  <li>
    <a href="/library/huge-llm" class="group grid grid-cols-1">
      <h2 title="huge-llm"><span>huge-llm</span></h2>
      <p class="mt-1 line-clamp-2">A 70B only model.</p>
      <span title="10 downloads"><span>10</span></span>
      <span class="bg-[#ddf4ff]">70b</span>
    </a>
  </li>
</ul>
"""

DIGEST_06 = "sha256:7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa"
DIGEST_Q4 = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
DIGEST_LATEST = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"


def _manifest(digest: str, size: int) -> dict:
    return {
        "schemaVersion": 2,
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "layers": [
            {"mediaType": "application/vnd.ollama.image.model", "digest": digest, "size": size},
            {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:deadbeef", "size": 12},
        ],
    }


class ParseAndUrlTests(unittest.TestCase):
    def test_parse_ollama_search_html(self):
        cards = parse_search_html(OLLAMA_SEARCH_HTML)
        names = [item["repo_id"] for item in cards]
        self.assertEqual(names, ["qwen3", "qwen3-vl", "huge-llm"])
        qwen = cards[0]
        self.assertEqual(qwen["downloads"], 45334949)
        self.assertEqual(qwen["last_modified"], "October 10, 2025")
        self.assertIn("0.6b", qwen["size_tags"])
        self.assertIn("thinking", qwen["capabilities_raw"])
        self.assertEqual(qwen["tag_count"], 58)

    def test_ollama_filename_and_manifest_layer(self):
        self.assertEqual(ollama_filename("qwen3", "0.6b-q4_K_M"), "qwen3-0.6b-q4_K_M.gguf")
        self.assertEqual(ollama_filename("llama3.2", "latest"), "llama3.2-latest.gguf")
        self.assertEqual(ollama_filename("qwen3!", "0.6b"), "qwen3-0.6b.gguf")
        layer = model_layer(_manifest(DIGEST_06, 522640096))
        self.assertEqual(layer["digest"], DIGEST_06)
        self.assertEqual(layer["size"], 522640096)
        self.assertIsNone(model_layer({"layers": [{"mediaType": "application/vnd.ollama.image.template", "digest": DIGEST_06}]}))

    def test_ollama_vram_uses_smallest_family_size(self):
        card = _ollama_card(
            {
                "repo_id": "qwen3",
                "downloads": 10,
                "likes": 0,
                "tags": ["0.6b", "235b"],
                "size_tags": ["0.6b", "235b"],
                "capabilities_raw": ["thinking"],
                "description": "Qwen3 family",
            }
        )
        self.assertEqual(card["source_id"], "ollama")
        self.assertEqual(card["source_name"], "Ollama Library")
        self.assertEqual(card["param_billions"], 0.6)
        self.assertLess(card["estimated_min_vram_gb"], 1.0)
        self.assertFalse(card["size_unknown"])

    def test_modelscope_urls_and_file_parse(self):
        url = modelscope_resolve_url("unsloth/Qwen3-30B-A3B-GGUF", "BF16/Qwen3-30B-A3B-Q2_K.gguf")
        self.assertTrue(url.startswith("https://modelscope.cn/models/unsloth/Qwen3-30B-A3B-GGUF/resolve/master/"))
        self.assertIn("BF16/Qwen3-30B-A3B-Q2_K.gguf", url)
        files = _collect_gguf(
            [
                {"Path": "README.md", "Type": "blob", "Size": 12},
                {"Path": "Qwen3-30B-A3B-Q2_K.gguf", "Type": "blob", "Size": 12_000_000_000},
                {"Path": "nested/model-Q4_K_M.gguf", "Type": "blob", "Size": 5_000_000_000},
                {"Name": "src", "Type": "tree", "Size": 0},
            ],
            "unsloth/Qwen3-30B-A3B-GGUF",
            "master",
            {"has_gpu": True, "vram_bytes": 8 * 1024**3, "ram_bytes": 32 * 1024**3},
        )
        names = [item["filename"] for item in files]
        self.assertEqual(names, ["nested/model-Q4_K_M.gguf", "Qwen3-30B-A3B-Q2_K.gguf"])
        self.assertEqual(files[0]["quant"], "Q4_K_M")
        self.assertIn("fit", files[0])
        self.assertTrue(files[0]["download_url"].endswith("nested/model-Q4_K_M.gguf"))
        self.assertEqual(_params_billions(448931056), 0.4489)
        self.assertEqual(_params_billions(7), 7.0)

    def test_reserved_source_ids(self):
        self.assertEqual(RESERVED_IDS, {"huggingface", "hf", "ollama", "modelscope", "all"})


class MarketplaceOllamaModelscopeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        cls.valid_path = root / "payload.gguf"
        write_gguf_with_metadata(cls.valid_path, {})
        cls.gguf = cls.valid_path.read_bytes()
        cls.ollama_web_port = 18781
        cls.ollama_reg_port = 18782
        cls.ms_port = 18783
        cls.hf_port = 18784
        cls.app_port = 8781

        q4_size = 4 * 1024 * 1024
        latest_size = 5 * 1024 * 1024
        cls.q4_size = q4_size
        cls.latest_size = latest_size
        gguf = cls.gguf

        class OllamaWebHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/search":
                    body = OLLAMA_SEARCH_HTML.encode("utf-8")
                    self._send(200, body, "text/html; charset=utf-8")
                    return
                if parsed.path == "/library/qwen3/tags":
                    body = json.dumps({"tags": ["latest", "0.6b", "0.6b-q4_K_M"]}).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                self.send_error(404)

            def log_message(self, *_args):
                return

            def _send(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class OllamaRegistryHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                manifests = {
                    "/v2/library/qwen3/manifests/0.6b": _manifest(DIGEST_06, 600_000),
                    "/v2/library/qwen3/manifests/0.6b-q4_K_M": _manifest(DIGEST_Q4, q4_size),
                    "/v2/library/qwen3/manifests/latest": _manifest(DIGEST_LATEST, latest_size),
                }
                if parsed.path in manifests:
                    body = json.dumps(manifests[parsed.path]).encode("utf-8")
                    self._send(200, body, "application/vnd.docker.distribution.manifest.v2+json")
                    return
                if parsed.path.startswith("/v2/library/qwen3/blobs/"):
                    self._send(200, gguf, "application/octet-stream")
                    return
                self.send_error(404)

            def do_HEAD(self):
                self.do_GET()

            def log_message(self, *_args):
                return

            def _send(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

        class ModelScopeHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                query = parse_qs(parsed.query)
                if parsed.path == "/openapi/v1/models":
                    needle = (query.get("search") or [""])[0].lower()
                    if needle == "slow":
                        time.sleep(20)
                        self.send_error(504)
                        return
                    rows = [
                        {
                            "id": "unsloth/Qwen3-30B-A3B-GGUF",
                            "display_name": "Qwen3-30B-A3B-GGUF",
                            "description": "Qwen3 GGUF",
                            "downloads": 9000,
                            "likes": 40,
                            "last_modified": "2026-01-02T00:00:00Z",
                            "params": 3_000_000_000,
                            "tags": ["library:gguf", "custom_tag:gguf"],
                            "tasks": ["text-generation"],
                            "private": False,
                        },
                        {
                            "id": "org/Qwen-VL-GGUF",
                            "display_name": "Qwen-VL-GGUF",
                            "downloads": 400,
                            "likes": 8,
                            "last_modified": "2026-01-03T00:00:00Z",
                            "tags": ["library:gguf", "custom_tag:vision"],
                            "tasks": ["image-text-to-text"],
                            "private": False,
                        },
                        {
                            "id": "hidden/secret-GGUF",
                            "downloads": 1,
                            "tags": ["library:gguf"],
                            "private": True,
                        },
                    ]
                    if needle:
                        rows = [item for item in rows if needle in item["id"].lower() or needle in (item.get("display_name") or "").lower()]
                    body = json.dumps({"success": True, "data": {"models": rows, "total_count": len(rows)}}).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                if parsed.path == "/api/v1/models/unsloth/Qwen3-30B-A3B-GGUF/repo/files":
                    body = json.dumps(
                        {
                            "Code": 200,
                            "Data": {
                                "Files": [
                                    {"Name": "README.md", "Path": "README.md", "Type": "blob", "Size": 12},
                                    {
                                        "Name": "Qwen3-30B-A3B-Q2_K.gguf",
                                        "Path": "Qwen3-30B-A3B-Q2_K.gguf",
                                        "Type": "blob",
                                        "Size": 12_000_000_000,
                                    },
                                    {
                                        "Name": "model-Q4_K_M.gguf",
                                        "Path": "Q4_K_M/model-Q4_K_M.gguf",
                                        "Type": "blob",
                                        "Size": 2_000_000_000,
                                    },
                                ]
                            },
                        }
                    ).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                if parsed.path.endswith(".gguf"):
                    self._send(200, gguf, "application/octet-stream")
                    return
                self.send_error(404)

            def do_HEAD(self):
                self.do_GET()

            def log_message(self, *_args):
                return

            def _send(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

        class HfHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path in {"/models", "/models/"}:
                    rows = [
                        {
                            "id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
                            "author": "Qwen",
                            "downloads": 100,
                            "likes": 4,
                            "lastModified": "2026-01-02T00:00:00.000Z",
                            "tags": ["gguf", "qwen"],
                            "pipeline_tag": "text-generation",
                        }
                    ]
                    body = json.dumps(rows).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def log_message(self, *_args):
                return

        cls.servers = [
            ThreadingHTTPServer(("127.0.0.1", cls.ollama_web_port), OllamaWebHandler),
            ThreadingHTTPServer(("127.0.0.1", cls.ollama_reg_port), OllamaRegistryHandler),
            ThreadingHTTPServer(("127.0.0.1", cls.ms_port), ModelScopeHandler),
            ThreadingHTTPServer(("127.0.0.1", cls.hf_port), HfHandler),
        ]
        for server in cls.servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()

        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        env["LLM_DASH_HF_BASE"] = f"http://127.0.0.1:{cls.hf_port}"
        env["LLM_DASH_OLLAMA_WEB"] = f"http://127.0.0.1:{cls.ollama_web_port}"
        env["LLM_DASH_OLLAMA_REGISTRY"] = f"http://127.0.0.1:{cls.ollama_reg_port}"
        env["LLM_DASH_MODELSCOPE_SITE"] = f"http://127.0.0.1:{cls.ms_port}"
        env["LLM_DASH_PROVIDER_TIMEOUT"] = "1"
        env["LLM_DASH_TEST_VRAM_BYTES"] = str(8 * 1024 * 1024 * 1024)
        env["LLM_DASH_TEST_RAM_BYTES"] = str(32 * 1024 * 1024 * 1024)
        cls.base = f"http://127.0.0.1:{cls.app_port}"
        cls.proc = Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.app_port),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=DEVNULL,
            stderr=DEVNULL,
        )
        deadline = time.time() + 15
        health = {}
        status = 0
        while time.time() < deadline:
            try:
                status, health = _request(cls.base, "/api/health", timeout=2)
                if status == 200:
                    break
            except Exception:
                time.sleep(0.2)
        if status != 200 or health.get("status") != "ok":
            cls.proc.terminate()
            raise RuntimeError(f"uvicorn failed to start: {health}")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.proc.terminate()
            cls.proc.wait(timeout=8)
        except Exception:
            cls.proc.kill()
        for server in cls.servers:
            try:
                server.shutdown()
            except Exception:
                pass
        cls.tmpdir.cleanup()

    def test_health_version(self):
        status, payload = _request(self.base, "/api/health")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload.get("version"), f"{__version__}")

    def test_builtin_sources_listed_and_protected(self):
        status, listed = _request(self.base, "/api/marketplace/sources")
        self.assertEqual(status, 200, listed)
        ids = [item["id"] for item in listed["sources"]]
        self.assertEqual(ids[:3], ["huggingface", "ollama", "modelscope"])
        by_id = {item["id"]: item for item in listed["sources"]}
        self.assertTrue(all(by_id[key]["builtin"] and by_id[key]["enabled"] for key in ("huggingface", "ollama", "modelscope")))
        self.assertEqual(by_id["ollama"]["name"], "Ollama Library")
        self.assertEqual(by_id["modelscope"]["name"], "ModelScope")
        for source_id in ("ollama", "modelscope", "huggingface"):
            status, denied = _request(self.base, f"/api/marketplace/sources/{source_id}", "DELETE")
            self.assertEqual(status, 400, denied)
            status, denied = _request(self.base, f"/api/marketplace/sources/{source_id}", "PATCH", {"enabled": False})
            self.assertEqual(status, 400, denied)

    def test_search_ollama_and_vram_filter(self):
        status, payload = _request(self.base, "/api/marketplace/search?q=qwen&source=ollama&limit=5")
        self.assertEqual(status, 200, payload)
        ids = [item["repo_id"] for item in payload["models"]]
        self.assertIn("qwen3", ids)
        self.assertIn("qwen3-vl", ids)
        qwen = next(item for item in payload["models"] if item["repo_id"] == "qwen3")
        self.assertEqual(qwen["source_id"], "ollama")
        self.assertEqual(qwen["source_name"], "Ollama Library")
        self.assertEqual(qwen["downloads"], 45334949)
        self.assertEqual(qwen["param_billions"], 0.6)
        self.assertIn("page_url", qwen)

        status, filtered = _request(self.base, "/api/marketplace/search?source=ollama&max_vram_gb=8")
        self.assertEqual(status, 200, filtered)
        ids = [item["repo_id"] for item in filtered["models"]]
        self.assertIn("qwen3", ids)
        self.assertNotIn("huge-llm", ids)

        status, vision = _request(self.base, "/api/marketplace/search?source=ollama&category=vision")
        self.assertEqual(status, 200, vision)
        self.assertEqual([item["repo_id"] for item in vision["models"]], ["qwen3-vl"])

    def test_search_modelscope(self):
        status, payload = _request(self.base, "/api/marketplace/search?q=qwen&source=modelscope&limit=5")
        self.assertEqual(status, 200, payload)
        ids = [item["repo_id"] for item in payload["models"]]
        self.assertIn("unsloth/Qwen3-30B-A3B-GGUF", ids)
        self.assertNotIn("hidden/secret-GGUF", ids)
        card = next(item for item in payload["models"] if item["repo_id"] == "unsloth/Qwen3-30B-A3B-GGUF")
        self.assertEqual(card["source_id"], "modelscope")
        self.assertEqual(card["source_name"], "ModelScope")
        self.assertEqual(card["downloads"], 9000)
        status, vision = _request(self.base, "/api/marketplace/search?source=modelscope&category=vision")
        self.assertEqual(status, 200, vision)
        self.assertEqual([item["repo_id"] for item in vision["models"]], ["org/Qwen-VL-GGUF"])

    def test_search_all_is_concurrent_and_warns_on_timeout(self):
        status, payload = _request(self.base, "/api/marketplace/search?q=qwen&source=all&limit=20")
        self.assertEqual(status, 200, payload)
        sources = {item["source_id"] for item in payload["models"]}
        self.assertTrue({"huggingface", "ollama", "modelscope"} <= sources)

        started = time.time()
        status, timed = _request(self.base, "/api/marketplace/search?q=slow&source=all&limit=5", timeout=8)
        elapsed = time.time() - started
        self.assertEqual(status, 200, timed)
        self.assertLess(elapsed, 6)
        warning_ids = {item["source_id"] for item in timed.get("warnings") or []}
        self.assertIn("modelscope", warning_ids)
        self.assertTrue(any(item["source_id"] == "huggingface" for item in timed["models"]))

    def test_files_ollama_and_modelscope(self):
        status, payload = _request(self.base, "/api/marketplace/files?repo_id=qwen3&source=ollama")
        self.assertEqual(status, 200, payload)
        by_name = {item["filename"]: item for item in payload["files"]}
        self.assertIn("qwen3-0.6b.gguf", by_name)
        self.assertIn("qwen3-0.6b-q4_K_M.gguf", by_name)
        self.assertIn("qwen3-latest.gguf", by_name)
        self.assertEqual(by_name["qwen3-0.6b.gguf"]["size_bytes"], 600_000)
        self.assertEqual(by_name["qwen3-0.6b-q4_K_M.gguf"]["quant"], "Q4_K_M")
        self.assertTrue(by_name["qwen3-0.6b.gguf"]["download_url"].endswith(f"/blobs/{DIGEST_06}"))
        self.assertIn("fit", by_name["qwen3-0.6b.gguf"])
        self.assertIn("fit_kind", by_name["qwen3-0.6b.gguf"])

        status, payload = _request(
            self.base,
            "/api/marketplace/files?repo_id=unsloth/Qwen3-30B-A3B-GGUF&source=modelscope",
        )
        self.assertEqual(status, 200, payload)
        names = [item["filename"] for item in payload["files"]]
        self.assertIn("Q4_K_M/model-Q4_K_M.gguf", names)
        self.assertNotIn("README.md", names)
        by_name = {item["filename"]: item for item in payload["files"]}
        self.assertEqual(by_name["Q4_K_M/model-Q4_K_M.gguf"]["quant"], "Q4_K_M")
        self.assertEqual(by_name["Q4_K_M/model-Q4_K_M.gguf"]["size_bytes"], 2_000_000_000)
        self.assertTrue(all("fit" in item and "fit_kind" in item for item in payload["files"]))

    def test_downloads_from_ollama_and_modelscope(self):
        for source, repo, filename in (
            ("ollama", "qwen3", "qwen3-0.6b.gguf"),
            ("modelscope", "unsloth/Qwen3-30B-A3B-GGUF", "Q4_K_M/model-Q4_K_M.gguf"),
        ):
            status, started = _request(
                self.base,
                "/api/marketplace/downloads",
                "POST",
                {
                    "repo_id": repo,
                    "filename": filename,
                    "target_folder": str(self.models_dir),
                    "source": source,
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
            self.assertTrue(dest.read_bytes().startswith(b"GGUF"))

    def test_frontend_contracts(self):
        index = (ROOT / "frontend/index.html").read_text()
        js = (ROOT / "frontend/js/marketplace.js").read_text()
        init = (ROOT / "backend/__init__.py").read_text()
        self.assertIn(f'__version__ = "{__version__}"', init)
        self.assertIn('option value="ollama">Ollama Library', index)
        self.assertIn('option value="modelscope">ModelScope', index)
        self.assertIn("Hugging Face, Ollama Library, and ModelScope are built in", index)
        self.assertIn('linkLabels[model.source_id]', js)
        self.assertIn("Ollama ↗", js)
        self.assertIn("ModelScope ↗", js)
        self.assertIn("page_url || model.hf_url", js)
        css = (ROOT / "frontend/css/styles.css").read_text()
        self.assertIn("data.folders", js)
        self.assertIn("data.upload_folders", js)
        self.assertIn("(read-only)", js)
        self.assertIn("option.disabled = !folder.writable", js)
        self.assertIn("Save to", js)
        self.assertIn("renderQuantDestination", js)
        self.assertIn("syncDestinationSelects", js)
        self.assertIn('select[data-market-dest]', js)
        self.assertIn('data-market-dest="1"', index)
        self.assertIn(".market-quant-dest", css)



class ModelScopeFallbackTests(IsolatedAsyncioTestCase):
    async def test_files_fall_back_when_primary_site_rate_limits(self):
        gguf_repo = "unsloth/Qwen3-30B-A3B-GGUF"
        payload = {
            "Code": 200,
            "Data": {
                "Files": [
                    {"Path": "model-Q4_K_M.gguf", "Type": "blob", "Size": 1234},
                ]
            },
        }

        class DenyHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"Code": 10013201001, "Message": "操作过于频繁，请稍后再试!", "Success": False}).encode()
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        class OkHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        deny = ThreadingHTTPServer(("127.0.0.1", 18785), DenyHandler)
        ok = ThreadingHTTPServer(("127.0.0.1", 18786), OkHandler)
        threading.Thread(target=deny.serve_forever, daemon=True).start()
        threading.Thread(target=ok.serve_forever, daemon=True).start()
        old_sites = os.environ.get("LLM_DASH_MODELSCOPE_SITES")
        os.environ["LLM_DASH_MODELSCOPE_SITES"] = "http://127.0.0.1:18785,http://127.0.0.1:18786"
        clear_hf_cache()
        try:
            result = await list_modelscope_files(gguf_repo)
        finally:
            if old_sites is None:
                os.environ.pop("LLM_DASH_MODELSCOPE_SITES", None)
            else:
                os.environ["LLM_DASH_MODELSCOPE_SITES"] = old_sites
            deny.shutdown()
            ok.shutdown()
            clear_hf_cache()
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["files"][0]["filename"], "model-Q4_K_M.gguf")
        self.assertTrue(result["files"][0]["download_url"].startswith("http://127.0.0.1:18786/models/"))


if __name__ == "__main__":
    unittest.main()
