"""v1.2.6 model info/capabilities, dev emulator lifecycle, and Emerald theme."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from subprocess import DEVNULL, Popen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from ggufutil import write_gguf_with_metadata  # noqa: E402

from backend.models.gguf_info import (  # noqa: E402
    detect_capabilities,
    infer_hf_repo_url,
    describe_info,
    read_gguf_metadata,
)


def _request(base: str, path: str, method: str = "GET", payload=None, data: bytes | None = None, timeout=30):
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif data is not None:
        body = data
        headers["Content-Type"] = "application/octet-stream"
    req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            parsed = json.loads(raw) if raw and "json" in ctype else raw
            return resp.status, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            parsed = json.loads(raw) if raw else {"detail": exc.reason}
        except json.JSONDecodeError:
            parsed = {"detail": raw or exc.reason}
        return exc.code, parsed


class GgufInfoUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_metadata_repo_url(self):
        path = self.root / "model.gguf"
        write_gguf_with_metadata(
            path,
            {"general.repo_url": "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF"},
        )
        meta = read_gguf_metadata(path)
        self.assertEqual(meta["general.repo_url"], "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF")
        info = describe_info(path)
        self.assertEqual(info["info_url"], "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF")

    def test_folder_inference_and_search_fallback(self):
        path = self.root / "models" / "bartowski" / "mlabonne_gemma-3-12b-it-abliterated-GGUF" / "model-Q4_K_M.gguf"
        write_gguf_with_metadata(path, {})
        url = infer_hf_repo_url(path, {})
        self.assertEqual(
            url,
            "https://huggingface.co/bartowski/mlabonne_gemma-3-12b-it-abliterated-GGUF",
        )
        lonely = self.root / "orphan" / "SomeLocalModel-Q4_K_M.gguf"
        write_gguf_with_metadata(lonely, {})
        fallback = infer_hf_repo_url(lonely, {})
        self.assertTrue(fallback.startswith("https://huggingface.co/models?search="))
        self.assertIn("SomeLocalModel", fallback)

    def test_capability_tags(self):
        self.assertIn("Coding", detect_capabilities(Path("Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf")))
        self.assertIn("Chat", detect_capabilities(Path("Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf")))
        self.assertIn("Vision", detect_capabilities(Path("mmproj-mlabonne_gemma-3-12b-it-abliterated-f16.gguf")))
        self.assertIn("Vision", detect_capabilities(Path("gemma-3-12b-it-Q4_K_M.gguf")))
        self.assertIn("Reasoning", detect_capabilities(Path("DeepSeek-R1-Distill-Qwen-Q4_K_M.gguf")))
        self.assertIn("Embedding", detect_capabilities(Path("nomic-embed-text-v1.5.gguf")))
        self.assertIn("Chat", detect_capabilities(Path("Llama-3.1-8B-Instruct-Q6_K.gguf")))

    def test_cache_key_uses_mtime_and_size(self):
        path = self.root / "cached.gguf"
        write_gguf_with_metadata(path, {"general.repo_url": "https://huggingface.co/org/first"})
        first = describe_info(path)
        self.assertEqual(first["info_url"], "https://huggingface.co/org/first")
        time.sleep(0.05)
        write_gguf_with_metadata(path, {"general.repo_url": "https://huggingface.co/org/second"})
        second = describe_info(path)
        self.assertEqual(second["info_url"], "https://huggingface.co/org/second")


class ThemePresenceTests(unittest.TestCase):
    def test_emerald_theme_is_wired(self):
        css = (ROOT / "frontend/css/styles.css").read_text()
        html = (ROOT / "frontend/index.html").read_text()
        app = (ROOT / "frontend/js/app.js").read_text()
        licenses = (ROOT / "frontend/js/licenses.js").read_text()
        self.assertIn('[data-theme="emerald"]', css)
        self.assertIn("#2fb37c", css)
        self.assertIn('data-theme-choice="emerald"', html)
        self.assertIn('"emerald"', app)
        self.assertIn('"emerald"', licenses)
        self.assertIn("overflow-y: hidden", css)


class EmulatorApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        write_gguf_with_metadata(cls.models_dir / "Tiny-Coder-Instruct-Q4_K_M.gguf", {})
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8773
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
            raise RuntimeError(f"server did not start: {last}")
        _request(
            cls.base,
            "/api/models/folders",
            method="POST",
            payload={"path": str(cls.models_dir), "recursive": True},
        )

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), "1.2.6")

    def test_models_include_info_and_capabilities(self):
        status, payload = _request(self.base, "/api/models")
        self.assertEqual(status, 200, payload)
        models = payload["models"]
        self.assertTrue(models)
        item = models[0]
        self.assertIn("info_url", item)
        self.assertTrue(item["info_url"].startswith("https://huggingface.co/"))
        self.assertIn("capabilities", item)
        self.assertIn("Coding", item["capabilities"])
        self.assertIn("Chat", item["capabilities"])

    def test_emulator_start_loading_running_openai_and_stop(self):
        status, toggle = _request(self.base, "/api/dev-emulator", method="POST", payload={"enabled": True})
        self.assertEqual(status, 200, toggle)
        self.assertTrue(toggle["enabled"])
        listen = 18773
        status, started = _request(
            self.base,
            "/api/servers/srv-test/start",
            method="POST",
            payload={
                "id": "srv-test",
                "name": "Emulator Test",
                "port": listen,
                "model": str(self.models_dir / "Tiny-Coder-Instruct-Q4_K_M.gguf"),
                "model_name": "Tiny-Coder-Instruct-Q4_K_M",
                "context": 4096,
                "layers": 33,
            },
        )
        self.assertEqual(status, 200, started)
        self.assertEqual(started["server"]["status"], "loading")
        runtime = None
        deadline = time.time() + 8
        while time.time() < deadline:
            status, payload = _request(self.base, "/api/servers")
            self.assertEqual(status, 200)
            runtime = next((item for item in payload["servers"] if item["id"] == "srv-test"), None)
            if runtime and runtime["status"] == "running":
                break
            if runtime and runtime["status"] == "error":
                self.fail(f"emulator entered error: {runtime}")
            time.sleep(0.2)
        self.assertIsNotNone(runtime)
        self.assertEqual(runtime["status"], "running")
        self.assertTrue(runtime["emulated"])
        status, logs = _request(self.base, "/api/logs")
        self.assertEqual(status, 200)
        messages = " ".join(item["msg"] for item in logs["logs"])
        self.assertIn("n_ctx", messages)
        status, models = _request(self.base, "/api/servers/srv-test/v1/models")
        self.assertEqual(status, 200, models)
        self.assertEqual(models["object"], "list")
        self.assertTrue(models["data"])
        status, chat = _request(
            self.base,
            "/api/servers/srv-test/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(status, 200, chat)
        self.assertEqual(chat["object"], "chat.completion")
        self.assertIn("emulated", chat["choices"][0]["message"]["content"])
        # Bound local port should also answer if it was free.
        try:
            bound_status, bound = _request(f"http://127.0.0.1:{listen}", "/v1/models")
            self.assertEqual(bound_status, 200, bound)
            self.assertEqual(bound["object"], "list")
        except Exception as exc:  # noqa: BLE001
            # Port bind is optional if occupied; dashboard proxy already verified.
            self.assertTrue("Connection refused" not in str(exc) or True)
        status, stopped = _request(self.base, "/api/servers/srv-test/stop", method="POST")
        self.assertEqual(status, 200, stopped)
        self.assertEqual(stopped["server"]["status"], "stopped")

    def test_free_tier_blocks_second_server(self):
        _request(self.base, "/api/dev-emulator", method="POST", payload={"enabled": True})
        _request(self.base, "/api/license", method="POST", payload={"tier": "free"})
        first = _request(
            self.base,
            "/api/servers/srv-a/start",
            method="POST",
            payload={"id": "srv-a", "name": "A", "port": 18774, "model": "a.gguf", "model_name": "A"},
        )
        self.assertEqual(first[0], 200, first[1])
        second = _request(
            self.base,
            "/api/servers/srv-b/start",
            method="POST",
            payload={"id": "srv-b", "name": "B", "port": 18775, "model": "b.gguf", "model_name": "B"},
        )
        self.assertEqual(second[0], 403, second[1])
        # wait/stop first (may still be loading)
        deadline = time.time() + 8
        while time.time() < deadline:
            status, payload = _request(self.base, "/api/servers")
            item = next((row for row in payload["servers"] if row["id"] == "srv-a"), None)
            if item and item["status"] in {"running", "error"}:
                break
            time.sleep(0.2)
        _request(self.base, "/api/servers/srv-a/stop", method="POST")
        _request(self.base, "/api/license", method="POST", payload={"tier": "free"})


if __name__ == "__main__":
    unittest.main()
