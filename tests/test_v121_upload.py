"""v1.2.1 chunked .gguf upload, writable folders, and safety checks."""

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
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from ggufutil import valid_gguf  # noqa: E402
from backend import __version__
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _request(base: str, path: str, method: str = "GET", payload=None, data: bytes | None = None):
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
        with urllib.request.urlopen(req, timeout=15) as resp:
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


class FilenameSanitizerTests(unittest.TestCase):
    def test_accepts_plain_gguf(self):
        from backend.models.uploader import sanitize_filename

        self.assertEqual(sanitize_filename("TinyLlama-Q4_K_M.GGUF"), "TinyLlama-Q4_K_M.gguf")

    def test_rejects_non_gguf_and_paths(self):
        from backend.models.uploader import sanitize_filename
        from fastapi import HTTPException

        for name in ("model.bin", "model.gguf.exe", "../evil.gguf", "/tmp/evil.gguf", "..\\evil.gguf", ".hidden.gguf"):
            with self.subTest(name=name):
                with self.assertRaises(HTTPException) as raised:
                    sanitize_filename(name)
                self.assertEqual(raised.exception.status_code, 400)


class UploadApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        cls.readonly_dir = root / "readonly"
        cls.readonly_dir.mkdir()
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8768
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

        status, added = _request(
            cls.base,
            "/api/models/folders",
            method="POST",
            payload={"path": str(cls.models_dir), "recursive": True},
        )
        if status not in {200, 409}:
            cls.proc.terminate()
            raise RuntimeError(f"could not add models folder: {status} {added}")
        status, added = _request(
            cls.base,
            "/api/models/folders",
            method="POST",
            payload={"path": str(cls.readonly_dir), "recursive": True},
        )
        if status not in {200, 409}:
            cls.proc.terminate()
            raise RuntimeError(f"could not add readonly folder: {status} {added}")
        os.chmod(cls.readonly_dir, 0o555)

    @classmethod
    def tearDownClass(cls):
        try:
            os.chmod(cls.readonly_dir, 0o755)
        except Exception:
            pass
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_folders_report_writable_and_free_space(self):
        status, payload = _request(self.base, "/api/models/folders")
        self.assertEqual(status, 200)
        folders = {item["path"]: item for item in payload["folders"]}
        writable = folders[str(self.models_dir.resolve())]
        readonly = folders[str(self.readonly_dir.resolve())]
        self.assertTrue(writable["writable"])
        self.assertGreater(writable["free_bytes"], 0)
        self.assertTrue(writable["free_human"])
        self.assertFalse(readonly["writable"])
        upload_paths = {item["path"] for item in payload["upload_folders"]}
        self.assertIn(str(self.models_dir.resolve()), upload_paths)
        self.assertNotIn(str(self.readonly_dir.resolve()), upload_paths)

    def test_multi_chunk_upload_appears_in_library(self):
        payload = valid_gguf(b"GGUF-TEST-CHUNK-ONE-" + b"A" * 20 + b"GGUF-TEST-CHUNK-TWO-" + b"B" * 20)
        mid = len(payload) // 2
        first, second = payload[:mid], payload[mid:]
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "tiny-upload-test.gguf",
                "size_bytes": len(payload),
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 200, init)
        upload_id = init["upload_id"]
        self.assertGreaterEqual(init["chunk_size"], 1)
        status, chunk1 = _request(
            self.base,
            f"/api/models/uploads/{upload_id}/chunk?offset=0",
            method="PUT",
            data=first,
        )
        self.assertEqual(status, 200, chunk1)
        self.assertEqual(chunk1["received_bytes"], len(first))
        self.assertEqual(chunk1["total_bytes"], len(payload))
        status, chunk2 = _request(
            self.base,
            f"/api/models/uploads/{upload_id}/chunk?offset={len(first)}",
            method="PUT",
            data=second,
        )
        self.assertEqual(status, 200, chunk2)
        self.assertEqual(chunk2["received_bytes"], len(payload))
        status, completed = _request(
            self.base,
            f"/api/models/uploads/{upload_id}/complete",
            method="POST",
        )
        self.assertEqual(status, 200, completed)
        self.assertTrue(completed.get("ok"))
        self.assertEqual(completed["model"]["filename"], "tiny-upload-test.gguf")
        final = self.models_dir / "tiny-upload-test.gguf"
        self.assertTrue(final.is_file())
        self.assertEqual(final.read_bytes(), payload)
        status, library = _request(self.base, "/api/models")
        self.assertEqual(status, 200)
        names = [item["filename"] for item in library["models"]]
        self.assertIn("tiny-upload-test.gguf", names)
        model_id = completed["model"]["id"]
        status, deleted = _request(self.base, f"/api/models/{model_id}", method="DELETE")
        self.assertEqual(status, 200, deleted)
        self.assertFalse(final.exists())

    def test_cancel_upload_removes_part_file(self):
        payload = valid_gguf(b"CANCEL-ME-PART-ONE" + b"X" * 32 + b"CANCEL-ME-PART-TWO" + b"Y" * 32)
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "cancel-me.gguf",
                "size_bytes": len(payload),
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 200, init)
        upload_id = init["upload_id"]
        half = payload[: len(payload) // 2]
        status, chunk = _request(
            self.base,
            f"/api/models/uploads/{upload_id}/chunk?offset=0",
            method="PUT",
            data=half,
        )
        self.assertEqual(status, 200, chunk)
        part = self.models_dir / ".llm-dash-uploads" / f"{upload_id}.part"
        self.assertTrue(part.is_file())
        status, cancelled = _request(
            self.base,
            f"/api/models/uploads/{upload_id}",
            method="DELETE",
        )
        self.assertEqual(status, 200, cancelled)
        self.assertFalse(part.exists())
        self.assertFalse((self.models_dir / "cancel-me.gguf").exists())

    def test_rejects_non_gguf(self):
        status, payload = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "not-a-model.bin",
                "size_bytes": 12,
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 400, payload)
        self.assertIn("gguf", str(payload.get("detail", "")).lower())

    def test_rejects_path_traversal_filename(self):
        status, payload = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "../evil.gguf",
                "size_bytes": 12,
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 400, payload)

    def test_rejects_readonly_folder(self):
        status, payload = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "into-readonly.gguf",
                "size_bytes": 12,
                "target_folder": str(self.readonly_dir.resolve()),
            },
        )
        self.assertEqual(status, 400, payload)
        self.assertIn("read-only", str(payload.get("detail", "")).lower())

    def test_rejects_insufficient_disk_space(self):
        status, payload = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "too-big.gguf",
                "size_bytes": 10**18,
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 507, payload)


if __name__ == "__main__":
    unittest.main()
