"""v1.2.2 single and bulk model delete, with read-only rejection."""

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
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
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


class DeleteApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.readonly_dir = root / "readonly"
        cls.models_dir.mkdir(parents=True)
        cls.readonly_dir.mkdir()
        cls.readonly_file = cls.readonly_dir / "readonly-model.gguf"
        cls.readonly_file.write_bytes(b"READONLY-GGUF-BYTES")
        os.chmod(cls.readonly_dir, 0o555)
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8769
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

        for path in (cls.models_dir, cls.readonly_dir):
            status, added = _request(
                cls.base,
                "/api/models/folders",
                method="POST",
                payload={"path": str(path), "recursive": True},
            )
            if status not in {200, 409}:
                cls.proc.terminate()
                raise RuntimeError(f"could not add folder {path}: {status} {added}")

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

    def _write_model(self, name: str, payload: bytes) -> Path:
        path = self.models_dir / name
        path.write_bytes(payload)
        return path

    def _library(self):
        status, payload = _request(self.base, "/api/models")
        self.assertEqual(status, 200, payload)
        return payload

    def _by_name(self, name: str):
        return next((item for item in self._library()["models"] if item["filename"] == name), None)

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_models_include_writable_flag(self):
        self._write_model("writable-flag.gguf", b"WRITABLE-FLAG")
        payload = self._library()
        writable = next(item for item in payload["models"] if item["filename"] == "writable-flag.gguf")
        readonly = next(item for item in payload["models"] if item["filename"] == "readonly-model.gguf")
        self.assertTrue(writable["writable"])
        self.assertFalse(readonly["writable"])
        # cleanup
        status, result = _request(self.base, f"/api/models/{writable['id']}", method="DELETE")
        self.assertEqual(status, 200, result)

    def test_single_delete_writable(self):
        path = self._write_model("single-delete.gguf", b"SINGLE-DELETE")
        model = self._by_name("single-delete.gguf")
        self.assertIsNotNone(model)
        status, result = _request(self.base, f"/api/models/{model['id']}", method="DELETE")
        self.assertEqual(status, 200, result)
        self.assertEqual(result["deleted"], model["id"])
        self.assertFalse(path.exists())
        self.assertIsNone(self._by_name("single-delete.gguf"))

    def test_batch_delete_two_writable(self):
        first = self._write_model("batch-one.gguf", b"BATCH-ONE")
        second = self._write_model("batch-two.gguf", b"BATCH-TWO")
        ids = [self._by_name("batch-one.gguf")["id"], self._by_name("batch-two.gguf")["id"]]
        status, result = _request(
            self.base,
            "/api/models/delete-batch",
            method="POST",
            payload={"ids": ids},
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(sorted(result["deleted"]), sorted(ids))
        self.assertEqual(result["failed"], [])
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())
        names = [item["filename"] for item in result["models"]]
        self.assertNotIn("batch-one.gguf", names)
        self.assertNotIn("batch-two.gguf", names)

    def test_rejects_readonly_single_delete(self):
        model = self._by_name("readonly-model.gguf")
        self.assertIsNotNone(model)
        self.assertFalse(model["writable"])
        status, result = _request(self.base, f"/api/models/{model['id']}", method="DELETE")
        self.assertEqual(status, 403, result)
        self.assertIn("read-only", str(result.get("detail", "")).lower())
        self.assertTrue(self.readonly_file.exists())

    def test_batch_reports_readonly_and_missing(self):
        path = self._write_model("batch-keep-or-delete.gguf", b"BATCH-MIX")
        writable = self._by_name("batch-keep-or-delete.gguf")
        readonly = self._by_name("readonly-model.gguf")
        status, result = _request(
            self.base,
            "/api/models/delete-batch",
            method="POST",
            payload={"ids": [writable["id"], readonly["id"], "missing-id"]},
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(result["deleted"], [writable["id"]])
        reasons = {item["id"]: item["reason"] for item in result["failed"]}
        self.assertIn(readonly["id"], reasons)
        self.assertIn("read-only", reasons[readonly["id"]].lower())
        self.assertIn("missing-id", reasons)
        self.assertFalse(path.exists())
        self.assertTrue(self.readonly_file.exists())


if __name__ == "__main__":
    unittest.main()
