"""v1.2.3 browse mkdir/rmdir and upload to a custom subfolder."""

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


class FolderOpsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.readonly_dir = root / "readonly"
        cls.models_dir.mkdir(parents=True)
        cls.readonly_dir.mkdir()
        os.chmod(cls.readonly_dir, 0o555)
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8770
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

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_browse_reports_writable_and_free_space(self):
        status, payload = _request(self.base, f"/api/models/browse?path={self.models_dir}")
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["writable"])
        self.assertGreater(payload["free_bytes"], 0)
        self.assertTrue(payload["free_human"])
        status, readonly = _request(self.base, f"/api/models/browse?path={self.readonly_dir}")
        self.assertEqual(status, 200, readonly)
        self.assertFalse(readonly["writable"])

    def test_mkdir_and_duplicate_and_invalid_names(self):
        status, created = _request(
            self.base,
            "/api/models/browse/mkdir",
            method="POST",
            payload={"parent_path": str(self.models_dir), "name": "custom_sub"},
        )
        self.assertEqual(status, 200, created)
        dest = self.models_dir / "custom_sub"
        self.assertTrue(dest.is_dir())
        self.assertEqual(created["name"], "custom_sub")
        self.assertTrue(created["writable"])
        status, duplicate = _request(
            self.base,
            "/api/models/browse/mkdir",
            method="POST",
            payload={"parent_path": str(self.models_dir), "name": "custom_sub"},
        )
        self.assertEqual(status, 409, duplicate)
        for name in ("../bad", "a/b", ".hidden"):
            with self.subTest(name=name):
                status, payload = _request(
                    self.base,
                    "/api/models/browse/mkdir",
                    method="POST",
                    payload={"parent_path": str(self.models_dir), "name": name},
                )
                self.assertEqual(status, 400, payload)

    def test_mkdir_rejects_readonly(self):
        status, payload = _request(
            self.base,
            "/api/models/browse/mkdir",
            method="POST",
            payload={"parent_path": str(self.readonly_dir), "name": "nope"},
        )
        self.assertEqual(status, 403, payload)
        self.assertIn("read-only", str(payload.get("detail", "")).lower())

    def test_rmdir_empty_and_nonempty_and_protected(self):
        empty = self.models_dir / "empty_to_remove"
        empty.mkdir(exist_ok=True)
        status, deleted = _request(
            self.base,
            "/api/models/browse/rmdir",
            method="DELETE",
            payload={"path": str(empty)},
        )
        self.assertEqual(status, 200, deleted)
        self.assertFalse(empty.exists())

        packed = self.models_dir / "not_empty"
        packed.mkdir(exist_ok=True)
        (packed / "marker.gguf").write_bytes(b"NOPE")
        status, blocked = _request(
            self.base,
            "/api/models/browse/rmdir",
            method="DELETE",
            payload={"path": str(packed)},
        )
        self.assertEqual(status, 409, blocked)
        self.assertIn("not empty", str(blocked.get("detail", "")).lower())
        self.assertTrue(packed.is_dir())

        for protected in ("/", "/tmp", "/opt/llm-dash", "/opt/llm-dash/models", "/etc"):
            with self.subTest(path=protected):
                status, payload = _request(
                    self.base,
                    "/api/models/browse/rmdir",
                    method="DELETE",
                    payload={"path": protected},
                )
                self.assertIn(status, {403, 400, 404}, payload)

    def test_upload_into_custom_subfolder(self):
        status, created = _request(
            self.base,
            "/api/models/browse/mkdir",
            method="POST",
            payload={"parent_path": str(self.models_dir), "name": "upload_here"},
        )
        self.assertIn(status, {200, 409}, created)
        target = self.models_dir / "upload_here"
        payload = valid_gguf(b"CUSTOM-SUB-ONE" + b"A" * 20 + b"CUSTOM-SUB-TWO" + b"B" * 20)
        mid = len(payload) // 2
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "custom-sub-model.gguf",
                "size_bytes": len(payload),
                "target_folder": str(target),
            },
        )
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        status, chunk1 = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=0",
            method="PUT",
            data=payload[:mid],
        )
        self.assertEqual(status, 200, chunk1)
        status, chunk2 = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset={mid}",
            method="PUT",
            data=payload[mid:],
        )
        self.assertEqual(status, 200, chunk2)
        status, completed = _request(
            self.base,
            f"/api/models/uploads/{uid}/complete",
            method="POST",
        )
        self.assertEqual(status, 200, completed)
        self.assertTrue((target / "custom-sub-model.gguf").is_file())
        status, library = _request(self.base, "/api/models")
        self.assertEqual(status, 200)
        names = [item["filename"] for item in library["models"]]
        self.assertIn("custom-sub-model.gguf", names)
        model = next(item for item in library["models"] if item["filename"] == "custom-sub-model.gguf")
        status, deleted = _request(self.base, f"/api/models/{model['id']}", method="DELETE")
        self.assertEqual(status, 200, deleted)


if __name__ == "__main__":
    unittest.main()
