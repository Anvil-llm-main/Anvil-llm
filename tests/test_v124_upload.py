"""v1.2.4 parallel out-of-order chunk uploads and cancel cleanup."""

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
        with urllib.request.urlopen(req, timeout=30) as resp:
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


class ParallelUploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8771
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

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()
        cls.tmpdir.cleanup()

    def test_health_version(self):
        self.assertEqual(self.health.get("version"), f"{__version__}")

    def test_init_advertises_large_chunks_and_concurrency(self):
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "announce.gguf",
                "size_bytes": 64,
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 200, init)
        self.assertGreaterEqual(init["chunk_size"], 16 * 1024 * 1024)
        self.assertGreaterEqual(init["concurrency"], 3)
        _request(self.base, f"/api/models/uploads/{init['upload_id']}", method="DELETE")

    def test_out_of_order_parallel_chunks_complete(self):
        payload = valid_gguf((b"HEAD-CHUNK-AAAA" + b"A" * 40) + (b"MIDD-CHUNK-BBBB" + b"B" * 40) + (b"TAIL-CHUNK-CCCC" + b"C" * 40))
        one, two = len(payload) // 3, (2 * len(payload)) // 3
        parts = [payload[0:one], payload[one:two], payload[two:]]
        offsets = [0, one, two]
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "parallel-out-of-order.gguf",
                "size_bytes": len(payload),
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        # Send last, then first, then middle — out of order on purpose.
        for index in (2, 0, 1):
            status, chunk = _request(
                self.base,
                f"/api/models/uploads/{uid}/chunk?offset={offsets[index]}",
                method="PUT",
                data=parts[index],
            )
            self.assertEqual(status, 200, chunk)
        status, completed = _request(self.base, f"/api/models/uploads/{uid}/complete", method="POST")
        self.assertEqual(status, 200, completed)
        final = self.models_dir / "parallel-out-of-order.gguf"
        self.assertTrue(final.is_file())
        self.assertEqual(final.read_bytes(), payload)
        model_id = completed["model"]["id"]
        status, deleted = _request(self.base, f"/api/models/{model_id}", method="DELETE")
        self.assertEqual(status, 200, deleted)

    def test_incomplete_ranges_rejected(self):
        payload = valid_gguf(b"ONLY-THE-FIRST-HALF" + b"X" * 40 + b"MISSING-SECOND-HALF" + b"Y" * 40)
        mid = len(payload) // 2
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "incomplete.gguf",
                "size_bytes": len(payload),
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        status, chunk = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=0",
            method="PUT",
            data=payload[:mid],
        )
        self.assertEqual(status, 200, chunk)
        status, completed = _request(self.base, f"/api/models/uploads/{uid}/complete", method="POST")
        self.assertEqual(status, 400, completed)
        self.assertIn("incomplete", str(completed.get("detail", "")).lower())
        _request(self.base, f"/api/models/uploads/{uid}", method="DELETE")
        self.assertFalse((self.models_dir / "incomplete.gguf").exists())

    def test_cancel_cleans_part_file(self):
        payload = valid_gguf(b"CANCEL-PARALLEL-ONE" + b"X" * 32 + b"CANCEL-PARALLEL-TWO" + b"Y" * 32)
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": "cancel-parallel.gguf",
                "size_bytes": len(payload),
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        status, chunk = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset={len(payload)//2}",
            method="PUT",
            data=payload[len(payload) // 2 :],
        )
        self.assertEqual(status, 200, chunk)
        part = self.models_dir / ".llm-dash-uploads" / f"{uid}.part"
        self.assertTrue(part.is_file())
        status, cancelled = _request(self.base, f"/api/models/uploads/{uid}", method="DELETE")
        self.assertEqual(status, 200, cancelled)
        self.assertFalse(part.exists())
        self.assertFalse((self.models_dir / "cancel-parallel.gguf").exists())


if __name__ == "__main__":
    unittest.main()
