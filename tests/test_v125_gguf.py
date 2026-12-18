"""v1.2.5 GGUF magic-header validation on chunk 0 and complete."""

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
from ggufutil import valid_gguf  # noqa: E402

from backend import __version__  # noqa: E402
from backend.models.uploader import (  # noqa: E402
    INVALID_GGUF_MESSAGE,
    inspect_gguf_header,
)

INVALID = "Invalid GGUF file: header does not match GGUF format."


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


class GgufHeaderUnitTests(unittest.TestCase):
    def test_accepts_versions_1_2_3(self):
        for version in (1, 2, 3):
            inspect_gguf_header(valid_gguf(b"body", version=version), require_full_header=True)

    def test_rejects_wrong_magic_and_version(self):
        with self.assertRaises(Exception) as ctx:
            inspect_gguf_header(b"hello world", require_full_header=False)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.detail, INVALID)
        with self.assertRaises(Exception) as ctx:
            inspect_gguf_header(b"GGUF" + (99).to_bytes(4, "little") + bytes(16), require_full_header=True)
        self.assertEqual(ctx.exception.detail, INVALID)
        with self.assertRaises(Exception) as ctx:
            inspect_gguf_header(valid_gguf()[:16], require_full_header=True)
        self.assertEqual(ctx.exception.detail, INVALID)
        self.assertEqual(INVALID_GGUF_MESSAGE, INVALID)


class GgufUploadValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls.tmpdir.name)
        cls.data_dir = root / "data"
        cls.models_dir = root / "models"
        cls.models_dir.mkdir(parents=True)
        env = os.environ.copy()
        env["LLM_DASH_DATA_DIR"] = str(cls.data_dir)
        cls.port = 8772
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

    def _init(self, filename: str, size: int):
        status, init = _request(
            self.base,
            "/api/models/uploads/init",
            method="POST",
            payload={
                "filename": filename,
                "size_bytes": size,
                "target_folder": str(self.models_dir.resolve()),
            },
        )
        return status, init

    def _part_path(self, upload_id: str) -> Path:
        return self.models_dir / ".llm-dash-uploads" / f"{upload_id}.part"

    def test_init_rejects_undersized_file(self):
        status, payload = self._init("tiny.gguf", 11)
        self.assertEqual(status, 400, payload)
        self.assertEqual(payload.get("detail"), INVALID)

    def test_chunk_zero_rejects_renamed_non_gguf(self):
        payload = b"hello world" + b"\x00" * 20
        status, init = self._init("fake.gguf", len(payload))
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        part = self._part_path(uid)
        status, body = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=0",
            method="PUT",
            data=payload,
        )
        self.assertEqual(status, 400, body)
        self.assertEqual(body.get("detail"), INVALID)
        self.assertFalse(part.exists())
        status, again = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=0",
            method="PUT",
            data=payload,
        )
        self.assertEqual(status, 404, again)

    def test_complete_rejects_invalid_header(self):
        # Later bytes first, including an impossible tensor count in the header tail.
        total = valid_gguf(b"X" * 40)
        tail = (10_000_001).to_bytes(8, "little") + (0).to_bytes(8, "little") + b"X" * 40
        head = b"GGUF" + (3).to_bytes(4, "little")
        payload = head + tail
        self.assertEqual(len(payload), len(total))
        status, init = self._init("bad-complete.gguf", len(payload))
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        part = self._part_path(uid)
        status, chunk = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=8",
            method="PUT",
            data=tail,
        )
        self.assertEqual(status, 200, chunk)
        status, chunk = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=0",
            method="PUT",
            data=head,
        )
        self.assertEqual(status, 200, chunk)
        status, completed = _request(self.base, f"/api/models/uploads/{uid}/complete", method="POST")
        self.assertEqual(status, 400, completed)
        self.assertEqual(completed.get("detail"), INVALID)
        self.assertFalse(part.exists())
        self.assertFalse((self.models_dir / "bad-complete.gguf").exists())

    def test_valid_tiny_header_is_accepted(self):
        payload = valid_gguf(b"TINY-BODY")
        status, init = self._init("tiny-valid.gguf", len(payload))
        self.assertEqual(status, 200, init)
        uid = init["upload_id"]
        status, chunk = _request(
            self.base,
            f"/api/models/uploads/{uid}/chunk?offset=0",
            method="PUT",
            data=payload,
        )
        self.assertEqual(status, 200, chunk)
        status, completed = _request(self.base, f"/api/models/uploads/{uid}/complete", method="POST")
        self.assertEqual(status, 200, completed)
        final = self.models_dir / "tiny-valid.gguf"
        self.assertTrue(final.is_file())
        self.assertEqual(final.read_bytes(), payload)
        model_id = completed["model"]["id"]
        status, deleted = _request(self.base, f"/api/models/{model_id}", method="DELETE")
        self.assertEqual(status, 200, deleted)
        self.assertFalse(final.exists())


if __name__ == "__main__":
    unittest.main()
