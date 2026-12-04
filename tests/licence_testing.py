"""Test support for licensing. Uses a THROWAWAY Ed25519 key pair made at import time, never the real key.

The product has no switch for picking a tier, so tests that need Pro do what a customer would do:
put a validly signed licence key in the data directory. Because the real public key is embedded in
the app, tests swap it for the throwaway one *inside the test process* (``grant_pro``) or inside a
tiny launcher script for server subprocesses (``tests/licensed_server.py``). Nothing in ``backend/``
reads a test key from the environment.
"""

from __future__ import annotations

import struct
import sys
import time
import uuid
from pathlib import Path
from unittest import mock

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.licensing import keys  # noqa: E402

TEST_PRIVATE = Ed25519PrivateKey.generate()
TEST_PUBLIC_HEX = TEST_PRIVATE.public_key().public_bytes(
    serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
TEST_MACHINE_ID = "anvil-test-machine-0001"
TEST_HWID = keys.machine_code_from_id(TEST_MACHINE_ID)
LAUNCHER = Path(__file__).resolve().parent / "licensed_server.py"


def issue(hwid: str = TEST_HWID, *, tier_id: int = 1, expires: int = 0, issued: int | None = None,
          flags: int = 0, licence_id: str | None = None, private=None) -> str:
    """Independent re-implementation of the generator's issue() (so tests don't just mirror verify)."""
    payload = struct.pack(
        ">4sBB16sII10sH", b"ANV1", 1, tier_id, uuid.UUID(licence_id or str(uuid.uuid4())).bytes,
        int(time.time()) if issued is None else issued, expires, keys.hwid_bytes(hwid), flags,
    )
    data = payload + (private or TEST_PRIVATE).sign(payload)
    s = keys.b32encode(data)
    return "ANVIL-" + "-".join(s[i:i + 6] for i in range(0, len(s), 6))


def grant_pro(testcase, **issue_kwargs) -> str:
    """In-process: trust the throwaway key + fake machine id, then activate a Pro key into config.DATA_DIR."""
    from backend.licensing import store

    for patcher in (
        mock.patch.object(keys, "PUBLIC_KEYS_HEX", (TEST_PUBLIC_HEX,)),
        mock.patch.object(keys, "platform_machine_id", lambda: TEST_MACHINE_ID),
    ):
        patcher.start()
        testcase.addCleanup(patcher.stop)
    key = issue(**issue_kwargs)
    store.activate_key(key)
    return key


def install_pro(data_dir: Path, env: dict, **issue_kwargs) -> None:
    """Subprocess servers: write a Pro key into data_dir and point the launcher at the test key."""
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "licence.key").write_text(issue(**issue_kwargs) + "\n", encoding="utf-8")
    env["ANVIL_TEST_PUBKEY"] = TEST_PUBLIC_HEX
    env["ANVIL_TEST_MACHINE_ID"] = TEST_MACHINE_ID


def server_cmd(port: int, log_level: str = "warning") -> list[str]:
    return [sys.executable, str(LAUNCHER), "--host", "127.0.0.1", "--port", str(port), "--log-level", log_level]
