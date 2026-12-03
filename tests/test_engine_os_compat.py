"""Reject Ubuntu/glibc-incompatible engine builds and fall back to older releases."""

from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import sys
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engines import registry  # noqa: E402
from backend.updater.platform import (  # noqa: E402
    asset_matches,
    asset_os_version_compatible,
    asset_ubuntu_version,
    pick_release_asset,
    ubuntu_version_from_os_release,
)


UBUNTU_24_OS_RELEASE = """PRETTY_NAME="Ubuntu 24.04.5 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
VERSION="24.04.5 LTS (Noble Numbat)"
ID=ubuntu
ID_LIKE=debian
"""

ASSET_26 = "sd-master-5fdf590-bin-Linux-Ubuntu-26.04-x86_64.zip"
ASSET_26_VULKAN = "sd-master-5fdf590-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip"
ASSET_24_ROCM = "sd-master-5fdf590-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip"
ASSET_24 = "sd-master-3be2378-bin-Linux-Ubuntu-24.04-x86_64.zip"
ASSET_22 = "sd-master-abc-bin-Linux-Ubuntu-22.04-x86_64.zip"


def test_ubuntu_version_from_os_release():
    assert ubuntu_version_from_os_release(UBUNTU_24_OS_RELEASE) == (24, 4)
    assert ubuntu_version_from_os_release('ID=debian\nVERSION_ID="13"\n') is None
    assert ubuntu_version_from_os_release('ID=linuxmint\nID_LIKE=ubuntu\nVERSION_ID="22"\n') is None


def test_asset_ubuntu_version_parse():
    assert asset_ubuntu_version(ASSET_26) == (26, 4)
    assert asset_ubuntu_version(ASSET_24) == (24, 4)
    assert asset_ubuntu_version(ASSET_22) == (22, 4)
    assert asset_ubuntu_version("llama-b12774-bin-ubuntu-x64.tar.gz") is None
    assert asset_ubuntu_version(ASSET_24_ROCM) == (24, 4)


def test_ubuntu_26_rejected_on_simulated_ubuntu_24_while_24_and_22_accepted():
    host = dict(host_ubuntu=(24, 4))
    assert asset_os_version_compatible(ASSET_26, **host) is False
    assert asset_os_version_compatible(ASSET_24, **host) is True
    assert asset_os_version_compatible(ASSET_22, **host) is True

    common = dict(os_name="linux", arch="x86_64", backend="cpu", host_ubuntu=(24, 4))
    assert asset_matches(ASSET_26, **common) is False
    assert asset_matches(ASSET_24, **common) is True
    assert asset_matches(ASSET_22, **common) is True
    # Accelerator / ROCm builds stay rejected on a CPU host even when the Ubuntu version fits.
    assert asset_matches(ASSET_24_ROCM, **common) is False
    assert asset_matches(ASSET_26_VULKAN, **common) is False


def test_glibc_2_39_rejects_ubuntu_26_but_accepts_24_and_22():
    assert asset_os_version_compatible(ASSET_26, host_glibc=(2, 39)) is False
    assert asset_os_version_compatible(ASSET_24, host_glibc=(2, 39)) is True
    assert asset_os_version_compatible(ASSET_22, host_glibc=(2, 39)) is True


def test_pick_release_asset_skips_ubuntu_26_on_24_host():
    assets = [
        {"name": ASSET_26},
        {"name": ASSET_26_VULKAN},
        {"name": ASSET_24_ROCM},
        {"name": ASSET_24},
        {"name": ASSET_22},
    ]
    picked = pick_release_asset(assets, os_name="linux", arch="x86_64", backend="cpu", host_ubuntu=(24, 4))
    assert picked is not None
    assert picked["name"] == ASSET_24

    without_24 = [item for item in assets if item["name"] != ASSET_24]
    picked = pick_release_asset(without_24, os_name="linux", arch="x86_64", backend="cpu", host_ubuntu=(24, 4))
    assert picked is not None
    assert picked["name"] == ASSET_22


def test_fallback_to_releases_list_picks_newest_compatible_when_latest_is_ubuntu_26_only():
    latest = {
        "tag_name": "master-1187-5fdf590",
        "assets": [
            {"name": ASSET_26},
            {"name": ASSET_26_VULKAN},
            {"name": ASSET_24_ROCM},
        ],
    }
    still_new = {
        "tag_name": "master-1044-f8ea2e1",
        "assets": [{"name": "sd-master-f8ea2e1-bin-Linux-Ubuntu-26.04-x86_64.zip"}],
    }
    compatible = {
        "tag_name": "master-1043-3be2378",
        "assets": [{"name": ASSET_24, "browser_download_url": "https://example.test/sd.zip"}],
    }
    older = {
        "tag_name": "master-1039-290148d",
        "assets": [{"name": "sd-master-290148d-bin-Linux-Ubuntu-24.04-x86_64.zip"}],
    }

    release, asset = registry.pick_compatible_release(
        [latest], "image", "cpu", os_name="linux", arch="x86_64", host_ubuntu=(24, 4)
    )
    assert release is None
    assert asset is None

    # Newest-first listing as returned by GET /releases?per_page=30
    listing = [latest, still_new, compatible, older]
    release, asset = registry.pick_compatible_release(
        listing, "image", "cpu", os_name="linux", arch="x86_64", host_ubuntu=(24, 4)
    )
    assert release is not None
    assert asset is not None
    assert release["tag_name"] == "master-1043-3be2378"
    assert asset["name"] == ASSET_24


def test_smoke_check_rejects_glibc_not_found(tmp_path: Path):
    binary = tmp_path / "sd-cli"
    binary.write_text(
        "#!/bin/sh\n"
        "echo \"/lib/x86_64-linux-gnu/libm.so.6: version 'GLIBC_2.43' not found "
        '(required by ./libstable-diffusion.so)" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(ValueError, match="GLIBC_2.43"):
        registry.smoke_check_extracted_binary("image", tmp_path)


def test_smoke_check_accepts_working_helper(tmp_path: Path):
    binary = tmp_path / "sd-cli"
    binary.write_text("#!/bin/sh\necho 'stable-diffusion.cpp version test'\nexit 0\n", encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    found = registry.smoke_check_extracted_binary("image", tmp_path)
    assert found == binary


class _FakeGitHub:
    def __init__(self):
        self.routes: dict[str, tuple[int, bytes, str]] = {}
        self.requests: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                outer.requests.append(self.path)
                status, body, ctype = outer.routes.get(path, (404, b'{"message":"Not Found"}', "application/json"))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = __import__("threading").Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def json(self, path: str, payload, status: int = 200) -> None:
        self.routes[path] = (status, json.dumps(payload).encode(), "application/json")

    def raw(self, path: str, body: bytes, ctype: str = "application/octet-stream") -> None:
        self.routes[path] = (200, body, ctype)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _sd_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as handle:
        handle.writestr("sd-cli", "#!/bin/sh\necho sd-cli ok\nexit 0\n")
    return buf.getvalue()


def test_install_falls_back_to_releases_per_page_30_when_latest_is_ubuntu_26_only(tmp_path: Path):
    gh = _FakeGitHub()
    engines = tmp_path / "engines"
    try:
        gh.raw("/dl/sd-linux.zip", _sd_zip(), "application/zip")
        gh.json(
            "/repos/leejet/stable-diffusion.cpp/releases/latest",
            {
                "tag_name": "master-1187-5fdf590",
                "assets": [
                    {"name": ASSET_26, "browser_download_url": f"{gh.base}/dl/wrong.zip"},
                    {"name": ASSET_26_VULKAN, "browser_download_url": f"{gh.base}/dl/wrong.zip"},
                    {"name": ASSET_24_ROCM, "browser_download_url": f"{gh.base}/dl/wrong.zip"},
                ],
            },
        )
        gh.json(
            "/repos/leejet/stable-diffusion.cpp/releases",
            [
                {
                    "tag_name": "master-1187-5fdf590",
                    "assets": [
                        {"name": ASSET_26, "browser_download_url": f"{gh.base}/dl/wrong.zip"},
                        {"name": ASSET_24_ROCM, "browser_download_url": f"{gh.base}/dl/wrong.zip"},
                    ],
                },
                {
                    "tag_name": "master-1044-f8ea2e1",
                    "assets": [
                        {"name": "sd-master-f8ea2e1-bin-Linux-Ubuntu-26.04-x86_64.zip", "browser_download_url": f"{gh.base}/dl/wrong.zip"}
                    ],
                },
                {
                    "tag_name": "master-1043-3be2378",
                    "assets": [{"name": ASSET_24, "browser_download_url": f"{gh.base}/dl/sd-linux.zip"}],
                },
                {
                    "tag_name": "master-1039-290148d",
                    "assets": [
                        {"name": "sd-master-290148d-bin-Linux-Ubuntu-24.04-x86_64.zip", "browser_download_url": f"{gh.base}/dl/older.zip"}
                    ],
                },
            ],
        )

        async def scenario():
            env = {"LLM_DASH_GITHUB_API": gh.base, "LLM_DASH_ENGINES_DIR": str(engines)}
            orig_pick = registry.pick_engine_asset

            def _pick(assets, engine, backend="cpu", **kwargs):
                kwargs["os_name"] = "linux"
                kwargs["arch"] = "x86_64"
                kwargs["host_ubuntu"] = (24, 4)
                kwargs["host_glibc"] = (2, 39)
                kwargs["check_os_version"] = True
                return orig_pick(assets, engine, backend, **kwargs)

            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "backend.engines.registry.pick_engine_asset", side_effect=_pick
            ):
                registry.start_install("image", "binary")
                await registry.wait_install("image")
                return registry.engine_status("image")

        status = asyncio.run(scenario())
        assert status["install"]["state"] == "done", status["install"]
        assert "sd-master-3be2378-bin-Linux-Ubuntu-24.04-x86_64.zip" in (status["install"].get("message") or "")
        assert "master-1043-3be2378" in (status["install"].get("message") or "")
        assert status["installed"]
        assert status["binary"] and status["binary"].endswith("/sd-cli")
        assert any("/releases/latest" in item for item in gh.requests)
        assert any(item.split("?", 1)[0].endswith("/releases") and "per_page=30" in item for item in gh.requests)
        # Must not have downloaded the 26.04 / rocm assets.
        assert not any(item.endswith("/dl/wrong.zip") or item.endswith("/dl/older.zip") for item in gh.requests)
        assert any(item.endswith("/dl/sd-linux.zip") for item in gh.requests)
    finally:
        gh.close()
        registry._install_state.pop("image", None)
        registry._install_tasks.pop("image", None)
