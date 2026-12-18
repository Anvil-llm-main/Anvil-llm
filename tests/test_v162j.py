"""v1.6.2j: llama.cpp updater installs the matching CUDA runtime (cudart), picks a CUDA build the
driver supports, and the Telemetry temperature line / plugin publish_temps hook."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

import backend
from backend.telemetry import collector
from backend.updater import core
from backend.updater import platform as plat
from backend import __version__

ROOT = Path(__file__).resolve().parents[1]
_ASSET_FILE = Path("/workspace/llamacudart/b13335.json")
ASSETS = (
    [{"name": a["name"], "size": 1, "browser_download_url": a["browser_download_url"]} for a in json.loads(_ASSET_FILE.read_text())["assets"]]
    if _ASSET_FILE.is_file() else []
)


def _need_assets():
    if not ASSETS:
        pytest.skip("llama.cpp CUDA asset list is not in this checkout")


def pick(os_name, backend, driver=None, arch="x86_64"):
    _need_assets()
    a = plat.pick_release_asset(ASSETS, os_name=os_name, arch=arch, backend=backend,
                                host_ubuntu=(24, 4), host_glibc=(2, 39), driver_cuda=driver)
    return a["name"] if a else None


def test_version_162j():
    assert backend.__version__.startswith(f"{__version__}")
    assert f'version = "{__version__}' in (ROOT / "pyproject.toml").read_text()
    assert "## v1.6.2j" in (ROOT / "CHANGELOG.md").read_text()
    html = (ROOT / "frontend" / "index.html").read_text()
    assert f"app.js?v={__version__}" in html and 'id="telemetry-temps"' in html


def test_cuda_choice_by_driver_version():
    assert pick("linux", "cuda", (13, 0)) == "llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert pick("linux", "cuda", (13, 5)) == "llama-b13335-bin-ubuntu-cuda-13.5-x64.tar.gz"
    assert pick("linux", "cuda", (12, 8)) == "llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert pick("linux", "cuda", (12, 2)) == "llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert pick("linux", "cuda", None) == "llama-b13335-bin-ubuntu-cuda-13.5-x64.tar.gz"  # unchanged fallback
    assert pick("linux", "cuda", (11, 8)) == "llama-b13335-bin-ubuntu-cuda-12.8-x64.tar.gz"  # nothing fits: lowest


def test_cudart_never_picked_and_other_backends_unchanged():
    assert "cudart" not in pick("linux", "cuda", (13, 0))
    assert pick("linux", "cpu") == "llama-b13335-bin-ubuntu-x64.tar.gz"
    assert pick("linux", "vulkan") == "llama-b13335-bin-ubuntu-vulkan-x64.tar.gz"


def test_windows_cuda_and_cudart_pairing():
    win = pick("windows", "cuda", (13, 0))
    assert win == "llama-b13335-bin-win-cuda-12.4-x64.zip"
    rt = core.pick_cudart_asset(ASSETS, os_name="windows", arch="x86_64", cuda_version=(12, 4))
    assert rt["name"] == "cudart-llama-bin-win-cuda-12.4-x64.zip"
    rt = core.pick_cudart_asset(ASSETS, os_name="windows", arch="x86_64", cuda_version=(13, 5))
    assert rt["name"] == "cudart-llama-bin-win-cuda-13.5-x64.zip"


def test_linux_cudart_pairing():
    _need_assets()
    for ver in ((12, 8), (13, 5)):
        rt = core.pick_cudart_asset(ASSETS, os_name="linux", arch="x86_64", cuda_version=ver)
        assert rt["name"] == f"cudart-llama-b13335-bin-ubuntu-cuda-{ver[0]}.{ver[1]}-x64.tar.gz"
    assert core.pick_cudart_asset(ASSETS, os_name="linux", arch="arm64", cuda_version=(12, 8)) is None


def _tar(path, folder, files):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{folder}/{name}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_runtime_extract_and_repair_detection(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_DASH_LLAMA_CORE_DIR", str(tmp_path / "llama-core"))
    bindir = tmp_path / "llama-core" / "current" / "llama-b13335"
    bindir.mkdir(parents=True)
    (bindir / "llama-server").write_text("#!/bin/sh\n")
    (bindir / "libggml-cuda.so").write_bytes(b"x")
    assert core.cuda_repair_needed()
    arc = tmp_path / "cudart.tar.gz"
    _tar(arc, "cudart-llama-b13335-bin-ubuntu-cuda-12.8-x64", {"libcudart.so.12": b"a", "libcublas.so.12": b"b"})
    assert core._extract_runtime(arc, bindir) == 2
    assert (bindir / "libcudart.so.12").read_bytes() == b"a"
    assert not core.cuda_repair_needed()
    z = tmp_path / "cudart.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("cudart-llama-bin-win-cuda-12.4-x64/cudart64_12.dll", b"d")
    assert core._extract_runtime(z, bindir) == 1 and (bindir / "cudart64_12.dll").exists()


def test_cpu_install_needs_no_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_DASH_LLAMA_CORE_DIR", str(tmp_path / "llama-core"))
    bindir = tmp_path / "llama-core" / "current" / "llama-b13335"
    bindir.mkdir(parents=True)
    (bindir / "llama-server").write_text("#!/bin/sh\n")
    assert not core.cuda_repair_needed()


def test_plugin_temps_appended_deduped_and_expire(monkeypatch):
    collector._plugin_temps.clear()
    gpus = [{"index": 0, "temperature_c": 35}, {"index": 1, "temperature_c": 39}]
    monkeypatch.setattr(collector, "read_cpu_temps", lambda: [])
    collector.publish_plugin_temps("ipmi_fan_control", [
        {"label": "CPU1", "temp_c": 48}, {"label": "CPU2", "temp_c": 50},
        {"label": "Inlet", "temp_c": 22, "warn_c": 35, "crit_c": 42}, {"label": "GPU0", "temp_c": 99}])
    temps = collector.collect_temps(gpus)
    assert [t["label"] for t in temps] == ["GPU0", "GPU1", "CPU1", "CPU2", "Inlet"]
    assert temps[0]["temp_c"] == 35 and temps[0]["crit_c"] == 80.0
    assert temps[-1]["warn_c"] == 35
    monkeypatch.setattr(collector.time, "time", lambda: 10**12)
    assert [t["label"] for t in collector.collect_temps(gpus)] == ["GPU0", "GPU1"]
    collector._plugin_temps.clear()
