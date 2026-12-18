"""Anvil-LLM v1.5.5: auto-install git/cmake/build-essential when building whisper.cpp."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest import mock

from backend.engines import addons, registry

ROOT = Path(__file__).resolve().parents[1]


def _run(coro):
    return asyncio.run(coro)


def test_version_154i():
    from backend import __version__
    from backend.updater import anvil

    assert __version__ == f"{__version__}"
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    index = (ROOT / "frontend/index.html").read_text()
    assert f'id="version-pill">v{__version__}' in index
    assert f'id="dashboard-version">v{__version__}' in index
    assert f'id="footer-version">Anvil-LLM v{__version__}' in index
    assert f"Anvil-LLM v{__version__}" in (ROOT / "frontend/licenses.html").read_text()
    assert f'"v{__version__}"' in (ROOT / "frontend/js/app.js").read_text()
    assert f'href="/css/styles.css?v={__version__}"' in index
    assert f'<script type="module" src="/js/app.js?v={__version__}">' in index
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## v1.5.5" in changelog
    assert changelog.index("## v1.5.5\n") < changelog.index("## v1.5.4h\n")
    assert changelog.index("## v1.5.4h\n") < changelog.index("## v1.5.4g\n")
    assert "build-essential" in changelog
    assert "sudo -n apt-get" in changelog
    readme = (ROOT / "README.md").read_text()
    assert '"version":' in readme
    assert "Anvil-LLM" in readme
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4h")
    assert anvil.parse_version("1.5.5") > anvil.parse_version("1.5.4g")


def _which_factory(*present: str):
    def _which(name):
        return f"/usr/bin/{name}" if name in present else None

    return _which


def test_apt_commands_use_sudo_n_when_not_root():
    with mock.patch.object(addons.shutil, "which", _which_factory("apt-get", "sudo")), \
         mock.patch.object(addons.os, "geteuid", return_value=1000):
        commands = addons._apt_build_tool_commands()
    assert commands == [
        ["sudo", "-n", "apt-get", "update"],
        ["sudo", "-n", "apt-get", "install", "-y", "git", "cmake", "build-essential"],
    ]


def test_apt_commands_use_apt_get_directly_as_root():
    with mock.patch.object(addons.shutil, "which", _which_factory("apt-get")), \
         mock.patch.object(addons.os, "geteuid", return_value=0):
        commands = addons._apt_build_tool_commands()
    assert commands == [
        ["apt-get", "update"],
        ["apt-get", "install", "-y", "git", "cmake", "build-essential"],
    ]


def test_apt_commands_unavailable_without_sudo_or_apt():
    with mock.patch.object(addons.shutil, "which", _which_factory("apt-get")), \
         mock.patch.object(addons.os, "geteuid", return_value=1000):
        assert addons._apt_build_tool_commands() is None
    with mock.patch.object(addons.shutil, "which", _which_factory("sudo")), \
         mock.patch.object(addons.os, "geteuid", return_value=1000):
        assert addons._apt_build_tool_commands() is None


def test_try_install_build_tools_attempts_apt_when_cmake_missing():
    seen = []

    async def fake_proc(argv, **kwargs):
        seen.append(list(argv))
        assert kwargs.get("env", {}).get("DEBIAN_FRONTEND") == "noninteractive"
        return ""

    calls = {"n": 0}

    def fake_missing():
        calls["n"] += 1
        return ["cmake"] if calls["n"] == 1 else []

    with mock.patch.object(addons, "missing_build_tools", fake_missing), \
         mock.patch.object(addons, "_proc", fake_proc), \
         mock.patch.object(addons.shutil, "which", _which_factory("apt-get", "sudo")), \
         mock.patch.object(addons.os, "geteuid", return_value=1000):
        ok = _run(addons.try_install_build_tools())
    assert ok is True
    assert seen == [
        ["sudo", "-n", "apt-get", "update"],
        ["sudo", "-n", "apt-get", "install", "-y", "git", "cmake", "build-essential"],
    ]


def test_try_install_build_tools_as_root_uses_apt_get_directly():
    seen = []

    async def fake_proc(argv, **kwargs):
        seen.append(list(argv))
        return ""

    calls = {"n": 0}

    def fake_missing():
        calls["n"] += 1
        return ["cmake"] if calls["n"] == 1 else []

    with mock.patch.object(addons, "missing_build_tools", fake_missing), \
         mock.patch.object(addons, "_proc", fake_proc), \
         mock.patch.object(addons.shutil, "which", _which_factory("apt-get")), \
         mock.patch.object(addons.os, "geteuid", return_value=0):
        ok = _run(addons.try_install_build_tools())
    assert ok is True
    assert seen == [
        ["apt-get", "update"],
        ["apt-get", "install", "-y", "git", "cmake", "build-essential"],
    ]


def test_try_install_build_tools_returns_false_when_apt_fails():
    async def fake_proc(argv, **kwargs):
        raise RuntimeError("sudo failed (exit 1): a password is required")

    with mock.patch.object(addons, "missing_build_tools", return_value=["cmake"]), \
         mock.patch.object(addons, "_proc", fake_proc), \
         mock.patch.object(addons.shutil, "which", _which_factory("apt-get", "sudo")), \
         mock.patch.object(addons.os, "geteuid", return_value=1000):
        ok = _run(addons.try_install_build_tools())
    assert ok is False


def test_ensure_build_tools_sets_progress_and_succeeds_after_install():
    registry._install_state["stt"] = {}
    calls = {"n": 0}

    def fake_missing():
        calls["n"] += 1
        return ["cmake"] if calls["n"] <= 2 else []

    seen = []

    async def fake_proc(argv, **kwargs):
        seen.append(list(argv))
        return ""

    try:
        with mock.patch.object(addons, "missing_build_tools", fake_missing), \
             mock.patch.object(addons, "_proc", fake_proc), \
             mock.patch.object(addons.shutil, "which", _which_factory("apt-get", "sudo")), \
             mock.patch.object(addons.os, "geteuid", return_value=1000):
            _run(addons.ensure_build_tools("stt"))
        assert "Installing build tools (cmake, build-essential)" in registry._install_state["stt"]["message"]
        assert seen == [
            ["sudo", "-n", "apt-get", "update"],
            ["sudo", "-n", "apt-get", "install", "-y", "git", "cmake", "build-essential"],
        ]
    finally:
        registry._install_state.pop("stt", None)


def test_ensure_build_tools_falls_back_when_auto_install_fails():
    registry._install_state["stt"] = {}
    try:
        with mock.patch.object(addons, "missing_build_tools", return_value=["cmake"]), \
             mock.patch.object(addons, "try_install_build_tools", return_value=False):
            try:
                _run(addons.ensure_build_tools("stt"))
            except RuntimeError as exc:
                msg = str(exc)
            else:
                raise AssertionError("expected RuntimeError")
        assert "cmake" in msg
        assert "sudo apt install -y git cmake build-essential" in msg
        assert "Install & Configure again" in msg
        assert "Installing build tools (cmake, build-essential)" in registry._install_state["stt"]["message"]
    finally:
        registry._install_state.pop("stt", None)


def test_run_install_configure_attempts_auto_install_then_falls_back():
    seen = []

    async def fake_proc(argv, **kwargs):
        seen.append(list(argv))
        if "install" in argv:
            raise RuntimeError("sudo failed (exit 1): a password is required")
        return ""

    try:
        with mock.patch.object(addons, "missing_build_tools", return_value=["cmake"]), \
             mock.patch.object(addons, "_proc", fake_proc), \
             mock.patch.object(addons.shutil, "which", _which_factory("apt-get", "sudo")), \
             mock.patch.object(addons.os, "geteuid", return_value=1000), \
             mock.patch.object(registry, "find_binary", return_value=None):
            _run(addons.run_install_configure("stt"))
        state = registry._install_state["stt"]
        assert state["state"] == "error"
        assert "cmake" in state["message"]
        assert "sudo apt install -y git cmake build-essential" in state["message"]
        assert seen == [
            ["sudo", "-n", "apt-get", "update"],
            ["sudo", "-n", "apt-get", "install", "-y", "git", "cmake", "build-essential"],
        ]
    finally:
        registry._install_state.pop("stt", None)
