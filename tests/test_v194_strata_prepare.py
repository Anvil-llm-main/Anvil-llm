"""v1.9.4: Strata Prepare model resolves the selected model and reports plan errors."""

import asyncio
import json
import sys
from pathlib import Path

from fastapi import HTTPException

from backend.runner import strata

SUPPORTED_IMPORT = {
    "schema_version": 1,
    "ok": True,
    "plan": {"metadata": {"architecture": "qwen35moe"}, "issues": [], "plain_issues": []},
}
SUPPORTED_LAUNCH = {
    "schema_version": 1,
    "ok": True,
    "plan": {"download": {"gb": 0}, "model": {"family": "ornith"}},
}
UNSUPPORTED_IMPORT = {
    "schema_version": 1,
    "ok": False,
    "plan": {
        "metadata": {"architecture": "qwen2"},
        "issues": ["model.gguf: unsupported_architecture", "unsupported_or_missing_architecture"],
        "plain_issues": ["model.gguf: this model type is not supported by the Strata engine"],
    },
}
UNSUPPORTED_LAUNCH = {
    "schema_version": 1,
    "ok": False,
    "error": {"code": 5, "message": "These files cannot be used as they are (this model type is not supported by the Strata engine)."},
}


def _fake_strata(tmp_path: Path, import_json: dict, launch_json: dict) -> Path:
    log = tmp_path / "calls.log"
    script = tmp_path / "strata"
    script.write_text(
        "#!/bin/sh\n"
        f"echo \"$@\" >> '{log}'\n"
        "if [ \"$1\" = models ]; then\n"
        f"  cat <<'EOF'\n{json.dumps(import_json)}\nEOF\n"
        "elif [ \"$1\" = launch ] && [ \"$2\" = --plan ]; then\n"
        f"  cat <<'EOF'\n{json.dumps(launch_json)}\nEOF\n"
        "fi\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _models(tmp_path: Path, monkeypatch) -> Path:
    models = tmp_path / "models"
    (models / "ornith-ai").mkdir(parents=True)
    (models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("backend.config.default_models_dir", lambda: models)
    monkeypatch.setattr("backend.config.get_folders", lambda: [{"path": str(models), "recursive": True}])
    monkeypatch.setattr(strata, "root", lambda: tmp_path / "strata-root")
    return models


def test_relative_model_path_resolves_against_models_folder(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    expected = (models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf").resolve()
    monkeypatch.chdir(tmp_path)
    assert strata.resolve_model_path("ornith-ai/Ornith-1.5-35B-Q4_K_M.gguf") == expected
    assert strata.resolve_model_path(str(expected)) == expected
    assert strata.prepared_dir("ornith-ai/Ornith-1.5-35B-Q4_K_M.gguf") == strata.prepared_dir(str(expected))
    assert strata.resolve_model_path("ornith-ai/missing.gguf") is None


def test_plan_model_accepts_relative_path_and_library_id(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    expected = (models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf").resolve()
    monkeypatch.chdir(tmp_path)
    binary = _fake_strata(tmp_path, SUPPORTED_IMPORT, SUPPORTED_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    monkeypatch.setattr(
        "backend.models.scanner.scan_all_models",
        lambda: [{"id": "abc123def456", "path": str(expected)}],
    )

    plan = asyncio.run(strata.plan_model("ornith-ai/Ornith-1.5-35B-Q4_K_M.gguf", {}))
    assert plan["ok"] is True
    assert plan["path"] == str(expected)
    assert "Qwen4" not in plan["note"]
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert f"models import {expected} --plan --output json" in calls
    assert f"--model-path {expected}" in calls

    by_id = asyncio.run(strata.plan_model("abc123def456", {}))
    assert by_id["ok"] is True and by_id["path"] == str(expected)

    missing = asyncio.run(strata.plan_model("ornith-ai/missing.gguf", {}))
    assert missing["ok"] is False and "does not exist" in missing["detail"]


def test_prepare_route_accepts_relative_path(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    expected = (models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf").resolve()
    monkeypatch.chdir(tmp_path)
    seen = {}

    async def fake_prepare(model, settings):
        seen["model"] = model

    monkeypatch.setattr(strata, "_prepare", fake_prepare)
    monkeypatch.setitem(strata._PREPARE, "state", "idle")

    async def run():
        await strata.prepare({"model": "ornith-ai/Ornith-1.5-35B-Q4_K_M.gguf"})
        await asyncio.sleep(0)

    asyncio.run(run())
    assert seen["model"] == str(expected)

    strata._PREPARE["state"] = "idle"

    try:
        asyncio.run(strata.prepare({"model": "ornith-ai/missing.gguf"}))
    except HTTPException as exc:
        assert exc.status_code == 400
    else:
        raise AssertionError("missing model should be refused")


def test_unsupported_model_reports_not_supported(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    (models / "small.gguf").write_bytes(b"GGUF")
    binary = _fake_strata(tmp_path, UNSUPPORTED_IMPORT, UNSUPPORTED_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    plan = asyncio.run(strata.plan_model("small.gguf", {}))
    assert plan["ok"] is False
    assert plan["unsupported"] is True
    assert plan["detail"].startswith("Model not supported by Strata")
    assert "qwen2" in plan["detail"]
    assert "not supported by the Strata engine" in plan["detail"]


def test_prepare_stops_when_plan_fails(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    (models / "small.gguf").write_bytes(b"GGUF")
    binary = _fake_strata(tmp_path, UNSUPPORTED_IMPORT, UNSUPPORTED_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    asyncio.run(strata._prepare("small.gguf", {}))
    assert strata._PREPARE["state"] == "error"
    assert "Model not supported by Strata" in strata._PREPARE["error"]
    assert not (tmp_path / "strata-root" / "prepared").exists()
    assert sys.platform


WARNING_IMPORT = {
    "schema_version": 1,
    "ok": False,
    "plan": {
        "metadata": {"architecture": "qwen4exp"},
        "issues": ["unrecognized_or_unsupported_model_variant"],
        "plain_issues": ["this is not a model size Strata knows"],
    },
}
WARNING_LAUNCH = {
    "schema_version": 1,
    "ok": False,
    "error": {"code": 5, "message": "These files cannot be used as they are (this is not a model size Strata knows)."},
}


def test_non_architecture_plan_problem_is_warning(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    (models / "qwen4.gguf").write_bytes(b"GGUF")
    binary = _fake_strata(tmp_path, WARNING_IMPORT, WARNING_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    plan = asyncio.run(strata.plan_model("qwen4.gguf", {}))
    assert plan["ok"] is True
    assert plan["unsupported"] is False
    assert "this is not a model size Strata knows" in plan["warning"]


def test_prepare_continues_after_plan_warning(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    (models / "qwen4.gguf").write_bytes(b"GGUF")
    binary = _fake_strata(tmp_path, WARNING_IMPORT, WARNING_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    monkeypatch.setattr(strata.install, "require_space", lambda *args, **kwargs: None)
    launches = []

    async def fake_run(cmd, job, **kwargs):
        launches.append(list(cmd))

    written = tmp_path / "strata-written.json"
    written.write_text(json.dumps({"exe": "/opt/strata", "args": []}), encoding="utf-8")
    monkeypatch.setattr(strata.install, "run_logged", fake_run)
    monkeypatch.setattr(strata, "_find_written_config", lambda *a, **k: written)
    asyncio.run(strata._prepare("qwen4.gguf", {}))
    assert strata._PREPARE["state"] == "done", strata._PREPARE
    assert any(cmd[1] == "launch" and "--model-path" in cmd for cmd in launches)
    assert (strata.prepared_dir(str(models / "qwen4.gguf")) / "run.json").is_file()


def _prepare_env(tmp_path, monkeypatch, models):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setattr(strata.install, "require_space", lambda *args, **kwargs: None)
    return home


def _ornith_config(model: Path) -> str:
    return json.dumps({"exe": "component:strata-engine", "args": ["--native", str(model)], "port": 8080})


def test_prepare_passes_free_port_and_finds_install_config(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    home = _prepare_env(tmp_path, monkeypatch, models)
    target = models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf"
    binary = _fake_strata(tmp_path, SUPPORTED_IMPORT, SUPPORTED_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    install_dir = home / ".local" / "share" / "strata" / "install"
    install_dir.mkdir(parents=True)
    other = models / "other.gguf"
    other.write_bytes(b"GGUF")
    calls = []

    async def fake_run(cmd, job, **kwargs):
        calls.append(list(cmd))
        if "--stop" not in cmd:
            (install_dir / "strata-other.json").write_text(_ornith_config(other), encoding="utf-8")
            (install_dir / "strata-ornith-1.5-35b-a3b-q4_k_m.json").write_text(_ornith_config(target), encoding="utf-8")

    monkeypatch.setattr(strata.install, "run_logged", fake_run)
    asyncio.run(strata._prepare("ornith-ai/Ornith-1.5-35B-Q4_K_M.gguf", {}))
    assert strata._PREPARE["state"] == "done", strata._PREPARE
    launch = next(cmd for cmd in calls if cmd[1] == "launch" and "--model-path" in cmd)
    assert "--port" in launch
    port = int(launch[launch.index("--port") + 1])
    assert port != 8080 and port > 0
    assert any("--stop" in cmd for cmd in calls)
    saved = json.loads((strata.prepared_dir(str(target)) / "run.json").read_text(encoding="utf-8"))
    assert saved["args"][1] == str(target)


def test_find_written_config_respects_xdg_and_model(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    home = _prepare_env(tmp_path, monkeypatch, models)
    target = models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf"
    xdg = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    install_dir = xdg / "strata" / "install"
    install_dir.mkdir(parents=True)
    mine = install_dir / "strata-ornith.json"
    mine.write_text(_ornith_config(target), encoding="utf-8")
    other = install_dir / "strata-qwen4.json"
    other.write_text(_ornith_config(models / "qwen4.gguf"), encoding="utf-8")
    import os

    os.utime(other, (mine.stat().st_mtime + 50, mine.stat().st_mtime + 50))
    assert strata._find_written_config(str(target)) == mine
    assert strata._find_written_config(str(target), since=mine.stat().st_mtime + 10) is None
    assert home.is_dir()


def test_prepare_keeps_config_when_start_fails_after_write(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    home = _prepare_env(tmp_path, monkeypatch, models)
    target = models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf"
    binary = _fake_strata(tmp_path, SUPPORTED_IMPORT, SUPPORTED_LAUNCH)
    monkeypatch.setattr(strata, "find_binary", lambda: binary)
    install_dir = home / ".local" / "share" / "strata" / "install"
    install_dir.mkdir(parents=True)

    async def fake_run(cmd, job, **kwargs):
        if "--stop" in cmd:
            return
        (install_dir / "strata-ornith.json").write_text(_ornith_config(target), encoding="utf-8")
        raise RuntimeError("strata: Port 5555 is already in use by another program.")

    monkeypatch.setattr(strata.install, "run_logged", fake_run)
    asyncio.run(strata._prepare(str(target), {}))
    assert strata._PREPARE["state"] == "done", strata._PREPARE


def test_prepare_failure_shows_strata_error_line(tmp_path, monkeypatch):
    models = _models(tmp_path, monkeypatch)
    _prepare_env(tmp_path, monkeypatch, models)
    target = models / "ornith-ai" / "Ornith-1.5-35B-Q4_K_M.gguf"
    log = tmp_path / "calls.log"
    script = tmp_path / "strata"
    script.write_text(
        "#!/bin/sh\n"
        f"echo \"$@\" >> '{log}'\n"
        "if [ \"$1\" = models ]; then\n"
        f"  cat <<'EOF'\n{json.dumps(SUPPORTED_IMPORT)}\nEOF\n"
        "elif [ \"$1\" = launch ] && [ \"$2\" = --plan ]; then\n"
        f"  cat <<'EOF'\n{json.dumps(SUPPORTED_LAUNCH)}\nEOF\n"
        "elif [ \"$1\" = launch ] && [ \"$2\" = --stop ]; then\n"
        "  exit 0\n"
        "elif [ \"$1\" = launch ]; then\n"
        "  echo 'strata: Port 8080 is already in use by another program. Close it, or start with a different port.' >&2\n"
        "  exit 6\n"
        "fi\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setattr(strata, "find_binary", lambda: script)
    asyncio.run(strata._prepare(str(target), {}))
    assert strata._PREPARE["state"] == "error", strata._PREPARE
    assert "Port 8080 is already in use" in strata._PREPARE["error"]
    assert "failed with code 6" not in strata._PREPARE["error"]
