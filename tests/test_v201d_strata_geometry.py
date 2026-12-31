"""A q4-lite server keeps its geometry when the default build is also installed."""

from __future__ import annotations

import json

from backend.runner import strata


def _install_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    version = tmp_path / "versions" / "v0.2.48"
    for name in ("default", "q4_lite"):
        folder = version / "built" / name
        folder.mkdir(parents=True)
        binary = folder / "strata"
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        binary.chmod(0o755)
    launcher = version / "bin"
    launcher.mkdir(parents=True)
    active = launcher / "strata"
    active.write_text("#!/bin/sh\n", encoding="utf-8")
    active.chmod(0o755)
    (tmp_path / "VERSION").write_text("v0.2.48", encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "strata").symlink_to(active)
    return version


def test_q4_lite_server_geometry_when_default_build_sorts_first(tmp_path, monkeypatch):
    version = _install_builds(tmp_path, monkeypatch)
    assert strata._built_geometries()[0] == "default"

    model = tmp_path / "Qwen4-Coding.gguf"
    model.write_bytes(b"gguf")
    folder = strata.prepared_dir(str(model))
    folder.mkdir(parents=True)
    (folder / "model.txt").write_text(str(model.resolve()), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"exe": "component:strata-q4-lite", "args": []}), encoding="utf-8")

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "qwen4.json").write_text(
        json.dumps({"exe": str((version / "built" / "q4_lite" / "strata").resolve())}),
        encoding="utf-8",
    )

    assert strata.active_geometry() == "default"
    assert strata.geometry_for_server("qwen4", str(model)) == "q4_lite"

    plain = strata.requirements()
    assert plain["geometry"] == "default"
    assert plain["q4_lite"] is False

    server = strata.requirements(server_id="qwen4", model=str(model))
    assert server["geometry"] == "q4_lite"
    assert server["q4_lite"] is True
    assert "q4-lite takes one VRAM reserve" in server["vram_reserve_note"]
    assert server["geometries"] == ["default", "q4_lite"]
