"""One check per third-round bug."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.runner import strata


def test_strata_install_is_not_unknown_engine(monkeypatch):
    from backend.runner import strata

    async def fake_install(source_build: bool = False):
        strata._JOB.update(state="done", stage="Installed", progress=100)

    monkeypatch.setattr(strata, "_install", fake_install)
    response = TestClient(app).post("/api/engines/strata/install")
    assert response.status_code != 404
    assert "Unknown engine" not in response.text


def test_prepared_trunk_config_belongs_to_its_folder(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    monkeypatch.setattr(strata, "root", lambda: tmp_path)
    folder = strata.prepared_dir(str(model))
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"args": ["--native", str(folder / "trunk.bin")]}), encoding="utf-8")

    class Runtime:
        pass

    runtime = Runtime()
    runtime.model = str(model)
    assert strata.prepared_config(runtime) == folder / "run.json"
