"""One check per third-round bug."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.runner import strata


def test_strata_install_is_not_unknown_engine(monkeypatch):
    from backend.runner import strata

    async def fake_install(source_build: bool = False, latest: bool = False):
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


def test_q4_lite_shards_and_trunk_are_the_same_model(tmp_path, monkeypatch):
    model = tmp_path / "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"
    model.write_bytes(b"gguf")
    shard = tmp_path / "Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf"
    shard.write_bytes(b"gguf")
    trunk = tmp_path / "prepared" / "UD-Q5_K_XL" / "trunk40-UD-Q5_K_XL.gguf"
    trunk.parent.mkdir(parents=True)
    trunk.write_bytes(b"gguf")
    monkeypatch.setattr(strata, "root", lambda: tmp_path / "engine")
    folder = strata.prepared_dir(str(model))
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"args": [
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(shard),
    ]}), encoding="utf-8")

    class Runtime:
        pass

    runtime = Runtime()
    runtime.model = str(model)
    assert strata.prepared_config(runtime) == folder / "run.json"
    assert strata._config_matches_model(folder / "run.json", str(model.resolve()))


def test_other_ple_model_is_rejected(tmp_path, monkeypatch):
    model = tmp_path / "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"
    model.write_bytes(b"gguf")
    other = tmp_path / "Other-Model-Q4.gguf"
    monkeypatch.setattr(strata, "root", lambda: tmp_path / "engine")

    class Runtime:
        pass

    runtime = Runtime()
    runtime.model = str(model)
    for exists in (True, False):
        if exists:
            other.write_bytes(b"gguf")
        elif other.exists():
            other.unlink()
        folder = strata.prepared_dir(str(model))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.txt").unlink(missing_ok=True)
        (folder / "run.json").write_text(json.dumps({"args": ["--ple-gguf", str(other)]}), encoding="utf-8")
        assert strata.prepared_config(runtime) is None
