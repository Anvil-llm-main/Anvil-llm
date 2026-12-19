"""v1.8.0n: GGUF-Radar skips non-.gguf library files and still scans .gguf."""

from __future__ import annotations

import asyncio
from pathlib import Path

from backend.radar.router import (
    ScanBody,
    annotate_models,
    radar_applies,
    radar_scan_library,
    radar_scan_one,
)


def test_radar_applies_only_gguf_extension():
    assert radar_applies("model.gguf")
    assert radar_applies(Path("/models/Corrupt.GGUF"))
    assert not radar_applies("weights.safetensors")
    assert not radar_applies("image.ckpt")
    assert not radar_applies("pack.sft")
    assert not radar_applies("engine.basalt")
    assert not radar_applies("")


def test_annotate_and_scan_skip_safetensors(monkeypatch, tmp_path):
    gguf = tmp_path / "Clean.gguf"
    weights = tmp_path / "sd.safetensors"
    gguf.write_bytes(b"GGUF")
    weights.write_bytes(b"not-gguf")
    gguf_stat = gguf.stat()
    weights_stat = weights.stat()
    models = [
        {
            "id": "gguf1",
            "path": str(gguf),
            "mtime": gguf_stat.st_mtime,
            "size_bytes": gguf_stat.st_size,
            "writable": True,
        },
        {
            "id": "st1",
            "path": str(weights),
            "mtime": weights_stat.st_mtime,
            "size_bytes": weights_stat.st_size,
            "writable": True,
        },
    ]
    stale = {
        str(weights): (
            weights_stat.st_mtime,
            weights_stat.st_size,
            {"verdict": "WARNING", "findings": [{"description": "File does not start with the GGUF magic bytes"}]},
        ),
        str(gguf): (
            gguf_stat.st_mtime,
            gguf_stat.st_size,
            {"verdict": "CLEAN", "findings": []},
        ),
    }
    monkeypatch.setattr("backend.radar.store.all_cached", lambda: stale)
    annotated = annotate_models([dict(item) for item in models])
    by_id = {item["id"]: item for item in annotated}
    assert by_id["st1"]["radar"] is None
    assert by_id["gguf1"]["radar"]["verdict"] == "CLEAN"

    scanned: list[str] = []

    def fake_scan(path, *, force=False):
        scanned.append(path)
        return {"verdict": "CLEAN", "findings": [], "sanitizable": False}

    monkeypatch.setattr("backend.models.scanner.scan_all_models", lambda: [dict(item) for item in models])
    monkeypatch.setattr("backend.radar.router.scan_path_cached", fake_scan)
    monkeypatch.setattr("backend.radar.router._log_totals", lambda *args, **kwargs: None)

    library = asyncio.run(radar_scan_library())
    assert library["results"]["st1"] is None
    assert library["results"]["gguf1"]["verdict"] == "CLEAN"
    assert library["count"] == 1
    assert library["skipped_not_gguf"] == 1
    assert library["totals"]["CLEAN"] == 1
    assert library["totals"]["WARNING"] == 0
    assert scanned == [str(gguf)]

    scanned.clear()
    skipped = asyncio.run(radar_scan_one(ScanBody(model_id="st1")))
    assert skipped["skipped"] is True
    assert skipped["radar"] is None
    assert skipped["report"] is None
    assert skipped["reason"] == "GGUF-Radar only checks .gguf files."
    assert scanned == []

    one = asyncio.run(radar_scan_one(ScanBody(model_id="gguf1", force=True)))
    assert one["radar"]["verdict"] == "CLEAN"
    assert scanned == [str(gguf)]
