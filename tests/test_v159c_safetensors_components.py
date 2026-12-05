"""v1.5.9c: image-component downloads (and 'Download all missing') work for .safetensors.

Seen on Aibackend with Flux: the VAE (ae.safetensors), CLIP-L and T5-XXL Download buttons all failed
with "Only .gguf model files can be uploaded." The download engine named the destination file with the
upload sanitiser, which only accepts .gguf. Uploads now accept .safetensors too."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest import mock

import pytest
from fastapi import HTTPException

from tests.test_v155 import _FileServer, _Isolated

ROOT = Path(__file__).resolve().parents[1]


def _safetensors_blob(size: int) -> bytes:
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode()
    return len(header).to_bytes(8, "little") + header + bytes((i * 5 + 1) % 251 for i in range(size - 8 - len(header)))


def test_sanitize_filename_keeps_extension():
    from backend.models.uploader import UPLOAD_SUFFIXES, sanitize_filename

    assert sanitize_filename("ae.safetensors", UPLOAD_SUFFIXES) == "ae.safetensors"
    assert sanitize_filename("Clip_L.SafeTensors", UPLOAD_SUFFIXES) == "Clip_L.safetensors"
    assert sanitize_filename("m odel.GGUF", UPLOAD_SUFFIXES) == "m_odel.gguf"
    # Default (GGUF only) behaviour and message are unchanged.
    with pytest.raises(HTTPException) as raised:
        sanitize_filename("ae.safetensors")
    assert raised.value.detail == "Only .gguf model files can be uploaded."
    for bad in ("x.bin", "x.safetensors.exe", "../x.safetensors", ".x.safetensors"):
        with pytest.raises(HTTPException) as raised:
            sanitize_filename(bad, UPLOAD_SUFFIXES)
        assert raised.value.status_code == 400
    with pytest.raises(HTTPException) as raised:
        sanitize_filename("x.bin", UPLOAD_SUFFIXES)
    assert raised.value.detail == "Only .gguf and .safetensors files can be uploaded."


def test_download_error_names_the_allowed_formats():
    from backend.marketplace import downloads

    with pytest.raises(HTTPException) as raised:
        downloads.sanitize_repo_path("model.bin")
    assert raised.value.detail == "Only .gguf model files can be downloaded."
    with pytest.raises(HTTPException) as raised:
        downloads.sanitize_repo_path("model.bin", downloads.COMPONENT_SUFFIXES)
    assert raised.value.detail == "Only .gguf and .safetensors files can be downloaded."


@pytest.mark.parametrize("ranges", [False, True])
def test_safetensors_component_downloads(ranges, monkeypatch):
    from backend.marketplace import downloads

    monkeypatch.setenv("LLM_DASH_RADAR_PREDOWNLOAD", "0")
    with _Isolated() as env:
        server = _FileServer(_safetensors_blob(2 * 1024 * 1024 + 77), ranges=ranges)
        try:
            async def run():
                with mock.patch.object(downloads, "download_url_for", lambda repo, name, rev="main": server.url):
                    started = await downloads.start_download(
                        downloads.DownloadStart(repo_id="Comfy-Org/Z-Image-Turbo", filename="split_files/vae/ae.safetensors",
                                                target_folder=str(env.models)),
                        suffixes=downloads.COMPONENT_SUFFIXES,
                    )
                    did = started["download"]["id"]
                    deadline = time.time() + 20
                    while time.time() < deadline:
                        job = downloads.get_download(did)
                        if job["status"] in {"completed", "error", "failed"}:
                            break
                        await asyncio.sleep(0.02)
                    return downloads.get_download(did)

            job = asyncio.run(run())
        finally:
            server.close()
        assert job["status"] == "completed", job
        dest = Path(job["dest_path"])
        assert dest.name == "ae.safetensors" and dest.is_file()
        assert dest.parent.name == "Comfy-Org"


def test_component_endpoint_and_download_all_use_safetensors(monkeypatch):
    """The exact endpoint behind each Download button / 'Download all missing' (one call per component)."""
    from backend.marketplace import downloads
    from backend.models import diffusion_components as comps

    monkeypatch.setenv("LLM_DASH_RADAR_PREDOWNLOAD", "0")
    blobs = {"vae_ae": _safetensors_blob(300_000), "clip_l": _safetensors_blob(200_000), "t5xxl": _safetensors_blob(400_000)}
    with _Isolated() as env:
        servers = {cid: _FileServer(blob, ranges=False) for cid, blob in blobs.items()}
        try:
            # Make the catalogue sizes match the stand-in files so the already-present check stays honest.
            patched = {}
            for cid, items in comps.CATALOGUE.items():
                if cid in blobs:
                    target = "fp16" if cid == "t5xxl" else next(v["id"] for v in items if v.get("default"))
                    patched[cid] = [{**v, "size": len(blobs[cid])} if v["id"] == target else v for v in items]
                else:
                    patched[cid] = items
            monkeypatch.setattr(comps, "CATALOGUE", patched)
            by_file = {}
            for cid in blobs:
                target = "fp16" if cid == "t5xxl" else next(v["id"] for v in patched[cid] if v.get("default"))
                by_file[next(v["file"] for v in patched[cid] if v["id"] == target)] = servers[cid].url
            monkeypatch.setattr(downloads, "download_url_for", lambda repo, name, rev="main": by_file[name])

            async def run():
                results = {}
                for cid in blobs:  # 'Download all missing' calls the endpoint once per missing component
                    # v1.5.9d: t5xxl's default is the Q8_0 GGUF; this test covers the .safetensors path.
                    variant = "fp16" if cid == "t5xxl" else ""
                    results[cid] = await comps.download_component(comps.ComponentDownloadBody(component=cid, variant=variant))
                done = {}
                deadline = time.time() + 30
                while time.time() < deadline and len(done) < len(results):
                    for cid, res in results.items():
                        job = downloads.get_download(res["download"]["id"])
                        if job["status"] in {"completed", "error", "failed"}:
                            done[cid] = job
                    await asyncio.sleep(0.05)
                return results, done

            results, done = asyncio.run(run())
        finally:
            for server in servers.values():
                server.close()
    assert set(done) == set(blobs), done
    for cid, job in done.items():
        assert job["status"] == "completed", (cid, job)
        assert job["basename"].endswith(".safetensors")
        assert results[cid]["flag"] in {"--vae", "--clip_l", "--t5xxl"}


def test_upload_init_accepts_safetensors_and_checks_its_header(tmp_path):
    from backend.models import uploader

    with _Isolated() as env:
        out = uploader.init_upload(uploader.UploadInit(filename="ae.safetensors", size_bytes=4096, target_folder=str(env.models)))
        assert out["filename"] == "ae.safetensors"
        uploader.abort_upload_session(out["upload_id"])
        with pytest.raises(HTTPException) as raised:
            uploader.init_upload(uploader.UploadInit(filename="ae.bin", size_bytes=4096, target_folder=str(env.models)))
        assert raised.value.detail == "Only .gguf and .safetensors files can be uploaded."
    uploader.inspect_upload_prefix("x.safetensors", _safetensors_blob(64)[:16], full=True)
    for bad in (b"GGUF" + bytes(20), b"\x02\x00\x00\x00\x00\x00\x00\x00[]", b"short"):
        with pytest.raises(HTTPException):
            uploader.inspect_upload_prefix("x.safetensors", bad, full=True)
    # A GGUF still has to be a GGUF, whatever the name says.
    with pytest.raises(HTTPException):
        uploader.inspect_upload_prefix("x.gguf", _safetensors_blob(64)[:24], full=True)


def test_frontend_accepts_safetensors_uploads():
    app = (ROOT / "frontend" / "js" / "app.js").read_text()
    html = (ROOT / "frontend" / "index.html").read_text()
    assert 'lower.endsWith(".safetensors")' in app
    assert "peekSafetensorsHeader" in app
    assert "Only .gguf and .safetensors files can be uploaded." in app
    assert 'accept=".gguf,.safetensors,application/octet-stream"' in html
