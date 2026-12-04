"""v1.5.9a: a download whose bytes are all in shows "Finishing… (verifying and moving into place)"
with no speed, then goes to completed promptly (the library rescan no longer delays it).
Seen on Aibackend: a 4.36 GB text encoder sat at "Downloading · 4.36 GB / 4.36 GB · 72 KB/s"."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from tests.test_v155 import _blob, _FileServer, _Isolated

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "frontend" / "js"


@pytest.mark.parametrize("ranges", [False, True])
def test_finishing_state_then_prompt_completion(ranges, monkeypatch):
    from backend.marketplace import downloads

    monkeypatch.setenv("LLM_DASH_RADAR_PREDOWNLOAD", "0")
    real_move = downloads._move_into_place
    scan_started = threading.Event()
    scan_release = threading.Event()

    def slow_move(part, dest):
        time.sleep(0.6)  # stands in for fsync/verify/rename of a multi-GB file
        real_move(part, dest)

    def slow_scan(*_a, **_k):
        scan_started.set()
        scan_release.wait(5)
        return []

    with _Isolated() as env:
        server = _FileServer(_blob(3 * 1024 * 1024 + 123), ranges=ranges)
        try:
            async def run():
                snapshots = []
                with mock.patch.object(downloads, "download_url_for", lambda repo, name, rev="main": server.url), \
                        mock.patch.object(downloads, "_move_into_place", slow_move), \
                        mock.patch.object(downloads, "scan_all_models", slow_scan):
                    started = await downloads.start_download(downloads.DownloadStart(
                        repo_id="acme/Test-GGUF", filename="model-Q4_K_M.gguf", target_folder=str(env.models),
                    ))
                    did = started["download"]["id"]
                    deadline = time.time() + 20
                    while time.time() < deadline:
                        job = downloads.get_download(did)
                        snapshots.append(job)
                        if job["status"] == "completed":
                            break
                        await asyncio.sleep(0.02)
                    done = downloads.get_download(did)
                    completed_while_scanning = not scan_release.is_set()
                    scan_release.set()
                    await asyncio.sleep(0.1)
                return snapshots, done, completed_while_scanning

            snapshots, done, completed_while_scanning = asyncio.run(run())
            placed = Path(done["dest_path"]).is_file()
        finally:
            scan_release.set()
            server.close()
    finishing = [s for s in snapshots if s["status"] == "finalising"]
    assert finishing, [s["status"] for s in snapshots]
    assert all(s["speed_bps"] == 0 and s["avg_bps"] == 0 and s["eta_seconds"] is None for s in finishing)
    assert all(s["message"] == downloads.FINISHING_MESSAGE for s in finishing)
    assert finishing[-1]["percent"] == 100.0
    # Never "downloading" with every byte in.
    assert not [s for s in snapshots if s["status"] == "downloading" and s["total_bytes"] and s["downloaded_bytes"] >= s["total_bytes"]]
    assert done["status"] == "completed" and done["message"] == "" and done["speed_bps"] == 0
    assert completed_while_scanning  # "completed" does not wait for the library rescan
    assert placed


def test_frontend_finishing_labels():
    notify = (JS / "notifications.js").read_text()
    market = (JS / "marketplace.js").read_text()
    assert "Finishing… (verifying and moving into place)" in notify
    assert 'job.status === "downloading" && Number(job.speed_bps) > 0' in notify
    assert 'if (job.status === "finalising") return' in market
    for name in ("media.js", "app.js"):
        assert 'job.status === "finalising" ? "Finishing… (verifying and moving into place)"' in (JS / name).read_text()
    # The finished-download notice is still announced once (acknowledged on the server + locally).
    assert "marketState.seenCompleted.has(job.id) || isDownloadAcknowledged(job)" in market
