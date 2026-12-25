"""Shared download, checksum, disk-space and job helpers for engine installs."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import signal
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx

from backend.runner.engines.host import disk_free_bytes


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    keys = {"state", "stage", "progress", "error", "version", "started_at", "finished_at", "log"}
    out = {k: v for k, v in job.items() if k in keys}
    if "log" in out and isinstance(out["log"], list):
        out["log"] = out["log"][-80:]
    return out


def log_line(job: dict[str, Any], text: str) -> None:
    lines = job.setdefault("log", [])
    lines.append(text[:400])
    if len(lines) > 400:
        del lines[:-300]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[-1].lstrip("*")] = parts[0].lower()
    return out


def require_space(dest: Path, needed: int, job: dict[str, Any]) -> None:
    free = disk_free_bytes(dest)
    log_line(job, f"Disk space needed: {needed} bytes; free: {free} bytes")
    if needed and free and free < needed:
        raise RuntimeError(f"Not enough disk space: need {needed} bytes, have {free} bytes.")


async def download(url: str, dest: Path, job: dict[str, Any], *, expected_sha256: str = "") -> None:
    from backend.net_proxy import client_kwargs

    dest.parent.mkdir(parents=True, exist_ok=True)
    log_line(job, f"Downloading {url}")
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, **client_kwargs()) as client:
        async with client.stream("GET", url, timeout=None) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            done = 0
            with open(dest, "wb") as out:
                async for chunk in resp.aiter_bytes(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if total:
                        job["progress"] = min(80, int(done * 80 / total))
    if not expected_sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"No checksum for {dest.name}. Refusing to keep the download.")
    got = await asyncio.to_thread(sha256_file, dest)
    if got != expected_sha256.lower():
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {dest.name}")
    log_line(job, f"Checksum OK for {dest.name}")


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as handle:
            handle.extractall(dest, filter="data")
        return
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(dest)
        return
    raise RuntimeError(f"Unsupported archive: {archive.name}")


async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=3)
        return
    except (asyncio.TimeoutError, ProcessLookupError):
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    try:
        await proc.wait()
    except ProcessLookupError:
        return


async def run_logged(cmd: list[str], job: dict[str, Any], cwd: Path | None = None, env: dict[str, str] | None = None, *,
                    keep_prefixes: tuple[str, ...] = ()) -> None:
    import re

    log_line(job, " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(cwd) if cwd else None, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    useful = ""
    fallback = ""
    kept = ""
    try:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip()
            log_line(job, text)
            match = re.search(r"\[\s*(\d+)%\]", text)
            if match:
                job["progress"] = max(int(job.get("progress") or 0), min(95, int(match.group(1))))
            if not useful:
                useful = _error_line(text)
            if not fallback:
                fallback = _make_failure_line(text)
            if keep_prefixes and text.strip().lower().startswith(tuple(p.lower() for p in keep_prefixes)):
                kept = text.strip()[:300]
        code = await proc.wait()
    except asyncio.CancelledError:
        await _kill_group(proc)
        raise
    except Exception:
        await _kill_group(proc)
        raise
    if code:
        raise RuntimeError(useful or kept or fallback or f"{cmd[0]} failed with code {code}")


def _progress_line(text: str) -> bool:
    import re

    return bool(re.match(r"\[\s*\d+%\]\s+(Building|Linking|Built target)\b", text))


def _error_line(text: str) -> str:
    if _progress_line(text):
        return ""
    low = text.lower()
    if "error:" in low or "fatal error" in low or "cmake error" in low:
        return text[:300]
    return ""


def _make_failure_line(text: str) -> str:
    if _progress_line(text) or "*** [" not in text:
        return ""
    return text[:300]


def wipe(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
