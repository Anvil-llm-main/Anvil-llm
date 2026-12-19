"""GGUF-Radar API: library scan, per-model scan, sanitize, and remote (pre-download) checks."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.radar import store
from backend.radar.engine import ATTRIBUTION, ENGINE_NAME, TAG_RULES, TEXT_RULES, active_version, scan_local_file

router = APIRouter(prefix="/api/radar", tags=["radar"])
MAX_FINDINGS_LISTED = 25


class ScanBody(BaseModel):
    model_id: str | None = None
    path: str | None = None
    force: bool = False


class LibraryScanBody(BaseModel):
    force: bool = False


class SanitizeBody(BaseModel):
    model_id: str
    keep_backup: bool = True


class RemoteBody(BaseModel):
    repo_id: str
    filename: str
    source: str = "huggingface"


def radar_applies(path: str | Path) -> bool:
    """GGUF-Radar only inspects .gguf files. Extension (not magic) so a corrupt .gguf still flags."""
    return str(path or "").lower().endswith(".gguf")


def summarize(report: dict[str, Any] | None, *, path: str = "", writable: bool | None = None) -> dict[str, Any] | None:
    if not report:
        return None
    from backend.radar.sanitize import sanitize_block_reason

    findings = list(report.get("findings") or [])[:MAX_FINDINGS_LISTED]
    verdict = report.get("verdict") or "ERROR"
    sanitizable = bool(report.get("sanitizable"))
    block = ""
    if verdict in {"WARNING", "MALICIOUS"}:
        block = sanitize_block_reason(path) if path else "Unknown path."
        if not block and not sanitizable:
            block = "No automatically fixable findings."
    return {
        "verdict": verdict,
        "finding_counts": report.get("finding_counts") or {},
        "findings": findings,
        "scanned_at": report.get("scanned_at"),
        "duration_ms": report.get("duration_ms"),
        "error": report.get("error") or "",
        "overlay_bytes": report.get("overlay_bytes") or 0,
        "sanitizable": sanitizable,
        "can_sanitize": verdict in {"WARNING", "MALICIOUS"} and not block,
        "sanitize_block_reason": block,
    }


def scan_path_cached(path: str, *, force: bool = False) -> dict[str, Any]:
    p = Path(path)
    st = p.stat()
    resolved = str(p.resolve())
    if not force:
        cached = store.get_cached(resolved, st.st_mtime, st.st_size)
        if cached is not None:
            return cached
    report, _ = scan_local_file(p)
    data = report.to_dict()
    store.put_cached(resolved, st.st_mtime, st.st_size, data)
    return data


def annotate_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach fresh cached radar summaries to library model dicts (no scanning)."""
    try:
        cache = store.all_cached()
    except Exception:  # noqa: BLE001
        cache = None
    for model in models:
        path = model.get("path") or ""
        if not radar_applies(path):
            model["radar"] = None
            continue
        if cache is None:
            continue
        entry = cache.get(path)
        if not entry:
            model["radar"] = None
            continue
        mtime, size, report = entry
        if abs(mtime - float(model.get("mtime") or 0)) > 1e-6 or size != int(model.get("size_bytes") or -1):
            model["radar"] = None
            continue
        model["radar"] = summarize(report, path=path, writable=model.get("writable"))
    return models


def _find_model(model_id: str) -> dict[str, Any]:
    from backend.models.scanner import scan_all_models

    match = next((item for item in scan_all_models() if item["id"] == model_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail="Model not found in the configured folders.")
    return match


@router.get("/about")
def radar_about() -> dict[str, Any]:
    return {
        "engine": ENGINE_NAME,
        "version": active_version(),
        "attribution": ATTRIBUTION,
        "rules": sorted({category for _, _, category, _ in TEXT_RULES + TAG_RULES}),
        "checks": [
            "GGUF magic, version and header structure",
            "Oversized / corrupt metadata and suspicious keys",
            "Duplicate metadata keys",
            "Chat template SSTI / RCE gadgets (__import__, os.system, subprocess, eval, exec, popen, open(, __globals__, __subclasses__, cycler, lipsum, namespace)",
            "Agentic tool-hijack, PowerShell dropper and downloader directives",
            "Hidden bytes in header alignment padding",
            "Executable / archive payloads appended after the last tensor",
        ],
    }


@router.get("/results")
def radar_results() -> dict[str, Any]:
    from backend.models.scanner import scan_all_models

    models = annotate_models(scan_all_models())
    return {"results": {m["id"]: m.get("radar") for m in models}}


@router.post("/scan-library")
async def radar_scan_library(body: LibraryScanBody | None = None) -> dict[str, Any]:
    from backend.models.scanner import scan_all_models

    force = bool(body and body.force)

    def _work() -> dict[str, Any]:
        models = scan_all_models()
        results: dict[str, Any] = {}
        totals = {"CLEAN": 0, "WARNING": 0, "MALICIOUS": 0, "ERROR": 0}
        skipped = 0
        scanned = 0
        for model in models:
            if not radar_applies(model["path"]):
                results[model["id"]] = None
                skipped += 1
                continue
            try:
                report = scan_path_cached(model["path"], force=force)
            except OSError as exc:
                report = {"verdict": "ERROR", "error": str(exc), "findings": []}
            summary = summarize(report, path=model["path"], writable=model.get("writable"))
            results[model["id"]] = summary
            totals[summary["verdict"]] = totals.get(summary["verdict"], 0) + 1
            scanned += 1
        return {"results": results, "totals": totals, "count": scanned, "skipped_not_gguf": skipped}

    data = await asyncio.to_thread(_work)
    _log_totals(data["totals"], data["count"], data.get("skipped_not_gguf") or 0)
    return data


def _log_totals(totals: dict[str, int], count: int, skipped: int = 0) -> None:
    try:
        from backend.runner.manager import append_log

        level = "ERROR" if totals.get("MALICIOUS") else ("WARN" if totals.get("WARNING") else "INFO")
        skipped_note = f", {skipped} skipped (not GGUF)" if skipped else ""
        append_log(level, "gguf-radar", "all", f"library scan: {count} model(s) — {totals.get('CLEAN', 0)} clean, {totals.get('WARNING', 0)} warning, {totals.get('MALICIOUS', 0)} malicious, {totals.get('ERROR', 0)} error{skipped_note}")
    except Exception:  # noqa: BLE001
        pass


@router.post("/scan")
async def radar_scan_one(body: ScanBody) -> dict[str, Any]:
    if body.model_id:
        model = _find_model(body.model_id)
    elif body.path:
        from backend.models.scanner import scan_all_models

        target = str(Path(body.path).expanduser().resolve())
        model = next((item for item in scan_all_models() if item["path"] == target), None)
        if model is None:
            raise HTTPException(status_code=404, detail="Only models in the configured folders can be scanned.")
    else:
        raise HTTPException(status_code=400, detail="Provide model_id or path.")
    if not radar_applies(model["path"]):
        return {
            "id": model["id"],
            "path": model["path"],
            "radar": None,
            "report": None,
            "skipped": True,
            "reason": "GGUF-Radar only checks .gguf files.",
        }
    try:
        report = await asyncio.to_thread(scan_path_cached, model["path"], force=body.force)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Could not read model: {exc}") from exc
    return {"id": model["id"], "path": model["path"], "radar": summarize(report, path=model["path"]), "report": report}


@router.post("/sanitize")
async def radar_sanitize(body: SanitizeBody) -> dict[str, Any]:
    from backend.radar.sanitize import SanitizeError, sanitize_file

    model = _find_model(body.model_id)
    try:
        result = await asyncio.to_thread(sanitize_file, model["path"], keep_backup=body.keep_backup)
    except SanitizeError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    path = Path(model["path"])
    try:
        st = path.stat()
        store.put_cached(str(path.resolve()), st.st_mtime, st.st_size, result["after"])
    except OSError:
        pass
    try:
        from backend.runner.manager import append_log

        append_log("INFO", "gguf-radar", "all", f"sanitized {path.name}: {result.get('message')}")
    except Exception:  # noqa: BLE001
        pass
    from backend.models.scanner import model_id_for

    return {**result, "id": model_id_for(path), "radar": summarize(result["after"], path=str(path))}


async def remote_check(repo_id: str, filename: str, source: str = "huggingface") -> dict[str, Any]:
    from backend.marketplace.downloads import resolve_source_url
    from backend.radar.remote import scan_remote_url

    url, label = await resolve_source_url(repo_id, filename, source)
    return await asyncio.to_thread(scan_remote_url, url, label)


@router.post("/remote")
async def radar_remote(body: RemoteBody) -> dict[str, Any]:
    try:
        report = await remote_check(body.repo_id, body.filename, body.source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"radar": report}
