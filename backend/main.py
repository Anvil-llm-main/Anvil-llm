"""Anvil-LLM FastAPI entrypoint."""

import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend import __version__
from backend import asset_versions
from backend.config import (
    ensure_layout,
    get_app_settings,
    get_license,
    update_app_settings,
)
from backend.system import list_gpus
from backend.models.scanner import router as models_router
from backend.models.copy_local import router as copy_local_router
from backend.models.uploader import cleanup_stale_uploads, router as uploads_router
from backend.marketplace import router as marketplace_router
from backend.telemetry import get_payload, start_collector, stop_collector, subscribe, unsubscribe

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' ws: wss:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, PATCH, OPTIONS",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Max-Age": "86400",
}


def _is_v1_path(path: str) -> bool:
    return path == "/v1" or path.startswith("/v1/")


class V1CorsMiddleware:
    """CORS for the OpenAI-compatible /v1/* API (browser/mobile clients such as Chatbox).

    Pure ASGI so streaming responses are untouched. Preflight OPTIONS requests are
    answered here, before auth or the inference-key dependency runs.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or not _is_v1_path(scope.get("path") or ""):
            await self.app(scope, receive, send)
            return
        if scope.get("method") == "OPTIONS":
            response = Response(status_code=204, headers=CORS_HEADERS)
            await response(scope, receive, send)
            return

        async def send_with_cors(message) -> None:
            if message["type"] == "http.response.start":
                skip = {name.lower().encode("latin-1") for name in CORS_HEADERS}
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in skip]
                headers.extend((k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in CORS_HEADERS.items())
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_cors)


REVALIDATE_SUFFIXES = (".html", ".js", ".css")
REVALIDATE_PATHS = {"/", "/login", "/licenses"}


def needs_revalidation(path: str) -> bool:
    """v1.5.4: UI shell files always revalidate so an in-app update never leaves a stale page."""
    return path in REVALIDATE_PATHS or path.lower().endswith(REVALIDATE_SUFFIXES)


# API requests slower than this are logged. The value is a constant, not a hardware limit.
SLOW_API_MS = 1000


class SlowApiLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if request.url.path.startswith("/api/") and elapsed_ms > SLOW_API_MS:
            import logging

            logging.getLogger("anvil.api").warning(
                "%s %s %.0f ms",
                request.method,
                request.url.path,
                elapsed_ms,
            )
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = CSP
        if request.method in ("GET", "HEAD") and needs_revalidation(request.url.path):
            response.headers["Cache-Control"] = "no-cache"
        return response


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_layout()
    cleanup_stale_uploads()
    try:
        from backend.marketplace.downloads import restore_paused_downloads

        restore_paused_downloads()
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.runner.strata_think_patch import apply_installed

        apply_installed()
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.licensing import store as licence_store

        licence_store.ever_licensed()
    except Exception:  # noqa: BLE001
        pass
    await start_collector()
    restore_task = None
    try:
        # v1.5.0: auto-restore servers that were running before a reboot/restart, in the
        # background so FastAPI startup is never blocked by model loading.
        import asyncio

        from backend.runner.manager import auto_restore_servers

        restore_task = asyncio.create_task(auto_restore_servers())
    except Exception:
        restore_task = None
    # v1.5.2: re-mount managed network drives (best effort, off the event loop) and start the
    # auto-update scheduler (does nothing until Auto-Updates is enabled in Settings).
    try:
        import asyncio

        from backend.storage.mounts import remount_all

        asyncio.get_running_loop().run_in_executor(None, remount_all)
    except Exception:
        pass
    try:
        from backend.updater.anvil import start_scheduler

        start_scheduler()
    except Exception:
        pass
    try:
        from backend.runner.idle import start_watcher

        start_watcher()
    except Exception:
        pass
    # v1.5.3a: confirm a just-applied update booted and create the first self-signed TLS
    # certificate off the loop.
    try:
        from backend.updater.anvil import mark_boot_ok

        mark_boot_ok()
    except Exception:
        pass
    try:
        import asyncio

        from backend.tls import ensure_certificate

        if os.environ.get("LLM_DASH_TLS_AUTOGEN", "1") != "0":
            asyncio.get_running_loop().run_in_executor(None, ensure_certificate)
    except Exception:
        pass
    try:
        from backend.media.generated import start_purge_loop

        start_purge_loop()  # v1.5.7: hourly auto-purge of generated content
    except Exception:
        pass
    try:
        # Stage 4c-5 Cluster Control (Pro): watch cluster workers and recover servers using them.
        from backend.cluster.master import start_monitor as start_cluster_monitor

        start_cluster_monitor()
    except Exception:
        pass
    try:
        # v1.6.0 (LDP-87): offline licence expiry watcher (warns, suspends / resumes Pro extras).
        from backend.licensing.watch import start as start_licence_watch

        start_licence_watch()
    except Exception:
        pass
    plugins_task = None
    try:
        # v1.6.0: plugin loader. Runs in the background; a broken plugin never blocks startup.
        import asyncio

        from backend.plugins import get_manager

        plugins_task = asyncio.create_task(get_manager().start())
    except Exception:
        plugins_task = None
    try:
        # v1.6.1 (LDP-112): plugin auto-update loop (does nothing unless switched on).
        from backend.plugins import autoupdate

        autoupdate.start()
    except Exception:
        pass
    try:
        # v1.6.0: systemd drop-ins (15 s stop timeout, "Anvil-LLM" service name) when allowed.
        import asyncio

        from backend.updater.systemd import ensure_dropins

        asyncio.get_running_loop().run_in_executor(None, ensure_dropins)
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            from backend.media.generated import stop_purge_loop

            await stop_purge_loop()
        except Exception:
            pass
        # v1.5.5a: every shutdown hook is time-boxed so a hung request or a background
        # task cannot leave uvicorn on "Waiting for background tasks to complete".
        import asyncio

        async def _bounded(step, timeout: float = 3.0):
            try:
                await asyncio.wait_for(step, timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass

        # v1.6.0: stop plugins first (teardown, own ports, child processes), time-boxed.
        try:
            from backend.plugins import get_manager

            if plugins_task is not None and not plugins_task.done():
                plugins_task.cancel()
            await _bounded(get_manager().stop(), timeout=4.0)
        except Exception:
            pass
        try:
            from backend.plugins import autoupdate

            await _bounded(autoupdate.stop(), timeout=1.0)
        except Exception:
            pass
        try:
            from backend.licensing.watch import stop as stop_licence_watch

            await _bounded(stop_licence_watch(), timeout=2.0)
        except Exception:
            pass
        # Detach llama-server first (before other hooks, and before the updater's
        # SIGKILL backstop) so models stay loaded across the restart.
        # --- RUNNER WIRING ---
        try:
            from backend.runner.manager import shutdown_all

            await _bounded(shutdown_all(), timeout=5.0)
        except Exception:
            pass
        # --- end RUNNER WIRING ---
        try:
            from backend.cluster.master import stop_monitor as stop_cluster_monitor

            await _bounded(stop_cluster_monitor(), timeout=2.0)
        except Exception:
            pass
        if restore_task is not None and not restore_task.done():
            restore_task.cancel()
            await _bounded(restore_task, timeout=1.0)
        try:
            from backend.updater.anvil import stop_scheduler

            await _bounded(stop_scheduler())
        except Exception:
            pass
        try:
            from backend.marketplace.downloads import shutdown_downloads

            await _bounded(shutdown_downloads(), timeout=5.0)
        except Exception:
            pass
        await _bounded(stop_collector())


app = FastAPI(
    title="Anvil-LLM",
    version=__version__,
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)
from backend.auth import (
    AuthGuardMiddleware,
    COOKIE_NAME,
    login_is_required,
    router as auth_router,
    user_from_token,
)
from backend.updater import router as updates_router
from backend.runner.router import dashboard_chat_router, router as unified_router
from backend.radar.router import router as radar_router

from backend.plugins.manager import PluginDispatchMiddleware

app.add_middleware(SlowApiLogMiddleware)
app.add_middleware(PluginDispatchMiddleware)  # innermost: plugin routes run after auth + security headers
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(AuthGuardMiddleware)
app.add_middleware(V1CorsMiddleware)  # outermost: answers /v1 preflight before auth
app.include_router(uploads_router)
app.include_router(models_router)
app.include_router(copy_local_router)
app.include_router(marketplace_router)
app.include_router(auth_router)
app.include_router(updates_router)
app.include_router(radar_router)
from backend.backups import router as backup_router
from backend.storage.mounts import router as storage_router
from backend.setup_wizard import router as setup_router
from backend.engines.router import router as engines_router

app.include_router(backup_router)
app.include_router(storage_router)
app.include_router(setup_router)
from backend.runner.strata import router as strata_router  # noqa: E402
from backend.runner.qengine import router as qengine_router  # noqa: E402

app.include_router(strata_router)
app.include_router(qengine_router)
app.include_router(engines_router)
# v1.5.3a: dynamic model switching, SSL/TLS and custom presets.
from backend.switching import router as switching_router
from backend.tls import router as tls_router
from backend.presets import router as presets_router

app.include_router(switching_router)
app.include_router(tls_router)
app.include_router(presets_router)
from backend.inference_key import InvalidInferenceKey, router as inference_key_router, unauthorized_response
from backend.status_key import router as status_key_router

app.include_router(inference_key_router)
from backend.mcp_oauth_routes import router as mcp_oauth_router

app.include_router(mcp_oauth_router)
app.include_router(status_key_router)


@app.exception_handler(InvalidInferenceKey)
async def _invalid_inference_key(request, exc):
    return unauthorized_response()


app.include_router(  # v1.8.1i: same OpenAI routes, skip before_chat plugins
    unified_router,
    prefix="/v1/raw",
    generate_unique_id_function=lambda route: f"raw_{route.name}_{'_'.join(sorted(m.lower() for m in (route.methods or [])))}",
)
app.include_router(unified_router, prefix="/v1")
from backend.agent_paths import AgentPathMiddleware, remember_reserved  # noqa: E402

app.add_middleware(AgentPathMiddleware)
app.include_router(dashboard_chat_router)
from backend.chat_history import router as chat_history_router  # noqa: E402

app.include_router(chat_history_router)

# --- RUNNER WIRING (keep for real llama-server; emulator is an optional plugin) ---
from backend.runner.manager import router as runner_router

app.include_router(runner_router)
from backend.runner.moe import router as moe_router

app.include_router(moe_router)
from backend.chat_templates import router as chat_templates_router

app.include_router(chat_templates_router)
from backend.models.diffusion_components import router as diffusion_components_router

app.include_router(diffusion_components_router)
from backend.cluster.master import router as cluster_router

app.include_router(cluster_router)
# --- end RUNNER WIRING ---
# v1.5.7 (Stage 4c-4): image prompt modes, image model picker, generated content.
from backend.media.router import router as media_router

app.include_router(media_router)
# v1.6.0: plugin manager API (plugin routes themselves are served by PluginDispatchMiddleware).
from backend.plugins.router import router as plugin_manager_router

app.include_router(plugin_manager_router)

# v1.6.1 (LDP-107): LoRAs for Image Generation (list, upload, info cards, link downloads).
from backend.media.loras import router as loras_router  # noqa: E402

app.include_router(loras_router)
from backend.runner.basalt import router as basalt_router  # noqa: E402

app.include_router(basalt_router)
from backend.token_usage import router as token_usage_router  # noqa: E402

app.include_router(token_usage_router)
from backend.kv_cache import router as kv_cache_router  # noqa: E402

app.include_router(kv_cache_router)
from backend.temp_history import router as temp_history_router  # noqa: E402

app.include_router(temp_history_router)
from backend.user_keys import router as user_keys_router  # noqa: E402
from backend.runner.autotune import router as autotune_router  # noqa: E402

app.include_router(user_keys_router)
app.include_router(autotune_router)
from backend.newsletter import router as newsletter_router  # noqa: E402

app.include_router(newsletter_router)


class SettingsUpdate(BaseModel):
    web_protocol: str | None = None
    web_port: int | None = None
    gpu_backend: str | None = None
    primary_gpu_index: int | None = None
    login_required: bool | None = None
    session_length: str | None = None
    unified_router_enabled: bool | None = None
    auto_restore_enabled: bool | None = None
    auto_restart_enabled: bool | None = None
    max_auto_restarts: int | None = None
    radar_predownload_enabled: bool | None = None
    download_connections: int | None = None
    nonstream_timeout_seconds: int | None = None
    preset_start_timeout_seconds: int | None = None
    before_chat_timeout_seconds: int | None = None
    strata_gpu_release_wait_seconds: int | None = None
    trusted_proxies: str | None = None
    primary_server_id: str | None = None
    chat_time_context_enabled: bool | None = None
    chat_timezone: str | None = None


@app.get("/api/license")
def read_license() -> dict:
    return get_license()


class LicenceKeyBody(BaseModel):
    key: str = Field(..., min_length=1, max_length=2000)


class DeregisterBody(BaseModel):
    confirm: bool = False


@app.post("/api/license/key")
def activate_licence_key(body: LicenceKeyBody) -> dict:
    """Check a licence key offline and, if it is valid for this machine, save it."""
    from backend import licensing

    try:
        licensing.activate_key(body.key)
    except licensing.LicenceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    _licence_poke()
    return get_license()


def _licence_poke() -> None:
    """v1.6.0: re-check the licence now (resume / suspend Pro servers and plugins)."""
    try:
        from backend.licensing.watch import poke

        poke()
    except Exception:  # noqa: BLE001
        pass


@app.delete("/api/license/key")
def remove_licence_key() -> dict:
    """Forget the key on this machine (no deregistration code; use /api/license/deregister to move it)."""
    from backend import licensing

    licensing.remove_key()
    _licence_poke()
    return get_license()


@app.post("/api/license/deregister")
def deregister_licence(body: DeregisterBody) -> dict:
    """Release this machine's licence and return the deregistration code for the seller."""
    from backend import licensing

    if not body.confirm:
        raise HTTPException(status_code=400, detail="Confirm that you want to deregister this machine.")
    try:
        result = licensing.deregister_machine()
    except licensing.LicenceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    _licence_poke()
    return {**get_license(), "deregistration": result}


@app.get("/api/settings")
def read_settings() -> dict:
    return get_app_settings()


@app.post("/api/settings")
def update_settings(body: SettingsUpdate) -> dict:
    patch = body.model_dump(exclude_none=True)
    try:
        return update_app_settings(patch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/system/gpus")
def read_gpus() -> dict:
    return list_gpus()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/telemetry")
def read_telemetry(gpu: str | None = Query(default="all")) -> dict:
    return get_payload(gpu)


@app.get("/api/requests/active")
def active_requests(limit: int = Query(default=25, ge=1, le=200)):
    """v1.5.3a: live in-flight /v1 requests (also streamed in telemetry as throughput.requests)."""
    from backend import inflight

    return {"requests": inflight.active(limit), "count": inflight.active_count()}


@app.post("/api/jobs/stop-all")
async def stop_all_jobs() -> dict:
    """Cancel in-flight image jobs and /v1 chat requests. Loaded llama servers stay up."""
    from backend import inflight
    from backend.engines.runners import stop_all_image_jobs

    images = await stop_all_image_jobs()
    chat = await inflight.cancel_all()
    return {"ok": True, "image_jobs": images["image_jobs"], "orphan_sd_cli": images["orphan_sd_cli"], "chat_requests": chat}


@app.get("/api/telemetry/history")
def read_telemetry_history(
    window: int = Query(default=900, ge=10, le=86400),
    gpu: str | None = Query(default="all", max_length=8),
    series: str | None = Query(default=None, max_length=16),
    max_points: int = Query(default=600, ge=10, le=2000),
) -> dict:
    from backend.telemetry.history import get_history

    return get_history(window, gpu=gpu, series=series, max_points=max_points)


@app.websocket("/ws/telemetry")
async def telemetry_socket(ws: WebSocket):
    await ws.accept()
    if login_is_required() and not user_from_token(ws.cookies.get(COOKIE_NAME)):
        await ws.close(code=4401)
        return
    queue = subscribe()
    try:
        await ws.send_json({"type": "hello", **get_payload("all")})
        while True:
            sample = await queue.get()
            if isinstance(sample, dict) and isinstance(sample.get("__event__"), dict):
                await ws.send_json(sample["__event__"])  # v1.5.6: e.g. {"type": "restarting"}
                continue
            await ws.send_json({"type": "sample", "current": sample})
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await ws.close()
        except Exception:
            pass
    finally:
        unsubscribe(queue)


app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")


def _versioned_response(request: Request, body: str, etag: str, media_type: str) -> Response:
    if etag in (request.headers.get("if-none-match") or ""):
        return Response(status_code=304, headers={"ETag": etag})
    return Response(content=body if request.method != "HEAD" else b"", media_type=media_type, headers={"ETag": etag})


@app.api_route("/js/{asset_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
def js_module(asset_path: str, request: Request) -> Response:
    """v1.5.5: ES modules with version-stamped relative imports (see backend/asset_versions.py)."""
    path = asset_versions.safe_js_path(FRONTEND_DIR / "js", asset_path)
    if path is None:
        raise HTTPException(status_code=404, detail="Not Found")
    body, etag = asset_versions.render_js(path)
    return _versioned_response(request, body, etag, "text/javascript")


def _html_page(name: str, request: Request) -> Response:
    body, etag = asset_versions.render_html(FRONTEND_DIR / name)
    return _versioned_response(request, body, etag, "text/html")

app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")


_MANUAL_NAME = re.compile(r"^Anvil-LLM-User-Manual-v(\d+(?:\.\d+)*)([a-z]*)\.pdf$")


def _latest_user_manual() -> Path | None:
    """Newest docs/Anvil-LLM-User-Manual-v*.pdf, compared by version then letter suffix."""
    docs = (Path(__file__).resolve().parent.parent / "docs").resolve()
    if not docs.is_dir():
        return None
    best: tuple[tuple[int, ...], str, str, Path] | None = None
    for path in docs.glob("Anvil-LLM-User-Manual-*.pdf"):
        resolved = path.resolve()
        if resolved.parent != docs or not resolved.is_file():
            continue
        match = _MANUAL_NAME.match(resolved.name)
        if match is None:
            continue
        key = (tuple(int(part) for part in match.group(1).split(".")), match.group(2), resolved.name, resolved)
        if best is None or key > best:
            best = key
    return None if best is None else best[3]


@app.get("/manual.pdf", include_in_schema=False)
def user_manual(download: str = "") -> FileResponse:
    """Bundled user manual. Public so first-run can fetch it. ?download=1 saves the file."""
    path = _latest_user_manual()
    if path is None:
        raise HTTPException(status_code=404, detail="User manual not found.")
    save = download.strip().lower() in {"1", "true", "yes", "on"}
    disposition = "attachment" if save else "inline"
    # Filename is restricted by _MANUAL_NAME, so it is safe inside the quoted disposition.
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'{disposition}; filename="{path.name}"'},
    )


_PLUGINS_GUIDE_NAME = "Anvil-LLM-Plugins-Guide.pdf"


def _plugins_guide() -> Path | None:
    """docs/Anvil-LLM-Plugins-Guide.pdf, only when it sits directly in docs/."""
    docs = (Path(__file__).resolve().parent.parent / "docs").resolve()
    path = (docs / _PLUGINS_GUIDE_NAME).resolve()
    if path.parent != docs or not path.is_file():
        return None
    return path


@app.get("/plugins-guide.pdf", include_in_schema=False)
def plugins_guide(download: str = "") -> FileResponse:
    """Bundled plugins guide. Public so first-run can fetch it. ?download=1 saves the file."""
    path = _plugins_guide()
    if path is None:
        raise HTTPException(status_code=404, detail="Plugins guide not found.")
    save = download.strip().lower() in {"1", "true", "yes", "on"}
    disposition = "attachment" if save else "inline"
    # Filename is a fixed constant, so it is safe inside the quoted disposition.
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'{disposition}; filename="{_PLUGINS_GUIDE_NAME}"'},
    )


_PLUGIN_DEV_GUIDE_NAME = "Anvil-LLM-Plugin-Developer-Guide.pdf"


def _plugin_developer_guide() -> Path | None:
    """docs/Anvil-LLM-Plugin-Developer-Guide.pdf, only when it sits directly in docs/."""
    docs = (Path(__file__).resolve().parent.parent / "docs").resolve()
    path = (docs / _PLUGIN_DEV_GUIDE_NAME).resolve()
    if path.parent != docs or not path.is_file():
        return None
    return path


@app.get("/plugin-developer-guide.pdf", include_in_schema=False)
def plugin_developer_guide(download: str = "") -> FileResponse:
    """Bundled plugin developer guide. Public, same as the Plugins Guide."""
    path = _plugin_developer_guide()
    if path is None:
        raise HTTPException(status_code=404, detail="Plugin developer guide not found.")
    save = download.strip().lower() in {"1", "true", "yes", "on"}
    disposition = "attachment" if save else "inline"
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'{disposition}; filename="{_PLUGIN_DEV_GUIDE_NAME}"'},
    )


@app.get("/favicon.ico", include_in_schema=False)
@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "assets" / "anvil-logo-1-mark.svg", media_type="image/svg+xml")


@app.get("/")
def index(request: Request) -> Response:
    return _html_page("index.html", request)


@app.get("/login")
def login_page(request: Request) -> Response:
    return _html_page("login.html", request)


@app.get("/licenses")
def licenses(request: Request) -> Response:
    return _html_page("licenses.html", request)


remember_reserved(app)


def run() -> None:
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    run()
