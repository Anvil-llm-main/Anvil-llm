"""Anvil-LLM FastAPI entrypoint."""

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
from backend.config import (
    VALID_TIERS,
    ensure_layout,
    get_app_settings,
    get_license,
    set_tier,
    update_app_settings,
)
from backend.system import list_gpus
from backend.models.scanner import router as models_router
from backend.models.uploader import cleanup_stale_uploads, router as uploads_router
from backend.marketplace import router as marketplace_router
from backend.telemetry import get_payload, start_collector, stop_collector, subscribe, unsubscribe

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self' ws: wss:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = CSP
        return response


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_layout()
    cleanup_stale_uploads()
    await start_collector()
    try:
        yield
    finally:
        # --- RUNNER WIRING ---
        try:
            from backend.runner.manager import list_runtimes, get_runtime
            from backend.runner.manager import stop_server as stop_runtime

            for item in list_runtimes():
                runtime = get_runtime(item["id"])
                if runtime and runtime.status in {"running", "loading"}:
                    try:
                        await stop_runtime(item["id"])
                    except Exception:
                        pass
        except Exception:
            pass
        # --- end RUNNER WIRING ---
        try:
            from backend.marketplace.downloads import shutdown_downloads

            await shutdown_downloads()
        except Exception:
            pass
        await stop_collector()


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
from backend.runner.router import router as unified_router

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(AuthGuardMiddleware)
app.include_router(uploads_router)
app.include_router(models_router)
app.include_router(marketplace_router)
app.include_router(auth_router)
app.include_router(updates_router)
from backend.inference_key import InvalidInferenceKey, router as inference_key_router, unauthorized_response

app.include_router(inference_key_router)


@app.exception_handler(InvalidInferenceKey)
async def _invalid_inference_key(request, exc):
    return unauthorized_response()


app.include_router(unified_router, prefix="/v1")

# --- RUNNER WIRING (keep for real llama-server; emulator is an optional plugin) ---
from backend.runner.manager import router as runner_router

app.include_router(runner_router)
# --- end RUNNER WIRING ---


class LicenseUpdate(BaseModel):
    tier: str = Field(..., min_length=3, max_length=8)


class SettingsUpdate(BaseModel):
    web_protocol: str | None = None
    web_port: int | None = None
    gpu_backend: str | None = None
    primary_gpu_index: int | None = None
    login_required: bool | None = None
    unified_router_enabled: bool | None = None


@app.get("/api/license")
def read_license() -> dict:
    return get_license()


@app.post("/api/license")
def update_license(body: LicenseUpdate) -> dict:
    if body.tier not in VALID_TIERS:
        raise HTTPException(status_code=400, detail="tier must be 'free' or 'pro'.")
    return set_tier(body.tier)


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
app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/login")
def login_page() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "login.html")


@app.get("/licenses")
def licenses() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "licenses.html")


def run() -> None:
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    run()
