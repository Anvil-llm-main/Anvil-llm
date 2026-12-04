"""/api/engines: status, config, install helpers and built-in testers for the multi-modal engines."""

from __future__ import annotations

import base64

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend.engines import registry, runners

router = APIRouter(prefix="/api/engines", tags=["engines"])


def _embeddings_status() -> dict:
    running = runners.embedding_runtimes()
    return {
        "engine": "embeddings",
        "label": "Embeddings · llama-server --embedding",
        "installed": True,
        "ready": bool(running),
        "servers": [{"id": item.id, "name": item.name, "model": item.model_name or item.model, "emulated": item.emulated} for item in running],
        "route": "/v1/embeddings",
        "message": "Ready" if running else "Start a server with an embedding model (e.g. nomic-embed-text) to enable /v1/embeddings.",
    }


@router.get("")
def list_engines() -> dict:
    from backend.engines import addons, voices
    from backend.runner.manager import diffusion_servers

    image = registry.engine_status("image")
    # v1.5.5: diffusion servers in the Servers list drive /v1/images/generations when running.
    servers = [
        {"id": item.id, "name": item.name, "model": item.model_name or item.model, "status": item.status}
        for item in diffusion_servers(running_only=False)
    ]
    running = [item for item in servers if item["status"] == "running"]
    if running and image["installed"]:
        image = {**image, "ready": True, "message": f"Ready · served by {running[0]['name'] or running[0]['id']}"}
    return {
        "embeddings": _embeddings_status(),
        "image": {
            **image,
            "route": "/v1/images/generations",
            "model_presets": addons.image_model_presets(),
            "servers": servers,
        },
        "stt": {**registry.engine_status("stt"), "route": "/v1/audio/transcriptions"},
        "tts": {
            **registry.engine_status("tts"),
            "route": "/v1/audio/speech",
            "voices": voices.list_voices(),
        },
    }


@router.get("/image/presets")
def list_image_model_presets() -> dict:
    from backend.engines import addons

    return {"presets": addons.image_model_presets(), "default": addons.DEFAULT_IMAGE_PRESET}


class EngineConfigBody(BaseModel):
    binary: str | None = Field(default=None, max_length=4096)
    model: str | None = Field(default=None, max_length=4096)
    voices: str | None = Field(default=None, max_length=4096)
    extra_args: str | None = Field(default=None, max_length=400)
    backend: str | None = Field(default=None, max_length=10)


@router.post("/{engine}/config")
def update_engine_config(engine: str, body: EngineConfigBody) -> dict:
    if engine not in registry.ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    try:
        registry.set_config(engine, body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return registry.engine_status(engine)


class InstallBody(BaseModel):
    action: str = Field(default="binary", max_length=10)


@router.post("/{engine}/install")
async def install_engine(engine: str, body: InstallBody | None = None) -> dict:
    if engine not in registry.ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    try:
        return registry.start_install(engine, (body or InstallBody()).action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/addons")
def list_addons() -> dict:
    from backend.engines import addons

    return {"addons": addons.catalog()}


class InstallConfigureBody(BaseModel):
    model_preset: str | None = Field(default=None, max_length=80)


@router.post("/{engine}/install-configure")
async def install_configure_engine(engine: str, request: Request) -> dict:
    """v1.5.3a: one button per engine — binary → starter model/voice → auto-configure → Ready.

    v1.5.4h: Image Generation accepts optional JSON ``{ "model_preset": "<id>" }``. An empty
    body or ``{}`` still installs the standard starter model (backwards compatible).
    """
    from backend.engines import addons

    if engine not in registry.ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    preset = None
    try:
        raw = await request.body()
        if raw.strip():
            payload = InstallConfigureBody.model_validate_json(raw)
            preset = payload.model_preset
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid install-configure body.") from exc
    try:
        return addons.start_install_configure(engine, model_preset=preset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class EmbeddingTestBody(BaseModel):
    input: str = Field(..., min_length=1, max_length=8000)
    model: str | None = None


@router.post("/embeddings/test")
async def test_embeddings(body: EmbeddingTestBody) -> dict:
    data = await runners.create_embeddings({"input": body.input, "model": body.model})
    vector = ((data.get("data") or [{}])[0] or {}).get("embedding") or []
    return {"model": data.get("model"), "dimensions": len(vector), "preview": vector[:8], "usage": data.get("usage")}


class ImageTestBody(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str | None = Field(default=None, max_length=2000)
    size: str = Field(default="512x512", max_length=11)
    steps: int = Field(default=20, ge=1, le=150)
    cfg_scale: float = Field(default=7.0, ge=0, le=30)
    seed: int = -1


@router.post("/image/test")
async def test_image(body: ImageTestBody) -> dict:
    result = await runners.generate_images({**body.model_dump(), "n": 1})
    image = (result.get("data") or [{}])[0].get("b64_json") or ""
    return {**{k: v for k, v in result.items() if k != "data"}, "image": f"data:image/png;base64,{image}"}


class TtsVoiceBody(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=120)


@router.get("/tts/voices")
def list_tts_voices() -> dict:
    from backend.engines import voices

    return voices.voices_payload()


@router.post("/tts/voice")
async def select_tts_voice(body: TtsVoiceBody) -> dict:
    from backend.engines import voices

    try:
        return voices.start_select_voice(body.voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SpeechTestBody(BaseModel):
    input: str = Field(..., min_length=1, max_length=runners.MAX_TTS_CHARS)
    voice: str | None = Field(default=None, max_length=40)
    speed: float | None = None


@router.post("/tts/test")
async def test_tts(body: SpeechTestBody) -> dict:
    audio, media = await runners.speak(body.input, voice=body.voice, speed=body.speed)
    return {"media_type": media, "audio": f"data:{media};base64,{base64.b64encode(audio).decode('ascii')}", "bytes": len(audio)}


@router.post("/stt/test")
async def test_stt(request: Request) -> dict:
    audio, filename, fields = await read_audio_request(request)
    return await runners.transcribe(audio, filename, language=fields.get("language"), response_format="verbose_json")


async def read_audio_request(request: Request) -> tuple[bytes, str, dict[str, str]]:
    body = await request.body()
    if len(body) > runners.MAX_AUDIO_BYTES + 1024 * 64:
        raise HTTPException(status_code=413, detail="Audio file is too large (50 MB max).")
    ctype = request.headers.get("content-type") or ""
    if ctype.lower().startswith("multipart/form-data"):
        fields, files = runners.parse_multipart(ctype, body)
        name, data = files.get("file") or next(iter(files.values()), ("", b""))
        return data, name or "audio.wav", fields
    if ctype.lower().startswith(("audio/", "application/octet-stream", "video/")):
        ext = {"audio/mpeg": ".mp3", "audio/ogg": ".ogg", "audio/flac": ".flac", "audio/webm": ".webm", "video/webm": ".webm"}.get(ctype.split(";")[0].lower(), ".wav")
        return body, f"audio{ext}", dict(request.query_params)
    raise HTTPException(status_code=400, detail="Send multipart/form-data with a 'file' field (or a raw audio/* body).")


def speech_response(audio: bytes, media: str) -> Response:
    return Response(content=audio, media_type=media)
