"""/api/engines: status, config, install helpers and built-in testers for the multi-modal engines."""

from __future__ import annotations

import base64
from pathlib import Path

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
    elif image.get("model") and _is_video(str(image["model"])):
        # v1.5.9: a video model saved as the image model; generation falls back to an image model.
        image = {**image, "video_model": True,
                 "message": f"{Path(str(image['model'])).name} is a video model and can't make images — pick an image model under Image model."}
    elif image.get("ready") and image.get("model"):
        # v1.5.7: a split-weights model (Qwen-Image, FLUX …) is not ready until its companions are set.
        try:
            from backend.runner import diffusion

            missing = diffusion.missing_components_for(str(image["model"]), registry.image_sd_config())
        except Exception:  # noqa: BLE001
            missing = []
        if missing:
            names = ", ".join(item["label"] for item in missing)
            image = {**image, "ready": False, "missing_components": missing,
                     "message": f"Needs {names} — pick the model under Image model and use the Download buttons."}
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
    backend: str | None = Field(default=None, max_length=120)  # v1.6.2g: plugin:<id> backends
    # v1.5.7: built-in Image Generation companions (VAE / text encoders) + weights type.
    vae: str | None = Field(default=None, max_length=4096)
    clip_l: str | None = Field(default=None, max_length=4096)
    clip_g: str | None = Field(default=None, max_length=4096)
    t5xxl: str | None = Field(default=None, max_length=4096)
    llm: str | None = Field(default=None, max_length=4096)
    model_mode: str | None = Field(default=None, max_length=10)


@router.post("/{engine}/config")
def update_engine_config(engine: str, body: EngineConfigBody) -> dict:
    if engine not in registry.ENGINES:
        raise HTTPException(status_code=404, detail="Unknown engine.")
    try:
        registry.set_config(engine, body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return registry.engine_status(engine)


class SttDeviceBody(BaseModel):
    device: str = Field(..., max_length=8)
    gpu_index: int | None = Field(default=None, ge=0, le=63)


@router.post("/stt/device")
async def set_stt_device(body: SttDeviceBody) -> dict:
    """v1.6.2k: CPU / GPU switch for Speech-to-Text (builds the missing whisper.cpp variant in the background)."""
    from backend.engines import addons

    try:
        return addons.switch_stt_device(body.device, body.gpu_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SttRebuildBody(BaseModel):
    device: str | None = Field(default=None, max_length=8)


@router.post("/stt/rebuild")
async def rebuild_stt(body: SttRebuildBody | None = None) -> dict:
    from backend.engines import addons

    try:
        return addons.rebuild_stt((body or SttRebuildBody()).device)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    from backend import inflight

    req = inflight.begin("/v1/embeddings", model=str(body.model or ""), client="embeddings-test", source="dashboard")
    try:
        data = await runners.create_embeddings({"input": body.input, "model": body.model})
    finally:
        inflight.finish(req)
    vector = ((data.get("data") or [{}])[0] or {}).get("embedding") or []
    return {"model": data.get("model"), "dimensions": len(vector), "preview": vector[:8], "usage": data.get("usage")}


class ImageTestBody(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str | None = Field(default=None, max_length=2000)
    size: str = Field(default="512x512", max_length=11)
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg_scale: float | None = Field(default=None, ge=0, le=30)
    sampler: str | None = Field(default=None, max_length=20)
    seed: int = -1
    # v1.5.7: prompt modes + img2img
    prompt_mode: str = Field(default="original", max_length=10)
    original_prompt: str | None = Field(default=None, max_length=4000)
    init_image: str | None = Field(default=None, max_length=28 * 1024 * 1024)
    strength: float | None = Field(default=None, ge=0, le=1)
    image_mode: str | None = Field(default=None, max_length=10)
    # v1.6.1 (LDP-107): active LoRAs and CLIP skip from the LoRA picker.
    loras: list[dict] | None = Field(default=None, max_length=6)
    clip_skip: int | None = Field(default=None, ge=0, le=12)
    pony_quality_tags: bool | None = None
    match_source_aspect: bool | None = None
    model: str | None = Field(default=None, max_length=4096)


@router.post("/image/test")
async def test_image(body: ImageTestBody) -> dict:
    from backend.media import service

    payload = {k: v for k, v in body.model_dump().items() if v is not None and k != "prompt_mode"}
    # v1.5.9h: do not inject stock CFG 7 / 20 steps when the tab left them unset.
    for key in ("cfg_scale", "steps", "sampler", "sampling_method"):
        if key not in body.model_fields_set:
            payload.pop(key, None)
    if not body.init_image:
        payload.pop("strength", None)
        payload.pop("image_mode", None)
    if body.init_image and ("size" not in body.model_fields_set or not str(body.size or "").strip()):
        if body.match_source_aspect is False:
            payload["size"] = "768x768"
        else:
            payload.pop("size", None)  # img2img keeps the init image's shape unless a size was picked
    prompt_mode = "original" if body.init_image else body.prompt_mode
    result = await service.generate({**payload, "n": 1}, prompt_mode=prompt_mode, source="test")
    image = (result.get("data") or [{}])[0].get("b64_json") or ""
    return {**{k: v for k, v in result.items() if k != "data"}, "image": f"data:image/png;base64,{image}"}


class ImageDeviceBody(BaseModel):
    device: str = Field(default="cpu", max_length=8)
    gpu_index: int | None = Field(default=None, ge=0, le=15)


@router.get("/image/device")
def image_device_status() -> dict:
    from backend.engines.image_device import public_status

    return public_status()


@router.post("/image/device")
async def image_device_set(body: ImageDeviceBody) -> dict:
    from backend.engines import addons
    from backend.engines.image_device import prepare_message, public_status, save_device, set_notice, variants
    from backend.engines.stt_device import find_nvcc

    device = str(body.device or "cpu").strip().lower()
    try:
        if device == "cuda" and not variants().get("cuda") and not find_nvcc():
            set_notice(prepare_message("cuda"))
            save_device("cpu", body.gpu_index)
            return {**public_status(), "message": prepare_message("cuda"), "building": False}
        save_device(device, body.gpu_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    building = False
    message = prepare_message(device)
    if device == "cuda" and not variants().get("cuda") and find_nvcc():
        busy = registry._install_tasks.get("image")
        if not (busy and not busy.done()):
            addons.start_image_cuda_build()
            building = True
            message = "Building stable-diffusion.cpp with CUDA (nvcc found)."
    return {**public_status(), "message": message, "building": building}


@router.get("/image/jobs/{job_id}")
def get_image_job(job_id: str) -> dict:
    """Status of an image that is still rendering after the HTTP wait ran out."""
    from backend.engines.runners import get_image_job as _get

    job = _get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="That image job was not found.")
    return job


class TtsVoiceBody(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=120)


class VoiceUploadStart(BaseModel):
    filename: str = Field(..., min_length=5, max_length=200)
    size: int = Field(..., ge=1)
    config: str = Field(..., min_length=2, max_length=2 * 1024 * 1024)
    overwrite: bool = False


class VoiceUploadFinish(BaseModel):
    activate: bool = False


@router.post("/tts/voices/upload")
def start_voice_upload(body: VoiceUploadStart) -> dict:
    """v1.5.7: upload your own Piper voice — step 1 (name + .onnx.json are validated here)."""
    from backend.engines import voice_upload

    return voice_upload.start(body.filename, body.size, body.config, overwrite=body.overwrite)


@router.put("/tts/voices/upload/{upload_id}")
async def voice_upload_chunk(upload_id: str, request: Request, offset: int = 0) -> dict:
    from backend.engines import voice_upload

    data = await request.body()
    return voice_upload.write_chunk(upload_id, int(offset), data)


@router.post("/tts/voices/upload/{upload_id}/finish")
def finish_voice_upload(upload_id: str, body: VoiceUploadFinish | None = None) -> dict:
    from backend.engines import voice_upload

    return voice_upload.finish(upload_id, activate=bool(body and body.activate))


@router.delete("/tts/voices/upload/{upload_id}")
def abort_voice_upload(upload_id: str) -> dict:
    from backend.engines import voice_upload

    return voice_upload.abort(upload_id)


@router.delete("/tts/voices/{voice_id}")
def delete_tts_voice(voice_id: str) -> dict:
    from backend.engines import voice_upload

    return voice_upload.delete_voice(voice_id)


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
    from backend.media import service

    audio, media = await runners.speak(body.input, voice=body.voice, speed=body.speed)
    saved = service.save_audio(audio, media, text=body.input, voice=body.voice, source="test")
    return {"saved": saved["url"] if saved else None, "media_type": media, "audio": f"data:{media};base64,{base64.b64encode(audio).decode('ascii')}", "bytes": len(audio)}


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


def _is_video(model: str) -> bool:
    try:
        from backend.models.diffusion import is_video_model

        return is_video_model(model)
    except Exception:  # noqa: BLE001
        return False
