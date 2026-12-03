"""Optional OpenAI-compatible unified /v1 router across running instances."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backend.config import get_setting
from backend import throughput
from backend.inference_key import require_inference_key
from backend.runner.manager import active_runner, append_log, running_servers

router = APIRouter(tags=["v1-router"], dependencies=[Depends(require_inference_key)])
SETTING_KEY = "unified_router_enabled"


def unified_router_enabled() -> bool:
    return (get_setting(SETTING_KEY, "false") or "false").strip().lower() in {"1", "true", "yes", "on"}


def _disabled() -> HTTPException:
    return HTTPException(status_code=503, detail="Unified /v1 router is disabled in Settings")


def _require_enabled() -> None:
    if not unified_router_enabled():
        raise _disabled()


def _model_ids(runtime) -> set[str]:
    names = {
        str(runtime.id or ""),
        str(runtime.model_name or ""),
        str(runtime.model or ""),
        Path(str(runtime.model or "")).name,
        Path(str(runtime.model or "")).stem,
    }
    return {item for item in names if item}


def _active_instances() -> list:
    return [item for item in running_servers() if item.status == "running"]


def resolve_runtime(model: str | None = None):
    active = _active_instances()
    if not active:
        raise HTTPException(status_code=503, detail="No inference instance is running.")
    needle = str(model or "").strip()
    if not needle:
        return active[0]
    for item in active:
        if needle in _model_ids(item):
            return item
    raise HTTPException(status_code=404, detail="No running instance is serving that model.")


def _model_entry(runtime) -> dict[str, Any]:
    model_id = runtime.model_name or Path(str(runtime.model or "")).name or runtime.id
    return {
        "id": model_id,
        "object": "model",
        "owned_by": "anvilllm",
        "instance_id": runtime.id,
    }


def _base_url(runtime) -> str:
    endpoint = str(runtime.endpoint or "").rstrip("/")
    if endpoint.endswith("/v1"):
        return endpoint
    if endpoint:
        return f"{endpoint}/v1"
    return f"http://127.0.0.1:{int(runtime.port)}/v1"


async def _proxy(runtime, path: str, body: dict[str, Any], *, stream: bool):
    url = f"{_base_url(runtime)}{path}"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    from backend.runner.llama import get_runner as llama_runner

    headers.update(llama_runner().upstream_headers(runtime))
    if stream:
        client = httpx.AsyncClient(timeout=None, follow_redirects=True)
        try:
            request = client.build_request("POST", url, json=body, headers=headers)
            response = await client.send(request, stream=True)
            if response.status_code >= 400:
                detail = await response.aread()
                await response.aclose()
                await client.aclose()
                raise HTTPException(status_code=response.status_code, detail=detail.decode("utf-8", "replace")[:500] or "Upstream instance returned an error.")

            tracker = throughput.StreamTracker(runtime.id, emulated=False)

            async def _iter():
                try:
                    async for chunk in response.aiter_bytes():
                        tracker.feed(chunk)
                        yield chunk
                finally:
                    tracker.finish()
                    await response.aclose()
                    await client.aclose()

            return StreamingResponse(_iter(), media_type=response.headers.get("content-type") or "text/event-stream")
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            await client.aclose()
            raise HTTPException(status_code=502, detail=f"Could not reach the running instance: {exc}") from exc

    try:
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=600.0, follow_redirects=True) as client:
            response = await client.post(url, json=body, headers=headers)
            if response.status_code >= 400:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=response.text[:500] or "Upstream instance returned an error.",
                )
            data = response.json()
            throughput.record_from_response(runtime.id, data, time.perf_counter() - started)
            return JSONResponse(data, status_code=response.status_code)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Could not reach the running instance: {exc}") from exc


def _emulated_chat(runtime, body: dict[str, Any]) -> dict[str, Any]:
    append_log(
        "INFO",
        "v1-router",
        runtime.name or runtime.id,
        f"Routed /v1/chat/completions for model {body.get('model') or runtime.model_name or runtime.model} via Dev Emulator",
    )
    return active_runner().openai_chat(runtime, body)


def _emulated_completion(runtime, body: dict[str, Any]) -> dict[str, Any]:
    prompt = body.get("prompt") or ""
    if isinstance(prompt, list):
        prompt = " ".join(str(item) for item in prompt)
    chat_body = dict(body)
    chat_body["messages"] = [{"role": "user", "content": str(prompt)}]
    append_log(
        "INFO",
        "v1-router",
        runtime.name or runtime.id,
        f"Routed /v1/completions for model {body.get('model') or runtime.model_name or runtime.model} via Dev Emulator",
    )
    chat = active_runner().openai_chat(runtime, chat_body)
    message = ((chat.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {
        "id": f"cmpl-emu-{runtime.id}",
        "object": "text_completion",
        "created": chat.get("created"),
        "model": chat.get("model"),
        "choices": [{"index": 0, "text": message, "finish_reason": "stop"}],
        "usage": chat.get("usage") or {},
    }


def _sse(payloads: list[dict[str, Any]]) -> StreamingResponse:
    async def _gen():
        for item in payloads:
            yield f"data: {json.dumps(item)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.get("/models")
def list_unified_models() -> dict:
    _require_enabled()
    data = [_model_entry(item) for item in _active_instances()]
    return {"object": "list", "data": data}


@router.post("/chat/completions")
async def unified_chat(request: Request):
    _require_enabled()
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    runtime = resolve_runtime(body.get("model"))
    stream = bool(body.get("stream"))
    if runtime.emulated:
        payload = _emulated_chat(runtime, body)
        if stream:
            message = ((payload.get("choices") or [{}])[0].get("message") or {})
            chunk = {
                "id": payload.get("id"),
                "object": "chat.completion.chunk",
                "created": payload.get("created"),
                "model": payload.get("model"),
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": message.get("content") or ""}, "finish_reason": "stop"}],
            }
            return _sse([chunk])
        return payload
    return await _proxy(runtime, "/chat/completions", body, stream=stream)


@router.post("/completions")
async def unified_completions(request: Request):
    _require_enabled()
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    runtime = resolve_runtime(body.get("model"))
    stream = bool(body.get("stream"))
    if runtime.emulated:
        payload = _emulated_completion(runtime, body)
        if stream:
            text = ((payload.get("choices") or [{}])[0].get("text") or "")
            chunk = {
                "id": payload.get("id"),
                "object": "text_completion",
                "created": payload.get("created"),
                "model": payload.get("model"),
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            }
            return _sse([chunk])
        return payload
    return await _proxy(runtime, "/completions", body, stream=stream)


# --- v1.5.2: multi-modal OpenAI-compatible routes ---------------------------------------------
async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        body = {}
    return body if isinstance(body, dict) else {}


@router.post("/embeddings")
async def unified_embeddings(request: Request):
    _require_enabled()
    from backend.engines.runners import create_embeddings

    body = await _json_body(request)
    data = await create_embeddings(body)
    append_log("INFO", "v1-router", "embeddings", f"Routed /v1/embeddings ({len(data.get('data') or [])} input(s))")
    return JSONResponse(data)


@router.post("/images/generations")
async def unified_images(request: Request):
    _require_enabled()
    from backend.engines.runners import generate_images

    body = await _json_body(request)
    data = await generate_images(body)
    append_log("INFO", "v1-router", "image", f"Generated {len(data.get('data') or [])} image(s) at {data.get('size')}")
    return JSONResponse({k: v for k, v in data.items() if k in {"created", "data"}})


@router.post("/audio/transcriptions")
async def unified_transcriptions(request: Request):
    _require_enabled()
    from fastapi.responses import PlainTextResponse

    from backend.engines.router import read_audio_request
    from backend.engines.runners import transcribe

    audio, filename, fields = await read_audio_request(request)
    fmt = (fields.get("response_format") or "json").lower()
    result = await transcribe(audio, filename, language=fields.get("language"), response_format=fmt, prompt=fields.get("prompt"))
    if isinstance(result, str):
        return PlainTextResponse(result)
    return JSONResponse(result)


@router.post("/audio/speech")
async def unified_speech(request: Request):
    _require_enabled()
    from backend.engines.router import speech_response
    from backend.engines.runners import speak

    body = await _json_body(request)
    audio, media = await speak(
        str(body.get("input") or ""),
        voice=body.get("voice"),
        response_format=str(body.get("response_format") or "wav"),
        speed=body.get("speed"),
    )
    return speech_response(audio, media)


@router.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def unified_fallback(full_path: str):
    if not unified_router_enabled():
        raise _disabled()
    raise HTTPException(status_code=404, detail="That /v1 route is not supported.")
