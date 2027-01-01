"""Optional OpenAI-compatible unified /v1 router across running instances."""

from __future__ import annotations

import contextvars
import inspect
import json
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse, Response, StreamingResponse

from backend.config import get_setting
from backend import config, inflight, switching, throughput
from backend.inference_key import require_inference_key
from backend.runner.manager import active_runner, append_log, running_servers

async def _bind_plugin_skip(request: Request):
    """v1.8.1i: /v1/raw skips every before_chat hook; X-Anvil-Skip-Plugins skips named ones."""
    from backend.plugins.hooks import bind_before_chat_skip, reset_before_chat_skip

    path = str(getattr(request.url, "path", "") or "")
    raw = path == "/v1/raw" or path.startswith("/v1/raw/")
    token = bind_before_chat_skip(raw=raw, header=request.headers.get("x-anvil-skip-plugins"))
    try:
        yield
    finally:
        reset_before_chat_skip(token)


router = APIRouter(tags=["v1-router"], dependencies=[Depends(require_inference_key), Depends(_bind_plugin_skip)])
SETTING_KEY = "unified_router_enabled"


def unified_router_enabled() -> bool:
    return (get_setting(SETTING_KEY, "false") or "false").strip().lower() in {"1", "true", "yes", "on"}


def _disabled() -> HTTPException:
    return HTTPException(status_code=503, detail="Unified /v1 router is disabled in Settings")


def _chat_tab_headers(response):
    if not _dashboard_chat.get() or response is None or not hasattr(response, "headers"):
        return response
    try:
        from backend.plugins.hooks import chat_slot_count, chat_was_shortened

        response.headers["X-Anvil-Parallel-Slots"] = str(chat_slot_count())
        if chat_was_shortened():
            response.headers["X-Anvil-Chat-Shortened"] = "1"
    except Exception:  # noqa: BLE001
        return response
    return response


# Set while a dashboard Chat request uses the same handlers as /v1.
_dashboard_chat: contextvars.ContextVar[bool] = contextvars.ContextVar("anvil_dashboard_chat", default=False)


def _require_enabled() -> None:
    if _dashboard_chat.get():
        return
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


def _remote_instances() -> list:
    """Stage 4c-5 (Pro: cluster_control): endpoints advertised by online cluster workers."""
    try:
        from backend.cluster.master import remote_runtimes

        return remote_runtimes()
    except Exception:  # noqa: BLE001
        return []


WILDCARD_MODELS = frozenset({"default", "auto"})  # v1.6.2f


def _chat_capable(runtime) -> bool:
    """Chat default must not land on embedding, rerank, image, or TTS servers."""
    if str(getattr(runtime, "kind", "llama") or "llama") == "diffusion":
        return False
    flags = str(getattr(runtime, "extra_flags", "") or "").lower()
    if any(flag in flags for flag in ("--embedding", "--embeddings", "--rerank", "--reranking")):
        return False
    try:
        from backend.runner.llama import embedding_mode, runtime_capabilities

        if embedding_mode(runtime):
            return False
        caps = {str(item) for item in runtime_capabilities(runtime)}
    except Exception:  # noqa: BLE001
        caps = {str(item) for item in (getattr(runtime, "detected_capabilities", None) or [])}
    blocked = {"Embedding", "Rerank", "Image", "TTS", "Speech"}
    if caps and "Chat" not in caps and caps & blocked:
        return False
    enabled = getattr(runtime, "enabled_capabilities", None) or {}
    if enabled.get("Chat") is False and "Chat" in caps:
        return False
    return True


def _saved_order(items: list) -> list:
    try:
        from backend import servers_store

        order = {row["id"]: int(row.get("position") or 0) for row in servers_store.list_configs()}
    except Exception:  # noqa: BLE001
        order = {}
    return sorted(items, key=lambda item: (order.get(getattr(item, "id", ""), 10**6), str(getattr(item, "id", ""))))


def resolve_runtime(model: str | None = None):
    """Local instances first; then OpenAI endpoints hosted on cluster workers."""
    active = _active_instances()
    needle = str(model or "").strip()
    # v1.6.2f: "default" / "auto" mean "whatever is loaded", like an empty model name.
    wildcard = (not needle) or needle.lower() in WILDCARD_MODELS
    if needle.lower() in WILDCARD_MODELS:
        needle = ""
    if wildcard:
        chat = [item for item in _saved_order(active) if item.status == "running" and _chat_capable(item)]
        if chat:
            return chat[0]
        remote_chat = [item for item in _remote_instances() if getattr(item, "status", "running") == "running" and _chat_capable(item)]
        if remote_chat:
            return remote_chat[0]
        raise HTTPException(status_code=503, detail="No chat model is running")
    for item in active:
        if needle in _model_ids(item):
            return item
    remote = _remote_instances()
    if remote and not needle and not active:
        return remote[0]
    for item in remote:
        if needle and needle in _model_ids(item):
            return item
    if not active and not remote:
        raise HTTPException(status_code=503, detail="No inference instance is running.")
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


def _headers_for(runtime) -> dict[str, str]:
    remote_key = (getattr(runtime, "config", None) or {}).get("_remote_key")
    if (getattr(runtime, "config", None) or {}).get("_cluster_worker"):
        return {"Authorization": f"Bearer {remote_key}"} if remote_key else {}
    from backend.runner.llama import get_runner as llama_runner

    return llama_runner().upstream_headers(runtime)


# Stage 4c-5: fail fast when a cluster worker's endpoint is unreachable.
CONNECT_TIMEOUT = 10.0


def _request_timeout(runtime, read):
    """Cluster worker endpoints get a short connect timeout so a dead worker fails fast."""
    if (getattr(runtime, "config", None) or {}).get("_cluster_worker"):
        return httpx.Timeout(read, connect=CONNECT_TIMEOUT)
    return read


def _note_remote_failure(runtime, exc) -> None:
    if (getattr(runtime, "config", None) or {}).get("_cluster_worker"):
        try:
            from backend.cluster.master import note_remote_failure

            note_remote_failure(runtime, f"{type(exc).__name__}: {exc}")
        except Exception:  # noqa: BLE001
            pass


async def _open_stream(runtime, path: str, body: dict[str, Any]):
    """Open an upstream SSE stream; returns (client, response). Raises HTTPException on failure."""
    url = f"{_base_url(runtime)}{path}"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **_headers_for(runtime)}
    client = httpx.AsyncClient(timeout=None, follow_redirects=True)
    try:
        request = client.build_request("POST", url, json=body, headers=headers, timeout=_request_timeout(runtime, None))
        response = await client.send(request, stream=True)
    except Exception as exc:  # noqa: BLE001
        await client.aclose()
        _note_remote_failure(runtime, exc)
        raise HTTPException(status_code=502, detail=f"Could not reach the running instance: {_describe(exc)}") from exc
    if response.status_code >= 400:
        detail = await response.aread()
        await response.aclose()
        await client.aclose()
        from backend.runner.llama import forwarded_upstream_detail

        raise HTTPException(
            status_code=response.status_code,
            detail=forwarded_upstream_detail(
                runtime,
                response.status_code,
                detail.decode("utf-8", "replace"),
                "Upstream instance returned an error.",
            ),
        )
    return client, response


def _bind_upstream(req, client, response=None):
    if req is not None:
        inflight.bind_http(req, client, response)


_kv_session: contextvars.ContextVar[str] = contextvars.ContextVar("anvil_kv_session", default="")


async def _save_kv_later(runtime) -> None:
    session = _kv_session.get()
    if not session:
        return
    try:
        from backend.kv_cache import schedule_save

        schedule_save(runtime, session)
    except Exception:  # noqa: BLE001
        return


async def _relay_and_save(runtime, client, response, req):
    try:
        async for chunk in _relay(runtime, client, response, req):
            yield chunk
    finally:
        await _save_kv_later(runtime)


async def _relay(runtime, client, response, req=None):
    from backend.plugins.chat_meta import finish_sse

    tracker = throughput.StreamTracker(runtime.id, emulated=False, client=getattr(req, "client", "") or "")

    async def upstream():
        async for chunk in response.aiter_bytes():
            if req is not None and getattr(req, "cancelled", False):
                break
            tracker.feed(chunk)
            inflight.add_tokens(req, inflight.count_stream_tokens(chunk))
            yield chunk

    try:
        async for chunk in finish_sse(upstream(), runtime):
            yield chunk
    finally:
        tracker.finish()
        inflight.finish(req)
        await response.aclose()
        await client.aclose()
        try:
            from backend.kv_cache import release_request

            release_request(runtime, _kv_session.get())
        except Exception:  # noqa: BLE001
            pass
        try:
            from backend.second_slot import release

            release(runtime)
        except Exception:  # noqa: BLE001
            pass


async def _proxy(runtime, path: str, body: dict[str, Any], *, stream: bool, req=None):
    if path == "/chat/completions" and isinstance(body.get("messages"), list):
        from backend.plugins.hooks import apply_before_chat

        body = {**body, "messages": await apply_before_chat(body["messages"], runtime)}
        from backend.plugins.hooks import take_direct_reply

        reply = take_direct_reply()
        if reply is not None:
            return _chat_tab_headers(await _direct_reply_response(runtime, body, reply, stream, req))
        from backend.time_context import apply_chat_time

        body = apply_chat_time(runtime, body)
    try:
        from backend.second_slot import prepare_request

        body = await prepare_request(runtime, body, path)
    except BaseException:
        inflight.finish(req)
        try:
            from backend.second_slot import release

            release(runtime)
        except Exception:  # noqa: BLE001
            pass
        raise
    url = f"{_base_url(runtime)}{path}"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    headers.update(_headers_for(runtime))
    inflight.attach(req, runtime)
    if stream:
        try:
            client, response = await _open_stream(runtime, path, body)
            _bind_upstream(req, client, response)
        except BaseException as exc:
            inflight.finish(req)
            try:
                from backend.second_slot import release

                release(runtime)
            except Exception:  # noqa: BLE001
                pass
            if isinstance(exc, HTTPException):
                raise
            raise
        return _chat_tab_headers(StreamingResponse(_relay_and_save(runtime, client, response, req), media_type=response.headers.get("content-type") or "text/event-stream"))

    try:
        started = time.perf_counter()
        limit = float(config.nonstream_timeout_seconds())  # v1.6.2i: Settings > Servers & API
        async with httpx.AsyncClient(timeout=limit, follow_redirects=True) as client:
            _bind_upstream(req, client)
            response = await client.post(url, json=body, headers=headers, timeout=_request_timeout(runtime, limit))
            if response.status_code >= 400:
                from backend.runner.llama import forwarded_upstream_detail

                raise HTTPException(
                    status_code=response.status_code,
                    detail=forwarded_upstream_detail(
                        runtime,
                        response.status_code,
                        response.text,
                        "Upstream instance returned an error.",
                    ),
                )
            data = response.json()
            from backend.plugins.chat_meta import finish_json

            data = await finish_json(data, runtime)
            throughput.record_from_response(runtime.id, data, time.perf_counter() - started, client=getattr(req, "client", "") or "")
            inflight.set_tokens(req, int(((data.get("usage") or {}) if isinstance(data, dict) else {}).get("completion_tokens") or 0))
            await _save_kv_later(runtime)
            return _chat_tab_headers(JSONResponse(data, status_code=response.status_code))
    except HTTPException:
        raise
    except httpx.TimeoutException as exc:
        _note_remote_failure(runtime, exc)
        limit = config.nonstream_timeout_seconds()
        raise HTTPException(
            status_code=502,
            detail=(
                f"Timed out after {limit} s waiting for the running instance "
                "(non-streamed request; raise the limit in Settings > Servers & API or use stream: true)"
            ),
        ) from exc
    except Exception as exc:  # noqa: BLE001
        _note_remote_failure(runtime, exc)
        raise HTTPException(status_code=502, detail=f"Could not reach the running instance: {_describe(exc)}") from exc
    finally:
        inflight.finish(req)
        try:
            from backend.kv_cache import release_request

            release_request(runtime, _kv_session.get())
        except Exception:  # noqa: BLE001
            pass
        try:
            from backend.second_slot import release

            release(runtime)
        except Exception:  # noqa: BLE001
            pass


def _describe(exc: BaseException) -> str:
    """The exception message, or its type name when the message is empty (e.g. httpx read timeouts)."""
    text = str(exc).strip()
    return text or type(exc).__name__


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


def _emulated_stream_delay() -> float:
    import os

    try:
        return max(0.0, min(1.0, float(os.environ.get("LLM_DASH_EMU_STREAM_DELAY", "0.03"))))
    except ValueError:
        return 0.03


def _word_chunks(chunk: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    """Split one emulated reply into word-sized SSE events (like a real token stream)."""
    choice = (chunk.get("choices") or [{}])[0]
    text = (choice.get("delta") or {}).get("content") if kind == "chat" else choice.get("text")
    words = str(text or "").split(" ")
    if len(words) <= 1:
        return [chunk]
    out = []
    for index, word in enumerate(words):
        piece = word if index == len(words) - 1 else word + " "
        last = index == len(words) - 1
        if kind == "chat":
            delta = {"content": piece}
            if index == 0:
                delta["role"] = "assistant"
            item_choice = {"index": 0, "delta": delta, "finish_reason": "stop" if last else None}
        else:
            item_choice = {"index": 0, "text": piece, "finish_reason": "stop" if last else None}
        out.append({**chunk, "choices": [item_choice]})
    return out


def _sse_events(payloads: list[dict[str, Any]], req=None, *, kind: str = "chat"):
    import asyncio

    async def _gen():
        try:
            delay = _emulated_stream_delay()
            for item in payloads:
                for piece in _word_chunks(item, kind):
                    yield f"data: {json.dumps(piece)}\n\n"
                    inflight.add_tokens(req, 1)
                    if delay:
                        await asyncio.sleep(delay)
            yield "data: [DONE]\n\n"
        finally:
            inflight.finish(req)

    return _gen()


def _sse(payloads: list[dict[str, Any]], req=None, *, kind: str = "chat") -> StreamingResponse:
    return StreamingResponse(_sse_events(payloads, req, kind=kind), media_type="text/event-stream")


@router.get("/models")
def list_unified_models() -> dict:
    _require_enabled()
    data = [_model_entry(item) for item in _active_instances()]
    seen = {entry["id"] for entry in data}
    for item in _remote_instances():
        entry = _model_entry(item)
        if entry["id"] in seen:
            continue
        seen.add(entry["id"])
        entry["owned_by"] = "anvil-worker"
        entry["worker_id"] = item.config.get("_cluster_worker")
        data.append(entry)
    return {"object": "list", "data": data}


def list_chat_models() -> dict:
    """Dashboard Chat picker: running chat servers only. /v1/models stays the full list."""
    payload = list_unified_models()
    known: dict[str, Any] = {}
    for item in list(_active_instances()) + list(_remote_instances()):
        known[str(getattr(item, "id", "") or "")] = item
        entry_id = str(_model_entry(item).get("id") or "")
        if entry_id:
            known.setdefault(entry_id, item)
    data = []
    for entry in payload.get("data") or []:
        runtime = known.get(str(entry.get("instance_id") or "")) or known.get(str(entry.get("id") or ""))
        if runtime is not None and not _chat_capable(runtime):
            continue
        data.append(entry)
    return {"object": "list", "data": data}


def _remote(request: Request) -> str:
    return request.client.host if request.client else ""


async def _direct_reply_response(runtime, body, reply: str, stream: bool, req):
    payload = {
        "id": "chatcmpl-anvil",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model") or getattr(runtime, "model_name", "") or "",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    from backend.plugins.chat_meta import finish_json, finish_sse

    payload = await finish_json(payload, runtime)
    if stream:
        async def events():
            chunk = _chat_chunk(payload)
            raw = [f"data: {json.dumps(chunk)}\n\n".encode(), b"data: [DONE]\n\n"]
            async for piece in finish_sse(raw, runtime):
                yield piece
            inflight.finish(req)

        return StreamingResponse(events(), media_type="text/event-stream")
    inflight.finish(req)
    return payload


def _chat_chunk(payload: dict[str, Any]) -> dict[str, Any]:
    message = ((payload.get("choices") or [{}])[0].get("message") or {})
    return {
        "id": payload.get("id"),
        "object": "chat.completion.chunk",
        "created": payload.get("created"),
        "model": payload.get("model"),
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": message.get("content") or ""}, "finish_reason": "stop"}],
    }


def _completion_chunk(payload: dict[str, Any]) -> dict[str, Any]:
    text = ((payload.get("choices") or [{}])[0].get("text") or "")
    return {
        "id": payload.get("id"),
        "object": "text_completion",
        "created": payload.get("created"),
        "model": payload.get("model"),
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
    }


async def _serve_emulated(runtime, kind: str, body: dict[str, Any], stream: bool, req):
    import asyncio

    if kind == "chat" and isinstance(body.get("messages"), list):
        from backend.plugins.hooks import apply_before_chat

        body = {**body, "messages": await apply_before_chat(body["messages"], runtime)}
        from backend.plugins.hooks import take_direct_reply

        reply = take_direct_reply()
        if reply is not None:
            return _chat_tab_headers(await _direct_reply_response(runtime, body, reply, stream, req))
        from backend.time_context import apply_chat_time

        body = apply_chat_time(runtime, body)
    inflight.attach(req, runtime)
    try:
        if kind == "chat":
            payload = await asyncio.to_thread(_emulated_chat, runtime, body)
        else:
            payload = await asyncio.to_thread(_emulated_completion, runtime, body)
    except BaseException:
        inflight.finish(req)
        raise
    if kind == "chat":
        from backend.plugins.chat_meta import finish_json, finish_sse

        payload = await finish_json(payload, runtime)
    if stream:
        chunk = _chat_chunk(payload) if kind == "chat" else _completion_chunk(payload)
        events = _sse_events([chunk], req, kind=kind)
        if kind == "chat":
            events = finish_sse(events, runtime)
        return _chat_tab_headers(events)
    inflight.set_tokens(req, int((payload.get("usage") or {}).get("completion_tokens") or 0))
    inflight.finish(req)
    return payload


async def _route(request: Request, kind: str):
    """Shared /v1/chat/completions + /v1/completions handler with dynamic switching."""
    _require_enabled()
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    path = "/chat/completions" if kind == "chat" else "/completions"
    use_plugin_tools = False
    if kind == "chat":
        try:  # v1.6.0: plugin tools (Settings > Plugins > Plugin tools on /v1)
            from backend.plugins import tools as plugin_tools

            use_plugin_tools = plugin_tools.wants_tools(body, request.headers)
        except Exception:  # noqa: BLE001
            use_plugin_tools = False
    overrides = switching.request_overrides(body, request.headers, _remote(request))
    stream = bool(body.get("stream"))
    if kind == "chat":
        from backend.plugins.chat_meta import begin_chat_request

        begin_chat_request(request, body, stream=stream)
    if kind == "chat":
        try:
            from backend.plugins.hooks import apply_route_model, note_route_server
            from backend.plugins.bridge import servers_status
            from backend.session_key import request_user, session_key

            session = session_key(headers=request.headers, body=body, user=request_user(request))
            chosen = await apply_route_model(body, request.headers, session, servers_status())
            if chosen:
                known = False
                try:
                    resolve_runtime(chosen)
                    known = True
                except Exception:  # noqa: BLE001
                    known = False
                if known:
                    body = {**body, "model": chosen}
                else:
                    append_log("WARN", "v1-router", "route_model", f"ignored unknown model {chosen}")
        except Exception as exc:  # noqa: BLE001
            append_log("WARN", "v1-router", "route_model", f"route_model skipped: {exc}")
    model = body.get("model")
    if switching.needs_swap(model, overrides):
        req = inflight.begin(f"/v1{path}", model=str(model or ""), client=overrides["client"], source=overrides["source"], stream=stream, state="swapping")

        async def _do_swap():
            result = await switching.switch_model(
                str(model), server_id=overrides["server_id"], ctx_size=overrides["ctx_size"], reason=f"/v1{path}", client=overrides["client"],
            )
            from backend.runner.manager import get_runtime

            return get_runtime(result["server"]["id"])

        if not stream:
            try:
                runtime = await _do_swap()
            except BaseException:
                inflight.finish(req)
                raise
            switching.touch(runtime.id)
            if runtime.emulated:
                return await _serve_emulated(runtime, kind, body, False, req)
            return await _proxy(runtime, path, body, stream=False, req=req)
        swap_events = _swap_then_stream(_do_swap, kind, path, body, req)
        if kind == "chat":
            from backend.plugins.chat_meta import finish_sse

            swap_events = finish_sse(swap_events, None)
        return _chat_tab_headers(StreamingResponse(swap_events, media_type="text/event-stream"))
    runtime = switching.serving_runtime(model, overrides["server_id"], None) if overrides["server_id"] else None
    runtime = runtime or resolve_runtime(model)
    if kind == "chat":
        try:
            from backend.kv_cache import restore_for_request
            from backend.session_key import request_user, session_key

            key = session_key(headers=request.headers, body=body, user=request_user(request))
            _kv_session.set(key)
            try:
                from backend.plugins.hooks import note_route_server

                note_route_server(key, str(runtime.id))
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass
    if getattr(runtime, "status", "") == "unloaded":
        from backend.runner.idle import ensure_loaded

        runtime = await ensure_loaded(runtime)
    if kind == "chat":
        try:
            from backend.kv_cache import restore_for_request
            from backend.second_slot import is_second_request

            if not is_second_request():
                body = await restore_for_request(runtime, body, _kv_session.get(), request)
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001
            pass
    switching.touch(runtime.id)
    if kind == "chat" and use_plugin_tools:
        return await _chat_with_plugin_tools(runtime, body, stream, overrides, request)
    req = inflight.begin(f"/v1{path}", model=str(model or runtime.model_name or ""), runtime=runtime, client=overrides["client"], source=overrides["source"], stream=stream)
    if runtime.emulated:
        result = await _serve_emulated(runtime, kind, body, stream, req)
        if stream:
            return _chat_tab_headers(StreamingResponse(result, media_type="text/event-stream"))
        return result
    return await _proxy(runtime, path, body, stream=stream, req=req)


async def _chat_with_plugin_tools(runtime, body: dict[str, Any], stream: bool, overrides: dict[str, Any], request: Request):
    """v1.6.0: run plugin tool calls inside Anvil, then answer (streamed as SSE if asked)."""
    from backend.plugins import tools as plugin_tools

    async def send(one: dict[str, Any]) -> dict[str, Any]:
        req = inflight.begin("/v1/chat/completions", model=str(one.get("model") or runtime.model_name or ""), runtime=runtime,
                             client=overrides["client"], source=overrides["source"], stream=False)
        if runtime.emulated:
            return await _serve_emulated(runtime, "chat", one, False, req)
        result = await _proxy(runtime, "/chat/completions", one, stream=False, req=req)
        return json.loads(bytes(result.body).decode("utf-8")) if hasattr(result, "body") else result

    from backend.plugins.chat_meta import finish_json, finish_sse, inner_chat

    with inner_chat():
        reply = await plugin_tools.run_chat_with_tools(body, send)
    reply = await finish_json(reply, runtime)
    if not stream:
        return _chat_tab_headers(JSONResponse(reply))
    chunk = _chat_chunk(reply)
    calls = (((reply.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")) or []
    if calls:  # the client's own tools: pass the calls on in stream form
        chunk["choices"][0]["delta"]["tool_calls"] = [{"index": i, **c} for i, c in enumerate(calls) if isinstance(c, dict)]
        chunk["choices"][0]["finish_reason"] = "tool_calls"
    return _chat_tab_headers(StreamingResponse(finish_sse(_sse_events([chunk], None, kind="chat"), runtime), media_type="text/event-stream"))


async def _swap_then_stream(do_swap, kind: str, path: str, body: dict[str, Any], req):
    """SSE generator: keepalive comments while the model swaps, then the real stream."""
    import asyncio

    keepalive = switching.get_settings()["keepalive_seconds"]
    task = asyncio.create_task(do_swap())
    finished = False
    try:
        yield ": anvil-swapping\n\n"
        while True:
            done, _ = await asyncio.wait({task}, timeout=keepalive)
            if done:
                break
            yield ": anvil-swapping\n\n"
        try:
            runtime = task.result()
        except HTTPException as exc:
            error = {"error": {"message": str(exc.detail), "type": "anvil_swap_failed", "code": exc.status_code}}
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"
            return
        except Exception as exc:  # noqa: BLE001
            error = {"error": {"message": f"Model swap failed: {exc}", "type": "anvil_swap_failed", "code": 500}}
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"
            return
        switching.touch(runtime.id)
        inflight.attach(req, runtime)
        try:
            from backend.plugins.chat_meta import current_state

            chat_state = current_state()
            if chat_state is not None:
                chat_state.server_id = str(getattr(runtime, "id", "") or "")
                chat_state.model = str(getattr(runtime, "model_name", "") or chat_state.model)
        except Exception:  # noqa: BLE001
            pass
        if kind == "chat" and isinstance(body.get("messages"), list):
            from backend.plugins.hooks import apply_before_chat, chat_was_shortened, take_direct_reply

            body = {**body, "messages": await apply_before_chat(body["messages"], runtime)}
            if chat_was_shortened():
                yield ": anvil-chat-shortened\n\n"
            reply = take_direct_reply()
            if reply is not None:
                payload = {
                    "id": "chatcmpl-anvil",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model") or getattr(runtime, "model_name", "") or "",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                }
                finished = True
                yield f"data: {json.dumps(_chat_chunk(payload))}\n\n"
                yield "data: [DONE]\n\n"
                inflight.finish(req)
                return
        if runtime.emulated:
            payload = await asyncio.to_thread(_emulated_chat if kind == "chat" else _emulated_completion, runtime, body)
            chunk = _chat_chunk(payload) if kind == "chat" else _completion_chunk(payload)
            finished = True
            async for piece in _sse_events([chunk], req, kind=kind):
                yield piece
            return
        if req is not None and getattr(req, "cancelled", False):
            return
        try:
            from backend.second_slot import pin_main

            body = await pin_main(runtime, body)
        except Exception:  # noqa: BLE001
            pass
        try:
            client, response = await _open_stream(runtime, path, body)
            _bind_upstream(req, client, response)
        except HTTPException as exc:
            error = {"error": {"message": str(exc.detail), "type": "upstream_error", "code": exc.status_code}}
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"
            return
        finished = True
        async for chunk in _relay(runtime, client, response, req):
            yield chunk
    finally:
        if not task.done():
            # The client went away mid-swap: let the swap finish in the background.
            pass
        if not finished:
            inflight.finish(req)


@router.post("/chat/completions")
async def unified_chat(request: Request):
    return await _route(request, "chat")


@router.post("/completions")
async def unified_completions(request: Request):
    return await _route(request, "completion")


class SwitchBody(BaseModel):
    model: str = Field(..., min_length=1, max_length=4096)
    server_id: str = Field(default="", max_length=80)
    ctx_size: int | None = Field(default=None, ge=256, le=1_048_576)
    gpu_layers: int | None = Field(default=None, ge=0, le=999)
    force: bool = False


@router.post("/anvil/switch")
async def anvil_switch(body: SwitchBody, request: Request):
    """Explicitly load a Library model (Pro). Waits for the model to be ready."""
    _require_enabled()
    client, _source = inflight.client_from_headers(request.headers, _remote(request))
    if body.server_id and not switching._SERVER_ID_RE.match(body.server_id):
        raise HTTPException(status_code=400, detail="Invalid server id.")
    return await switching.switch_model(
        body.model, server_id=body.server_id, ctx_size=body.ctx_size, gpu_layers=body.gpu_layers,
        reason="/v1/anvil/switch", client=client, force_reload=body.force,
    )


@router.get("/anvil/status")
def anvil_switch_status() -> dict:
    _require_enabled()
    settings = switching.get_settings()
    return {
        "enabled": settings["enabled"],
        "pro": settings["pro"],
        "instances": [
            {"id": item.id, "name": item.name, "model": item.model_name, "ctx_size": item.context, "status": item.status, "swapping": switching.is_swapping(item.id)}
            for item in running_servers()
        ],
        "inflight": inflight.active(),
    }


# --- v1.5.2: multi-modal OpenAI-compatible routes ---------------------------------------------
async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        body = {}
    return body if isinstance(body, dict) else {}


@router.get("/anvil/tools")
def anvil_plugin_tools() -> dict:
    """v1.6.0: tools offered by running plugins (OpenAI function format) and how /v1 uses them."""
    from backend.plugins import tools as plugin_tools

    items = plugin_tools.all_tools()
    return {"object": "list", "data": [t.openai() for t in items], "tools": [t.public() for t in items],
            "settings": plugin_tools.tool_settings()}


@router.post("/embeddings")
async def unified_embeddings(request: Request):
    _require_enabled()
    from backend.engines.runners import create_embeddings

    body = await _json_body(request)
    overrides = switching.request_overrides(body, request.headers, _remote(request))
    if switching.needs_swap(body.get("model"), overrides):
        await switching.switch_model(str(body.get("model")), server_id=overrides["server_id"], ctx_size=overrides["ctx_size"], reason="/v1/embeddings", client=overrides["client"])
    req = inflight.begin("/v1/embeddings", model=str(body.get("model") or ""), client=overrides["client"], source=overrides["source"])
    data: dict[str, Any] = {}
    try:
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="The client disconnected.")
        data = await create_embeddings(body)
        usage = data.get("usage") if isinstance(data, dict) else {}
        inflight.set_tokens(req, int((usage or {}).get("prompt_tokens") or (usage or {}).get("total_tokens") or 0))
    finally:
        inflight.finish(req)
    append_log("INFO", "v1-router", "embeddings", f"Routed /v1/embeddings ({len(data.get('data') or [])} input(s))")
    return JSONResponse(data)


def _api_prompt_mode(body: dict[str, Any]) -> str:
    """v1.5.7: Settings → Image Generation → "API prompt mode" (default Original), or a per-request
    ``prompt_mode`` ("original" / "enhanced"). Original sends the prompt unchanged, as before."""
    from backend.media import settings as media_settings

    requested = str(body.get("prompt_mode") or "").strip().lower()
    if requested in {"original", "enhanced"}:
        return requested
    return media_settings.get_settings()["api_prompt_mode"]


@router.get("/images/sizes")
def unified_image_sizes():
    """Supported image size presets for API clients."""
    _require_enabled()
    from backend.media import images as media_images

    return JSONResponse(media_images.sizes_payload())


@router.post("/images/generations")
async def unified_images(request: Request):
    _require_enabled()
    from backend.media import service

    body = await _json_body(request)
    mode = _api_prompt_mode(body)
    if service.has_source_image(body):
        mode = "original"  # img2img: never rewrite the edit instruction
    body.pop("prompt_mode", None)
    data = await service.generate(body, prompt_mode=mode, source="api")
    append_log("INFO", "v1-router", "image", f"Generated {len(data.get('data') or [])} image(s) at {data.get('size')} ({data.get('mode')}, prompt {mode})")
    return JSONResponse({k: v for k, v in data.items() if k in {"created", "data", "notice"}})  # v1.5.9: notice = video-model fallback


@router.post("/images/edits")
async def unified_image_edits(request: Request):
    """v1.5.7: img2img. OpenAI-style multipart (``image`` file + ``prompt`` [+ ``strength``,
    ``size``, ``n``, ``steps``, ``seed``, ``negative_prompt``, ``image_mode``]) or JSON with
    ``image`` as a data URL / base64. Uses stable-diffusion.cpp ``--init-img`` + ``--strength``
    (``--ref-image`` for edit models such as Qwen-Image-Edit / Kontext). Optional ``cfg_scale``,
    ``sampler``, ``clip_skip`` and ``negative_prompt`` are passed through. The edit prompt is
    never rewritten. With no ``size``, the output keeps the source picture's aspect ratio."""
    _require_enabled()
    from backend.engines.runners import parse_multipart
    from backend.media import images as media_images
    from backend.media import service

    ctype = request.headers.get("content-type") or ""
    raw = await request.body()
    if len(raw) > media_images.MAX_INIT_IMAGE_BYTES * 2:
        raise HTTPException(status_code=413, detail="Request too large (20 MB image max).")
    if ctype.lower().startswith("multipart/form-data"):
        fields, files = parse_multipart(ctype, raw)
        image = files.get("image") or files.get("image[]") or files.get("init_image")
        if not image:
            raise HTTPException(status_code=400, detail="Send the source picture as an 'image' file.")
        body: dict[str, Any] = {key: value for key, value in fields.items()}
        body["_init_image_bytes"] = image[1]
        for key in ("n", "steps", "seed", "clip_skip"):
            if body.get(key) not in (None, ""):
                try:
                    body[key] = int(body[key])
                except ValueError:
                    raise HTTPException(status_code=400, detail=f"{key} must be a whole number.") from None
        for key in ("strength", "cfg_scale"):
            if body.get(key) not in (None, ""):
                try:
                    body[key] = float(body[key])
                except ValueError:
                    raise HTTPException(status_code=400, detail=f"{key} must be a number.") from None
    else:
        try:
            import json as _json

            body = _json.loads(raw or b"{}")
        except ValueError:
            raise HTTPException(status_code=400, detail="Send multipart/form-data or JSON.") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Send multipart/form-data or JSON.")
        if not (body.get("image") or body.get("init_image")):
            raise HTTPException(status_code=400, detail="image is required (data URL or base64).")
    # v1.8.1a: img2img never runs prompt enhancement, even when API prompt mode is Enhanced.
    body.pop("prompt_mode", None)
    body.pop("mask", None)
    data = await service.generate(body, prompt_mode="original", source="api")
    append_log("INFO", "v1-router", "image", f"Edited {len(data.get('data') or [])} image(s) at {data.get('size')} ({data.get('mode')})")
    payload = {k: v for k, v in data.items() if k in {"created", "data", "notice"}}  # v1.5.9: notice = video-model fallback
    revised = data.get("prompt") or ((data.get("data") or [{}])[0] or {}).get("revised_prompt")
    if revised:
        payload["revised_prompt"] = revised
    if data.get("strength") is not None:
        payload["strength"] = data["strength"]
    return JSONResponse(payload)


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
    from backend.media import service

    service.save_audio(audio, media, text=str(body.get("input") or ""), voice=body.get("voice"), source="api")
    return speech_response(audio, media)


def _match_inference_path(pattern: str, actual: str) -> dict[str, str] | None:
    want = [part for part in str(pattern or "").split("/") if part]
    got = [part for part in str(actual or "").split("/") if part]
    if len(want) != len(got):
        return None
    params: dict[str, str] = {}
    for left, right in zip(want, got):
        if left.startswith("{") and left.endswith("}") and len(left) > 2:
            params[left[1:-1]] = right
        elif left != right:
            return None
    return params


@router.api_route("/plugins/{plugin_id}/{path:path}", methods=["GET", "POST", "PATCH", "PUT", "DELETE"])
async def plugin_inference_route(plugin_id: str, path: str, request: Request):
    _require_enabled()
    from backend.plugins.manager import get_manager
    from backend.session_key import request_user

    clean = str(path or "").strip().strip("/")
    rec = get_manager().records.get(plugin_id)
    ctx = getattr(rec, "ctx", None) if rec is not None else None
    routes = getattr(ctx, "_inference_routes", []) if ctx is not None else []
    if isinstance(routes, dict):
        routes = [{"path": key, "methods": ["GET"], "handler": value} for key, value in routes.items()]
    handler = None
    path_params: dict[str, str] = {}
    path_seen = False
    if getattr(rec, "state", "") == "running":
        for route in routes:
            matched = _match_inference_path(str(route.get("path") or ""), clean)
            if matched is None:
                continue
            path_seen = True
            if request.method.upper() in {str(item).upper() for item in (route.get("methods") or [])}:
                handler = route.get("handler")
                path_params = matched
                break
    if handler is None:
        if path_seen:
            raise HTTPException(status_code=405, detail="That plugin route does not allow this method.")
        raise HTTPException(status_code=404, detail="That plugin route is not available.")
    owner = request_user(request)
    request.state.owner_scope = owner
    body = None
    if request.method.upper() != "GET":
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw)
            except (TypeError, ValueError, json.JSONDecodeError):
                return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)
    offered = {
        "owner_scope": owner,
        "query": dict(request.query_params),
        "request": request,
        "body": body,
        "path_params": path_params,
    }
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        signature = None
    if signature is None or any(item.kind == inspect.Parameter.VAR_KEYWORD for item in signature.parameters.values()):
        kwargs = offered
    else:
        kwargs = {name: value for name, value in offered.items() if name in signature.parameters}
    result = handler(**kwargs)
    if inspect.isawaitable(result):
        result = await result
    if isinstance(result, Response):
        return result
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return JSONResponse(result[1], status_code=int(result[0]))
    if isinstance(result, dict):
        return JSONResponse(result)
    return result


@router.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def unified_fallback(full_path: str):
    if not unified_router_enabled():
        raise _disabled()
    raise HTTPException(status_code=404, detail="That /v1 route is not supported.")


# v1.8.0l: dashboard Chat tab. Same handlers as /v1, without an inference API key.
# Session auth is the AuthGuardMiddleware gate used by every other /api/* route.
dashboard_chat_router = APIRouter(tags=["dashboard-chat"])


@dashboard_chat_router.get("/api/chat/models")
def dashboard_chat_models() -> dict:
    token = _dashboard_chat.set(True)
    try:
        return list_chat_models()
    finally:
        _dashboard_chat.reset(token)


@dashboard_chat_router.post("/api/chat/completions")
async def dashboard_chat_completions(request: Request):
    token = _dashboard_chat.set(True)
    try:
        return await unified_chat(request)
    except HTTPException as exc:
        from backend.plugins.hooks import chat_slot_count

        headers = dict(exc.headers or {})
        headers["X-Anvil-Parallel-Slots"] = str(chat_slot_count())
        raise HTTPException(status_code=exc.status_code, detail=exc.detail, headers=headers) from None
    finally:
        _dashboard_chat.reset(token)
