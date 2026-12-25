"""v1.5.7: rewrite a short image idea into a detailed Stable Diffusion prompt with the loaded chat model.

The chat model is whichever llama-server is running (embedding-only servers are skipped), or the
server named in Settings (``media_enhance_model``). Nothing is sent to the internet.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

ENHANCE_TIMEOUT = 120.0
MAX_PROMPT_CHARS = 4000
MAX_ENHANCED_CHARS = 1500

SYSTEM_PROMPT = (
    "You write prompts for Stable Diffusion style image models. Rewrite the user's idea as ONE "
    "detailed image prompt: the main subject first, then setting, composition and camera or art "
    "style, lighting, colours, mood and quality tags, as comma-separated phrases. Keep every "
    "detail the user asked for and do not add text, logos or extra people they did not ask for. "
    "Stay under 120 words. Reply with the prompt only: no title, no quotes, no explanation."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREFIX_RE = re.compile(r"^\s*(?:\*\*)?(?:enhanced\s+|improved\s+|stable\s+diffusion\s+|image\s+)?prompt(?:\*\*)?\s*[:\-–]\s*", re.I)


def chat_runtimes() -> list:
    """Running chat (non-embedding) llama-servers."""
    from backend.engines.runners import embedding_runtimes
    from backend.runner.manager import running_servers

    embed_ids = {item.id for item in embedding_runtimes()}
    return [item for item in running_servers() if item.status == "running" and item.id not in embed_ids]


def pick_runtime(preferred: str = ""):
    candidates = chat_runtimes()
    if not candidates:
        raise HTTPException(
            status_code=503,
            detail="Prompt enhancement needs a chat model — start an LLM server (Servers tab) and try again, or switch the prompt mode to Original.",
        )
    needle = str(preferred or "").strip()
    if needle:
        for item in candidates:
            names = {item.id, item.name, item.model_name, str(item.model or ""), Path(str(item.model or "")).name, Path(str(item.model or "")).stem}
            if needle in {name for name in names if name}:
                return item
    return candidates[0]


def clean_output(text: str, fallback: str) -> str:
    """Strip reasoning blocks, labels, quotes and markdown from the model reply."""
    out = _THINK_RE.sub("", str(text or ""))
    if "</think>" in out.lower():  # reasoning without an opening tag
        out = re.split(r"</think>", out, flags=re.I)[-1]
    lines = [line.strip() for line in out.strip().splitlines() if line.strip()]
    # Prefer the first substantial line (models sometimes add an explanation after a blank line).
    out = lines[0] if lines else ""
    if len(lines) > 1 and len(out) < 25:
        out = " ".join(lines[:3])
    out = _PREFIX_RE.sub("", out).strip()
    out = out.strip("`*_ ").strip().strip('"“”\'').strip()
    out = re.sub(r"\s+", " ", out)[:MAX_ENHANCED_CHARS].strip()
    return out or fallback


async def _chat(runtime, messages: list[dict[str, str]]) -> str:
    """One non-streaming chat completion against a running llama-server."""
    from backend.runner.router import _base_url, _headers_for

    if getattr(runtime, "emulated", False):
        # Dev emulator: deterministic expansion so the UI flow can be exercised without a model.
        idea = messages[-1]["content"]
        return f"{idea}, highly detailed, cinematic lighting, sharp focus, rich colours, 35mm photograph"
    body = {
        "model": runtime.model_name or Path(str(runtime.model or "")).name,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 400,
        "stream": False,
        # Qwen3-style templates: skip the thinking block, we only want the prompt.
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_budget": 0,
    }
    headers = {"Content-Type": "application/json", **_headers_for(runtime)}
    try:
        from backend.voice_slot import prepare as prepare_voice

        body = await prepare_voice(runtime, "/chat/completions", body)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        pass
    try:
        async with httpx.AsyncClient(timeout=ENHANCE_TIMEOUT) as client:
            response = await client.post(f"{_base_url(runtime)}/chat/completions", json=body, headers=headers)
            if response.status_code >= 400 and "reasoning_budget" in body:
                # Older llama-server builds ignore unknown fields; a hard 400 gets one retry
                # with only the template kwarg so non-thinking models keep working.
                retry = dict(body)
                retry.pop("reasoning_budget", None)
                response = await client.post(f"{_base_url(runtime)}/chat/completions", json=retry, headers=headers)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="The chat model took too long to rewrite the prompt.") from None
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach the chat model: {exc}") from exc
    finally:
        try:
            from backend.voice_slot import release as release_voice

            release_voice(runtime)
        except Exception:  # noqa: BLE001
            pass
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"The chat model returned an error: {response.text[:300]}")
    try:
        choice = (response.json().get("choices") or [{}])[0]
    except ValueError:
        raise HTTPException(status_code=502, detail="The chat model sent an unreadable reply.") from None
    message = choice.get("message") or {}
    return str(message.get("content") or choice.get("text") or "")


async def enhance_prompt(prompt: str, *, model: str = "") -> dict[str, Any]:
    """Return ``{"original", "prompt", "model", "server", "elapsed_seconds"}``."""
    from backend.media import settings as media_settings

    original = str(prompt or "").strip()[:MAX_PROMPT_CHARS]
    if not original:
        raise HTTPException(status_code=400, detail="prompt is required.")
    cfg = media_settings.get_settings()
    if not cfg["enhance_enabled"]:
        raise HTTPException(status_code=409, detail="Prompt enhancement is switched off (Image Generation → Prompt enhancement).")
    runtime = pick_runtime(model or cfg["enhance_model"])
    started = time.perf_counter()
    reply = await _chat(runtime, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": original}])
    return {
        "original": original,
        "prompt": clean_output(reply, original),
        "model": runtime.model_name or Path(str(runtime.model or "")).name,
        "server": runtime.id,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


async def apply_mode(prompt: str, mode: str) -> tuple[str, dict[str, Any] | None]:
    """Prompt to render for a prompt mode. ``original`` (or enhancement off) returns it unchanged."""
    from backend.media import settings as media_settings

    mode = str(mode or "original").strip().lower()
    if mode not in {"enhanced", "advanced"} or not media_settings.get_settings()["enhance_enabled"]:
        return prompt, None
    info = await enhance_prompt(prompt)
    return info["prompt"], info
