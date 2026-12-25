"""v1.5.7: image generation with prompt modes and saving to Generated content."""

from __future__ import annotations

import base64
from typing import Any

from backend.media import generated
from backend.media import settings as media_settings

RENDER_MODES = ("original", "enhanced", "advanced")


def has_source_image(body: dict[str, Any] | None) -> bool:
    """True when the request is img2img / edit (init image, data URL, or raw bytes)."""
    if not isinstance(body, dict):
        return False
    return bool(body.get("_init_image_bytes") or body.get("init_image") or body.get("image"))


async def generate(
    body: dict[str, Any], *, prompt_mode: str = "original", source: str = "test", save: bool | None = None
) -> dict[str, Any]:
    """Render images for ``body``.

    * ``original`` — the prompt is sent unchanged (default; API callers are unaffected).
    * ``enhanced`` — the loaded chat model rewrites the prompt first (txt2img only).
    * ``advanced`` — the caller already reviewed/edited an enhanced prompt, so it is sent as is
      (``original_prompt`` in the body is kept for the record).

    img2img / edits always keep the user's prompt: the chat model never sees the source
    picture, so a rewrite would invent a new scene instead of editing the photo.
    """
    from backend.engines.runners import generate_images
    from backend.media import enhance
    from backend.media.prompts import apply_negative_prompt

    body = apply_negative_prompt(dict(body))
    cfg = media_settings.get_settings()
    if not str(body.get("model") or "").strip():
        if has_source_image(body):
            chosen = str(cfg.get("img2img_model") or "").strip() or str(cfg.get("txt2img_model") or "").strip()
        else:
            chosen = str(cfg.get("txt2img_model") or "").strip()
        if chosen:
            body["model"] = chosen
    mode = str(prompt_mode or "original").strip().lower()
    if mode not in RENDER_MODES:
        mode = "original"
    if not cfg["enhance_enabled"]:
        mode = "original"
    if has_source_image(body):
        mode = "original"
    prompt = str(body.get("prompt") or "").strip()
    original = str(body.get("original_prompt") or prompt).strip()
    info = None
    if mode == "enhanced" and prompt:
        prompt, info = await enhance.apply_mode(prompt, "enhanced")
        original = info["original"] if info else original
    payload = {key: value for key, value in body.items() if key not in {"prompt_mode", "original_prompt"}}
    payload["prompt"] = prompt
    payload["_anvil_source"] = source
    result = await generate_images(payload)
    result["prompt_mode"] = mode
    result["prompt"] = prompt
    if mode != "original":
        result["original_prompt"] = original
    if info:
        result["enhance_model"] = info.get("model")
        result["enhance_seconds"] = info.get("elapsed_seconds")
    should_save = cfg["save_generated"] if save is None else save
    if source != "test":
        should_save = should_save and cfg["save_api_generated"]
    if should_save and not result.get("saved"):
        saved = []
        for item in result.get("data") or []:
            b64 = item.get("b64_json") or str(item.get("url") or "").split("base64,", 1)[-1]
            if not b64:
                continue
            try:
                data = base64.b64decode(b64)
            except ValueError:
                continue
            record = generated.save_safely(
                "images", data, ext="png", label=original or prompt,
                meta={"prompt": prompt, "original_prompt": original if mode != "original" else "", "model": result.get("model"),
                      "size": result.get("size"), "steps": result.get("steps"), "seed": result.get("seed"),
                      "mode": result.get("mode"), "strength": result.get("strength"), "source": source},
            )
            if record:
                saved.append(record["url"])
        result["saved"] = saved
    return result


def save_audio(audio: bytes, media: str, *, text: str, voice: str | None, source: str) -> dict[str, Any] | None:
    cfg = media_settings.get_settings()
    if not cfg["save_generated"] or (source != "test" and not cfg["save_api_generated"]):
        return None
    ext = {"audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/flac": "flac", "audio/opus": "opus", "audio/aac": "aac"}.get(media, "wav")
    return generated.save_safely("audio", audio, ext=ext, label=text[:60], meta={"prompt": text[:2000], "voice": voice or "", "source": source})
