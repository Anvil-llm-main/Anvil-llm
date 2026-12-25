"""v1.5.6: update channels.

* llama.cpp core: ``stable`` follows llama.cpp's latest non-prerelease (``vX.Y.Z``, which points at
  a ``bNNNN`` build through ``nightly-tag.txt``); ``nightly`` follows the newest ``bNNNN`` build.
* Anvil-LLM: ``stable`` follows the ``main`` branch (or the ``anvil_update_branch`` setting);
  ``beta`` follows the ``beta`` branch (``anvil_beta_branch`` setting).

The update checks, the in-app updater and the auto-update scheduler all read these, so
switching a channel changes what "Check for updates" and "Update now" install.
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, Field

from backend import config

LLAMA_CHANNELS = ("stable", "nightly")
ANVIL_CHANNELS = ("stable", "beta")
DEFAULT_BETA_BRANCH = "beta"
_BRANCH_RE = re.compile(r"[A-Za-z0-9_./-]{1,100}")


def llama_channel() -> str:
    value = str(config.get_setting("llama_update_channel", "stable") or "stable").lower()
    return value if value in LLAMA_CHANNELS else "stable"


def anvil_channel() -> str:
    value = str(config.get_setting("anvil_update_channel", "stable") or "stable").lower()
    return value if value in ANVIL_CHANNELS else "stable"


def beta_branch() -> str:
    value = str(config.get_setting("anvil_beta_branch", DEFAULT_BETA_BRANCH) or DEFAULT_BETA_BRANCH)
    return value if _BRANCH_RE.fullmatch(value) else DEFAULT_BETA_BRANCH


def get_channels() -> dict[str, Any]:
    return {
        "llama": llama_channel(),
        "anvil": anvil_channel(),
        "beta_branch": beta_branch(),
        "options": {"llama": list(LLAMA_CHANNELS), "anvil": list(ANVIL_CHANNELS)},
    }


class ChannelsBody(BaseModel):
    llama: str | None = Field(default=None, max_length=10)
    anvil: str | None = Field(default=None, max_length=10)


def set_channels(body: ChannelsBody) -> dict[str, Any]:
    changed: list[str] = []
    if body.llama is not None:
        value = body.llama.strip().lower()
        if value not in LLAMA_CHANNELS:
            raise HTTPException(status_code=400, detail="llama.cpp channel must be stable or nightly.")
        if value != llama_channel():
            config.set_setting("llama_update_channel", value)
            changed.append("llama")
    if body.anvil is not None:
        value = body.anvil.strip().lower()
        if value not in ANVIL_CHANNELS:
            raise HTTPException(status_code=400, detail="Anvil-LLM channel must be stable or beta.")
        if value != anvil_channel():
            config.set_setting("anvil_update_channel", value)
            changed.append("anvil")
    if changed:
        _forget_cached_checks(changed)
    return {**get_channels(), "changed": changed}


def _forget_cached_checks(changed: list[str]) -> None:
    """A cached 'latest version' belongs to the old channel: drop it so the next check is fresh."""
    try:
        if "anvil" in changed:
            from backend.updater import anvil

            cache = anvil._read_cache()
            cache.pop("anvil", None)
            anvil._write_cache(cache)
            try:
                from backend.plugins import catalog

                catalog.invalidate()
            except Exception:  # noqa: BLE001
                pass
        if "llama" in changed:
            from backend.updater import core

            core._paths()["cache"].unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass
