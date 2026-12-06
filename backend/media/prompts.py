"""Helpers for image prompts used by every Anvil image path (/v1, test box, Open WebUI)."""

from __future__ import annotations

import re
from typing import Any

# Longer flags first so --neg does not eat --negative_prompt.
_FLAG_RE = re.compile(
    r"(?:"
    r"--negative[_-]prompt\s+|"
    r"-negative[_-]prompt\s+|"
    r"--neg(?![\w-])\s+|"
    r"negative_prompt\s*:\s*"
    r")",
    re.IGNORECASE,
)
# The negative value ends at the next CLI-style flag (space + -foo / --foo).
_NEXT_FLAG_RE = re.compile(r"\s+--?[A-Za-z][\w-]*")
_SPACE_RE = re.compile(r"\s+")


def split_negative_prompt(prompt: str) -> tuple[str, str]:
    """Split ``-negative_prompt`` (and aliases) out of a prompt string.

    Returns ``(positive, negative)``. If no flag is present, the original prompt
    is returned unchanged (aside from surrounding whitespace) and the negative
    is empty.
    """
    text = str(prompt or "")
    match = _FLAG_RE.search(text)
    if not match:
        return text.strip(), ""
    rest = text[match.end() :]
    next_flag = _NEXT_FLAG_RE.search(rest)
    if next_flag:
        negative = rest[: next_flag.start()].strip()
        remainder = rest[next_flag.start() :]
    else:
        negative = rest.strip()
        remainder = ""
    positive = f"{text[: match.start()]}{remainder}"
    positive = _SPACE_RE.sub(" ", positive).strip()
    return positive, negative


def apply_negative_prompt(body: dict[str, Any]) -> dict[str, Any]:
    """Strip an inline negative-prompt flag from ``body['prompt']``.

    An explicit ``negative_prompt`` field (including an empty string) wins over
    the parsed value; the flag is still removed from the positive prompt.
    """
    out = dict(body)
    positive, parsed = split_negative_prompt(str(out.get("prompt") or ""))
    out["prompt"] = positive
    if "negative_prompt" in out and out.get("negative_prompt") is not None:
        return out
    if parsed:
        out["negative_prompt"] = parsed
    return out


PONY_QUALITY_TAGS = "score_9, score_8_up, score_7_up"
PONY_NEGATIVE_TAGS = "score_6, score_5, score_4"
_PONY_MODEL_RE = re.compile(r"pony", re.IGNORECASE)


def is_pony_model(name: str) -> bool:
    return bool(_PONY_MODEL_RE.search(str(name or "")))


def _already_has_tags(text: str, tags: str) -> bool:
    lowered = str(text or "").lower()
    if not lowered.strip():
        return False
    parts = [part.strip().lower() for part in tags.split(",") if part.strip()]
    return bool(parts) and all(part in lowered for part in parts)


def apply_pony_quality_tags(body: dict[str, Any], model_name: str = "", *, enabled: bool = True) -> dict[str, Any]:
    """Prepend Pony quality tags and append the usual negative score tags when needed.

    A case-insensitive ``pony`` match on the model name (CyberRealistic Pony and
    other Pony models) is enough. Existing tags are left alone. ``enabled`` is
    the Settings toggle (default on).
    """
    out = dict(body)
    if not enabled:
        return out
    name = str(model_name or out.get("model") or "")
    if not is_pony_model(name):
        return out
    prompt = str(out.get("prompt") or "")
    if prompt and not _already_has_tags(prompt, PONY_QUALITY_TAGS):
        out["prompt"] = f"{PONY_QUALITY_TAGS}, {prompt.lstrip()}"
    negative = str(out.get("negative_prompt") or "")
    if not _already_has_tags(negative, PONY_NEGATIVE_TAGS):
        if negative.strip():
            prefix = negative.rstrip()
            if not prefix.endswith(","):
                prefix += ","
            out["negative_prompt"] = f"{prefix} {PONY_NEGATIVE_TAGS}"
        else:
            out["negative_prompt"] = PONY_NEGATIVE_TAGS
    return out
