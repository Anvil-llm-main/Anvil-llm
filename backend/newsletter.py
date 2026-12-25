"""Optional newsletter signup. Offline until the user presses Sign up.

The backend POSTs only the email address. Machine code, version and host details are never sent.
"""

from __future__ import annotations

import re

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import __version__
from backend.config import get_setting, set_setting

router = APIRouter(prefix="/api/newsletter", tags=["newsletter"])

SUBSCRIBE_URL = "https://anvil-llm.com/api/subscribe"
DISMISS_KEY = "newsletter_dismissed"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class SubscribeBody(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


def _dismissed() -> bool:
    raw = (get_setting(DISMISS_KEY, "") or "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    # v1.9 part 1 stored the version string; treat any previous dismiss as permanent.
    return bool(raw)


@router.get("")
def newsletter_status() -> dict:
    dismissed = _dismissed()
    return {
        "show": not dismissed,
        "dismissed": dismissed,
        "version": __version__,
        "heading": "Get Anvil news by email",
    }


@router.post("/dismiss")
def newsletter_dismiss() -> dict:
    set_setting(DISMISS_KEY, "true")
    return newsletter_status()


@router.post("/reopen")
def newsletter_reopen() -> dict:
    set_setting(DISMISS_KEY, "")
    status = newsletter_status()
    status["show"] = True
    return status


@router.post("/subscribe")
def newsletter_subscribe(body: SubscribeBody) -> dict:
    email = body.email.strip()
    if not EMAIL_RE.fullmatch(email):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    payload = {"email": email, "website": "", "source": "app"}
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.post(SUBSCRIBE_URL, json=payload)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="That didn't go through. Please try again.") from exc
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail="That didn't go through. Please try again.")
    set_setting(DISMISS_KEY, "true")
    return {"ok": True, "message": "Check your inbox and click the link to confirm."}
