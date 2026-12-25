"""The single Free/Pro feature gate.

Licensing is always on. The tier comes only from a valid licence key stored on this machine
(see ``store.licence_status``); there is no switch, setting or environment variable that picks a
tier. With no key, or an expired / wrong-machine / deregistered one, the install is Free. Free is
fully usable: gating only ever *hides or refuses Pro extras*, it never blocks the app or touches data.

Backend code calls ``feature_allowed("name")`` / ``require_feature("name")``. The frontend gets the
same answers from ``GET /api/license`` (the ``features`` map) and reads them through
``featureAllowed("name")`` in app.js, so there is one list (``FEATURES`` below).
"""

from __future__ import annotations

from fastapi import HTTPException

from backend.licensing import store

# name -> what it needs ("pro") and a label for messages.
FEATURES: dict[str, dict] = {
    "multi_server":        {"needs": "pro", "label": "Multiple concurrent servers"},
    "unlimited_instances": {"needs": "pro", "label": "Unlimited saved instances"},
    "standby_models":      {"needs": "pro", "label": "Standby / fallback models"},
    "failover":            {"needs": "pro", "label": "Automatic failover"},
    "multi_gpu":           {"needs": "pro", "label": "Multi-GPU pinning and tensor split"},
    "dynamic_switching":   {"needs": "pro", "label": "Dynamic model switching"},
    "cluster_control":     {"needs": "pro", "label": "Cluster Control"},
    "token_tracking":      {"needs": "pro", "label": "Token usage tracking"},
}


def effective_tier() -> str:
    try:
        return store.licence_status()["tier_granted"]
    except Exception:  # noqa: BLE001  # a licensing bug must never lock anyone out of Free
        return "free"


def _allowed(name: str, tier: str) -> bool:
    spec = FEATURES.get(name)
    if spec is None:
        raise KeyError(f"unknown feature {name!r}")
    return spec["needs"] == "free" or tier == "pro"


def feature_allowed(name: str) -> bool:
    return _allowed(name, effective_tier())


def features_map(tier: str | None = None) -> dict[str, bool]:
    tier = tier or effective_tier()
    return {name: _allowed(name, tier) for name in FEATURES}


def require_feature(name: str) -> None:
    if not feature_allowed(name):
        raise HTTPException(status_code=403, detail=f"{FEATURES[name]['label']} is a Pro feature.")


def license_payload() -> dict:
    """Shape served by GET /api/license."""
    try:
        status = store.licence_status()
    except Exception as exc:  # noqa: BLE001
        status = {"state": "invalid", "tier_granted": "free", "trial": False, "has_key": False,
                  "machine_code": "", "message": f"Licence check failed: {exc}", "days_left": None,
                  "expires": 0, "deregistered": None}
    tier = status["tier_granted"]
    try:
        from backend.licensing.watch import current_notice

        notice = current_notice(status)
    except Exception:  # noqa: BLE001
        notice = None
    return {
        "tier": tier,
        "features": features_map(tier),
        "mode": "licence",
        "licence": status,
        "badge": _badge(tier, status),
        # v1.6.0: expiry warning / "licence ended" banner text (None when nothing to say).
        "notice": notice,
        "ever_licensed": store.ever_licensed(),
    }


def _badge(tier: str, status: dict) -> str:
    if tier == "pro" and status.get("state") == "trial":
        n = status.get("days_left")
        return f"TRIAL \u00b7 {n}d left" if n is not None else "TRIAL"
    return tier.upper()
