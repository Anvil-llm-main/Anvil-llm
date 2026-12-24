"""Where the licence key lives (data dir) and what state it puts this install in.

Nothing here ever deletes user data. A missing, wrong-machine, expired, damaged or deregistered key
simply means "Free"; the models, settings and servers are untouched.

Files in the data directory:
  licence.key            the activated key text
  licence-deregistered.json   tombstone left after "Deregister this machine" (keeps the code so it can be shown again)
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from backend.licensing import deregistration, keys

KEY_FILENAME = "licence.key"
TOMBSTONE_FILENAME = "licence-deregistered.json"
DAY = 86400


def _dir() -> Path:
    from backend import config

    return Path(config.DATA_DIR)


def key_path() -> Path:
    return _dir() / KEY_FILENAME


def tombstone_path() -> Path:
    return _dir() / TOMBSTONE_FILENAME


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _ever_path() -> Path:
    return key_path().with_name("ever_licensed")


def mark_ever_licensed() -> None:
    from backend.config import set_setting

    set_setting("ever_licensed", "true")
    try:
        _ever_path().write_text("1", encoding="utf-8")
    except OSError:
        pass


def ever_licensed() -> bool:
    from backend.config import get_setting

    if (get_setting("ever_licensed", "") or "").strip().lower() in {"1", "true", "yes"}:
        return True
    if key_path().is_file() and read_key():
        mark_ever_licensed()
        return True
    return _ever_path().is_file()


def read_key() -> str:
    try:
        return key_path().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _machine_code_or_empty() -> str:
    try:
        return keys.machine_code()
    except Exception:  # noqa: BLE001
        return ""


def _days_left(expires: int, now: int) -> int | None:
    if not expires:
        return None
    return max(0, math.ceil((expires - now) / DAY))


def _plural(n: int) -> str:
    return f"{n} day{'s' if n != 1 else ''}"


def _describe(result: keys.VerifyResult, now: int) -> dict:
    lic = result.licence
    info: dict = {
        "licence_id": lic.licence_id if lic else "",
        "issued": lic.issued if lic else 0,
        "expires": lic.expires if lic else 0,
        "days_left": _days_left(lic.expires, now) if lic else None,
        "trial": bool(lic and lic.is_trial),
        "tier_granted": "free",
        "transfers_left": None,
        "transfers_label": "",
    }
    if lic and not lic.is_trial:
        if lic.transfers_present:
            n = int(lic.transfers_left or 0)
            info["transfers_left"] = n
            info["transfers_label"] = f"{n} transfer{'s' if n != 1 else ''} left"
        else:
            info["transfers_label"] = "Up to 15 transfers a year"
    if result.ok and lic:
        info["tier_granted"] = lic.tier
        info["state"] = "trial" if lic.is_trial else "active"
        n = info["days_left"]
        if lic.is_trial:
            info["message"] = f"Trial, {_plural(n)} left." if n is not None else "Trial."
        elif lic.expires:
            info["message"] = f"Pro licence, {_plural(n)} left."
        else:
            info["message"] = "Pro licence, no expiry."
    elif result.state == "expired":
        info["state"] = "expired"
        info["message"] = ("Trial expired. You're on Free. Nothing was deleted." if info["trial"]
                           else "Licence expired. You're on Free. Nothing was deleted.")
    elif result.state == "wrong_machine":
        info["state"] = "wrong_machine"
        info["message"] = result.reason + " Ask for a reissue using the machine code above."
    else:
        info["state"] = "invalid"
        info["message"] = result.reason
    return info


def licence_status(now: int | None = None, hwid: str | None = None) -> dict:
    """State of the stored key."""
    t = int(time.time()) if now is None else int(now)
    text = read_key()
    tomb = _read_json(tombstone_path())
    base = {
        "machine_code": hwid or _machine_code_or_empty(),
        "has_key": bool(text),
        "deregistered": ({"at": tomb.get("at", 0), "licence_id": tomb.get("licence_id", ""), "code": tomb.get("code", "")}
                         if tomb else None),
    }
    if not text:
        msg = ("This machine was deregistered. You're on Free. Paste the code below on the transfer page."
               if tomb else "No licence key. You're on Free.")
        return {**base, "state": "deregistered" if tomb else "none", "tier_granted": "free", "trial": False,
                "expires": 0, "days_left": None, "licence_id": "", "issued": 0, "message": msg,
                "transfers_left": None, "transfers_label": ""}
    result = keys.verify_key(text, hwid=hwid, now=t)
    return {**base, **_describe(result, t)}


def activate_key(text: str, now: int | None = None, hwid: str | None = None) -> dict:
    """Verify, then store.

    Raises keys.LicenceError (message is user-readable) if the key does not verify.
    """
    t = int(time.time()) if now is None else int(now)
    result = keys.verify_key(text, hwid=hwid, now=t)
    if not result.ok:
        raise keys.LicenceError(result.reason)
    lic = result.licence
    tomb = _read_json(tombstone_path())
    if tomb and tomb.get("licence_id") == lic.licence_id:
        raise keys.LicenceError(
            "This licence was deregistered on this machine. Ask the seller for a new key if you want to use it here again."
        )
    s = keys.b32encode(keys.parse_key(text))
    canonical = keys.PREFIX + "-" + "-".join(s[i:i + 6] for i in range(0, len(s), 6))
    _write_private(key_path(), canonical + "\n")
    mark_ever_licensed()
    _unlink(tombstone_path())  # a new, different licence supersedes an old deregistration notice
    return licence_status(now=t, hwid=hwid)


def remove_key() -> dict:
    """Forget the key on this machine without issuing a deregistration code (no proof for the seller)."""
    _unlink(key_path())
    return licence_status()


def deregister_machine(now: int | None = None, hwid: str | None = None) -> dict:
    """Release this machine's licence: build the deregistration code, then delete the key.

    Returns {"code", "licence_id", "at"}. Raises keys.LicenceError when there is nothing valid to deregister.
    """
    t = int(time.time()) if now is None else int(now)
    text = read_key()
    if not text:
        raise keys.LicenceError("There is no licence key on this machine to deregister.")
    result = keys.verify_key(text, hwid=hwid, now=t)
    if result.state == "expired":
        raise keys.LicenceError("This licence has already expired, so there is nothing to move. Use Remove key instead.")
    if not result.ok:
        raise keys.LicenceError(f"This key can't be deregistered here: {result.reason}")
    code = deregistration.make_code(text, now=t)
    # Tombstone first (so the code survives a crash), then delete the licence key.
    _write_private(tombstone_path(), json.dumps({"licence_id": result.licence.licence_id, "at": t, "code": code}))
    _unlink(key_path())
    return {"code": code, "licence_id": result.licence.licence_id, "at": t}
