"""v1.6.0: keep the systemd drop-ins for the Anvil-LLM service up to date (LDP-87 housekeeping).

Installs (when the dashboard runs under systemd on Linux and may write to /etc/systemd/system):

* ``graceful-shutdown.conf``: ``TimeoutStopSec=15`` so a stuck shutdown never waits 90 s;
* ``keep-llama.conf``: ``KillMode=process`` so restarts leave llama-server running;
* ``anvil-name.conf``: ``Description=Anvil-LLM`` (the old unit said "LLM Dash").

This runs at every start, so an in-app update installs them on the next restart. If the service
user can't write there, nothing changes and the log says how to install them by hand
(``deploy/install-systemd-dropins.sh``). The unit name is detected, never assumed to be on a
particular machine.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent.parent.parent / "deploy" / "llm-dash.service.d"
DROPINS = ("graceful-shutdown.conf", "keep-llama.conf", "anvil-name.conf")
SYSTEMD_DIR = Path("/etc/systemd/system")


def _unit_name() -> str | None:
    """The unit this process runs in (from /proc/self/cgroup), e.g. llm-dash.service."""
    try:
        text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        for part in line.rsplit(":", 1)[-1].split("/"):
            if part.endswith(".service"):
                name = part
                if name.startswith(("anvil-worker", "user@", "session-")):
                    continue
                return name
    return None


def _log(level: str, message: str) -> None:
    try:
        from backend.runner.manager import append_log

        append_log(level, "systemd", "anvil", message)
    except Exception:  # noqa: BLE001
        pass


def ensure_dropins() -> dict:
    if not sys.platform.startswith("linux") or not os.environ.get("INVOCATION_ID"):
        return {"status": "skipped", "reason": "not running under systemd"}
    unit = _unit_name()
    if not unit:
        return {"status": "skipped", "reason": "unit name not found"}
    target = SYSTEMD_DIR / f"{unit}.d"
    pending = []
    for name in DROPINS:
        src = SOURCE_DIR / name
        if not src.is_file():
            continue
        dest = target / name
        try:
            same = dest.is_file() and dest.read_bytes() == src.read_bytes()
        except OSError:
            same = False
        if not same:
            pending.append(name)
    if not pending:
        return {"status": "ok", "unit": unit}
    try:
        target.mkdir(parents=True, exist_ok=True)
        if not os.access(target, os.W_OK):
            raise PermissionError(str(target))
        for name in pending:
            shutil.copyfile(SOURCE_DIR / name, target / name)
    except OSError:
        _log("INFO", f"systemd drop-ins not installed ({', '.join(pending)}): no permission. "
                     f"Run: sudo bash deploy/install-systemd-dropins.sh {unit}")
        return {"status": "no-permission", "unit": unit, "pending": pending}
    subprocess.run(["systemctl", "daemon-reload"], capture_output=True, timeout=30, check=False)
    _log("INFO", f"installed systemd drop-ins for {unit}: {', '.join(pending)}")
    return {"status": "installed", "unit": unit, "installed": pending}
