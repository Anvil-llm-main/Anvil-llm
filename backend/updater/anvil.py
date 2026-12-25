"""v1.5.2: Anvil-LLM self-update, llama.cpp one-click apply, notices, and the auto-update scheduler."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

from backend import __version__
from backend import config
from backend.updater import core
from backend.updater.channels import ChannelsBody as ChannelsBodyRef

router = core.router

DEFAULT_REPO = "Anvil-llm-main/Anvil-llm"
DEFAULT_BRANCH = "main"
CACHE_NAME = "anvil-update.json"
DAYS = ("daily", "sun", "mon", "tue", "wed", "thu", "fri", "sat")
_WEEKDAY_TO_KEY = {0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"}
CODE_ENTRIES = ("backend", "frontend", "deploy", "tests", "docs", "README.md", "CHANGELOG.md", "pyproject.toml", "requirements.txt", ".gitignore")
PRESERVED = {"data", "models", ".venv", "venv", ".git"}
SCHEDULE_DEFAULTS = {
    "auto_update_enabled": "false",
    "auto_update_day": "sun",
    "auto_update_time": "03:00",
    "auto_update_llama": "true",
    "auto_update_anvil": "true",
    "auto_update_radar": "true",
    "auto_update_strata": "false",
    "auto_update_qengine": "false",
    "auto_update_basalt": "false",
}
SCHEDULER_INTERVAL = 30.0
BACKGROUND_CHECK_SECONDS = 12 * 60 * 60

_scheduler_task: asyncio.Task | None = None
_apply_lock = asyncio.Lock()


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def install_root() -> Path:
    override = os.environ.get("LLM_DASH_INSTALL_ROOT")
    return Path(override).resolve() if override else config.REPO_ROOT


def repo_slug() -> str:
    value = os.environ.get("LLM_DASH_ANVIL_REPO") or config.get_setting("anvil_update_repo", DEFAULT_REPO) or DEFAULT_REPO
    value = value.strip().removeprefix("https://github.com/").removesuffix(".git").strip("/")
    if value.lower() == "benny254565/anvil-llm":
        return DEFAULT_REPO
    return value if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value) else DEFAULT_REPO


def branch() -> str:
    """Branch the updater follows: env override > Beta channel's branch > ``anvil_update_branch``."""
    from backend.updater import channels

    value = os.environ.get("LLM_DASH_ANVIL_BRANCH")
    if not value and channels.anvil_channel() == "beta":
        value = channels.beta_branch()
    value = value or config.get_setting("anvil_update_branch", DEFAULT_BRANCH) or DEFAULT_BRANCH
    return value if re.fullmatch(r"[A-Za-z0-9_./-]{1,100}", value) else DEFAULT_BRANCH


def channel() -> str:
    from backend.updater import channels

    return "custom" if os.environ.get("LLM_DASH_ANVIL_BRANCH") else channels.anvil_channel()


def _token_file() -> Path:
    return config.DATA_DIR / "creds" / "github_token"


def github_token() -> str:
    env = (os.environ.get("LLM_DASH_GITHUB_TOKEN") or "").strip()
    if env:
        return env
    try:
        return _token_file().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def parse_version(text: str | None) -> tuple[int, ...]:
    """(major, minor, patch[, suffix]) — ``1.5.3a`` > ``1.5.3`` > ``1.5.3-beta.2`` > ``1.5.2``.

    The letter suffix is a 4th component (a=1, b=2, ...; none=0) so stage builds such as
    ``1.5.3a`` sort after the plain patch. Older v1.5.2 parsers ignore the suffix and still see
    (1, 5, 3) > (1, 5, 2).

    v1.5.6: Beta-channel builds are ``X.Y.Z-beta.N``. They must sort *before* the final
    ``X.Y.Z`` but after every earlier release, so they encode as
    ``(X, Y, Z-1, 999, N)`` — e.g. ``1.5.7-beta.2`` → ``(1, 5, 6, 999, 2)``, which is greater
    than ``1.5.6``/``1.5.6a`` and less than ``(1, 5, 7)``. Plain versions keep the old shape so
    the 1.5.5a updater (which compares tuples the same way) sees identical values.
    """
    raw = str(text or "").lower()
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?([a-z](?![a-z]))?", raw)
    if not match:
        return ()
    major, minor, patch, suffix = match.groups()
    base = (int(major), int(minor), int(patch or 0))
    beta = re.search(r"^-?(?:beta|rc|pre)[.\-]?(\d+)?", raw[match.end():])
    if beta:
        return (base[0], base[1], base[2] - 1, 999, int(beta.group(1) or 0))
    return base + (ord(suffix) - ord("a") + 1,) if suffix else base


def _ahead_note(latest: str | None) -> str:
    """Message for a Beta build that is newer than what the chosen channel offers."""
    if latest and parse_version(__version__) > parse_version(latest):
        return f" You are on v{__version__}, newer than {branch()} (v{latest}); you will be offered the next release that passes it."
    return ""


def _version_from_init(text: str) -> str | None:
    match = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", text or "")
    return match.group(1) if match else None


def llama_build_number(text: str | None) -> int | None:
    """Numeric llama.cpp build from a tag or ``llama-server --version`` line.

    Accepts ``b12774``, ``version: 6123``, and ``version: 1.1.0-dev (build 12774, …)``.
    Semver such as ``version: 1.1.1`` is not a build number. Uses the same rules as
    ``backend.cluster.master.parse_llama_build``.
    """
    from backend.cluster.master import parse_llama_build

    tag = parse_llama_build(text or "")
    return int(tag[1:]) if tag else None


def _cache_path() -> Path:
    return config.DATA_DIR / CACHE_NAME


def _read_cache() -> dict[str, Any]:
    try:
        data = json.loads(_cache_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(data: dict[str, Any]) -> dict[str, Any]:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def backups_root() -> Path:
    path = config.DATA_DIR / "anvil-backups"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _latest_code_backup() -> Path | None:
    items = sorted(
        (path for path in backups_root().glob("anvil-*.tar.gz") if ".restored." not in path.name),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return items[0] if items else None


def _log(level: str, message: str) -> None:
    try:
        from backend.runner.manager import append_log

        append_log(level, "updater", "Anvil-LLM", message)
    except Exception:  # noqa: BLE001
        pass


def _git_checkout() -> bool:
    return (install_root() / ".git").exists() and bool(shutil.which("git"))


def _git(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(install_root()), *args], capture_output=True, text=True, timeout=timeout, check=False)


def _headers(raw: bool = False) -> dict[str, str]:
    headers = {"User-Agent": core.USER_AGENT, "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json"}
    token = github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


# --------------------------------------------------------------------------------------------
# Anvil-LLM check
# --------------------------------------------------------------------------------------------
def _base_result() -> dict[str, Any]:
    return {
        "current_version": __version__,
        "latest_version": None,
        "update_available": False,
        "status": "unknown",
        "message": "",
        "method": "git" if _git_checkout() else "github",
        "notes": "",
        "commits": [],
        "repo": repo_slug(),
        "branch": branch(),
        "channel": channel(),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _check_git() -> dict[str, Any]:
    result = _base_result()
    fetch = _git("fetch", "--quiet", "origin", f"+refs/heads/{branch()}:refs/remotes/origin/{branch()}", timeout=30.0)
    if fetch.returncode != 0:
        err = (fetch.stderr or "").strip()
        if "couldn't find remote ref" in err.lower() and channel() == "beta":
            result.update(status="up-to-date", message=f"No Beta builds are published yet (no '{branch()}' branch). You stay on v{__version__}.")
            return result
        result.update(status="offline", message=f"git fetch failed: {err[:200] or 'remote unreachable'}")
        return result
    remote_ref = f"origin/{branch()}"
    remote_init = _git("show", f"{remote_ref}:backend/__init__.py")
    latest = _version_from_init(remote_init.stdout) if remote_init.returncode == 0 else None
    behind = _git("rev-list", "--count", f"HEAD..{remote_ref}")
    count = int(behind.stdout.strip() or 0) if behind.returncode == 0 and behind.stdout.strip().isdigit() else 0
    log = _git("log", "--format=%h %s", "-n", "20", f"HEAD..{remote_ref}")
    commits = [line.strip() for line in (log.stdout or "").splitlines() if line.strip()]
    result.update(latest_version=latest or __version__, commits=commits, notes="\n".join(f"• {c}" for c in commits))
    newer = parse_version(latest) > parse_version(__version__)
    result["update_available"] = bool(newer or count > 0)
    result["status"] = "update-available" if result["update_available"] else "up-to-date"
    result["message"] = (
        f"{count} new commit{'s' if count != 1 else ''} on {remote_ref}." if count else "Anvil-LLM is up to date." + _ahead_note(latest)
    )
    return result


async def _check_github(client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    result = _base_result()
    base = core.github_base()
    slug = repo_slug()
    owns = client is None
    client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        resp = await client.get(f"{base}/repos/{slug}/contents/backend/__init__.py", params={"ref": branch()}, headers=_headers(raw=True))
        if resp.status_code == 404 and channel() == "beta" and not github_token():
            probe = await client.get(f"{base}/repos/{slug}/branches/{branch()}", headers=_headers())
            if probe.status_code == 404:
                repo_ok = await client.get(f"{base}/repos/{slug}", headers=_headers())
                if repo_ok.status_code == 200:
                    result.update(status="up-to-date", message=f"No Beta builds are published yet (no '{branch()}' branch). You stay on v{__version__}.")
                    return result
        if resp.status_code in {401, 403, 404}:
            token = bool(github_token())
            result.update(
                status="private",
                message=(
                    "GitHub rejected the configured token for this repository." if token else
                    f"{slug} is private or not reachable without a token. Add a GitHub token (read-only, Contents) in "
                    "Settings → Auto-Updates to enable Anvil-LLM update checks."
                ),
            )
            return result
        resp.raise_for_status()
        text = resp.text
        if text.lstrip().startswith("{"):
            try:
                import base64

                text = base64.b64decode(resp.json().get("content") or "").decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                pass
        latest = _version_from_init(text)
        result["latest_version"] = latest
        notes = ""
        rel = await client.get(f"{base}/repos/{slug}/releases/latest", headers=_headers())
        if rel.status_code == 200:
            data = rel.json() or {}
            notes = core.summarize_notes(data.get("body") or "", limit=4000)
            result["release_tag"] = data.get("tag_name") or ""
            result["html_url"] = data.get("html_url") or ""
        commits_resp = await client.get(f"{base}/repos/{slug}/commits", params={"sha": branch(), "per_page": 15}, headers=_headers())
        if commits_resp.status_code == 200:
            for item in commits_resp.json() or []:
                message = str(((item or {}).get("commit") or {}).get("message") or "").splitlines()
                sha = str((item or {}).get("sha") or "")[:7]
                if message:
                    result["commits"].append(f"{sha} {message[0]}".strip())
        if not notes and result["commits"]:
            notes = "\n".join(f"• {c}" for c in result["commits"][:15])
        result["notes"] = notes
        newer = parse_version(latest) > parse_version(__version__)
        result["update_available"] = bool(newer)
        result["status"] = "update-available" if newer else "up-to-date"
        result["message"] = (
            f"Anvil-LLM v{latest} is available (you have v{__version__})." if newer else f"Anvil-LLM v{__version__} is up to date." + _ahead_note(latest)
        )
        if latest is None:
            result.update(status="unknown", message="Could not read the Anvil-LLM version from GitHub.")
    except httpx.HTTPError as exc:
        result.update(status="offline", message=f"Could not reach GitHub: {exc.__class__.__name__}")
    finally:
        if owns:
            await client.aclose()
    return result


async def check_anvil() -> dict[str, Any]:
    if _git_checkout():
        result = await asyncio.to_thread(_check_git)
    else:
        result = await _check_github()
    cache = _read_cache()
    cache["anvil"] = result
    _write_cache(cache)
    return result


def anvil_status() -> dict[str, Any]:
    cached = dict(_read_cache().get("anvil") or {})
    if not cached:
        cached = _base_result()
        cached.update(status="not-checked", message="Not checked yet.", checked_at=None)
    # The running version wins over a stale cache written by an older build.
    cached["current_version"] = __version__
    if cached.get("latest_version") and parse_version(cached["latest_version"]) <= parse_version(__version__) and cached.get("method") != "git":
        cached["update_available"] = False
        if cached.get("status") == "update-available":
            cached["status"] = "up-to-date"
    cached.update(
        repo=repo_slug(),
        branch=branch(),
        channel=channel(),
        token_configured=bool(github_token()),
        can_apply=bool(_git_checkout() or github_token() or cached.get("status") == "update-available"),
        backup_available=_latest_code_backup() is not None,
        under_systemd=bool(os.environ.get("INVOCATION_ID")),
        rollback=rollback_info(),
    )
    return cached


# --------------------------------------------------------------------------------------------
# llama.cpp availability
# --------------------------------------------------------------------------------------------
def llama_update_info(status: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = status or core._status_payload()
    release = payload.get("release") or {}
    installed = payload.get("llama_server") or {}
    latest_build = llama_build_number(release.get("tag"))
    current_build = llama_build_number(installed.get("version") or installed.get("label"))
    available = False
    if release.get("asset"):
        if installed.get("status") != "installed":
            available = True
        elif latest_build and current_build:
            available = latest_build > current_build
    repair = bool(payload.get("cuda_repair_needed"))
    return {
        "newer": available,
        "repair_needed": repair,
        "cuda_warning": payload.get("cuda_warning"),
        "current": installed.get("version") or installed.get("label"),
        "current_build": current_build,
        "latest": release.get("tag") or None,
        "latest_build": latest_build,
        "update_available": available or repair,
        "notes": release.get("notes") or "",
        "html_url": release.get("html_url") or "",
        "checked_at": payload.get("last_check"),
    }


def notices(status: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    llama = llama_update_info(status)
    if llama.get("repair_needed"):
        out.append({
            "component": "llama.cpp",
            "key": "llama:cuda-runtime-missing",
            "title": "llama.cpp CUDA runtime missing",
            "detail": "The installed CUDA build has no CUDA runtime libraries, so models run on CPU. Click Update llama.cpp to fetch them.",
            "notes": "",
            "apply_url": "/api/updates/core/apply",
        })
    elif llama.get("cuda_warning"):
        out.append({
            "component": "llama.cpp",
            "key": "llama:cuda-warning",
            "title": "llama.cpp GPU check warning",
            "detail": str(llama.get("cuda_warning")),
            "notes": "",
            "apply_url": "/api/updates/core/apply",
        })
    if llama["update_available"]:
        out.append({
            "component": "llama.cpp",
            "key": f"llama:{llama['latest']}",
            "title": f"llama.cpp {llama['latest']} available",
            "detail": f"Installed: {llama['current'] or 'not installed'}",
            "notes": llama["notes"],
            "apply_url": "/api/updates/core/apply",
        })
    anvil = anvil_status()
    if anvil.get("update_available"):
        out.append({
            "component": "Anvil-LLM",
            "key": f"anvil:{anvil.get('latest_version')}",
            "title": f"Anvil-LLM v{anvil.get('latest_version')} available",
            "detail": f"Installed: v{__version__}",
            "notes": anvil.get("notes") or "",
            "apply_url": "/api/updates/anvil/apply",
        })
    try:
        from backend.updater import radar

        radar_notice = radar.notice()
        if radar_notice:
            out.append(radar_notice)
    except Exception:  # noqa: BLE001
        pass
    try:
        from backend.updater import engines

        out.extend(engines.notices())
    except Exception:  # noqa: BLE001
        pass
    return out


# --------------------------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------------------------
def get_schedule() -> dict[str, Any]:
    get = lambda key: config.get_setting(key, SCHEDULE_DEFAULTS[key]) or SCHEDULE_DEFAULTS[key]  # noqa: E731
    day = get("auto_update_day")
    when = get("auto_update_time")
    try:
        last = json.loads(config.get_setting("auto_update_last_result", "") or "null")
    except ValueError:
        last = None
    return {
        "enabled": config._as_bool(get("auto_update_enabled"), False),
        "day": day if day in DAYS else "sun",
        "time": when if re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", when) else "03:00",
        "llama": config._as_bool(get("auto_update_llama"), True),
        "anvil": config._as_bool(get("auto_update_anvil"), True),
        "radar": config._as_bool(get("auto_update_radar"), True),
        "strata": config._as_bool(get("auto_update_strata"), False),
        "qengine": config._as_bool(get("auto_update_qengine"), False),
        "basalt": config._as_bool(get("auto_update_basalt"), False),
        "last_run": config.get_setting("auto_update_last_run", "") or None,
        "last_result": last,
        "timezone": time.strftime("%Z") or "local",
        "next_run": next_run_label(),
    }


class ScheduleBody(BaseModel):
    enabled: bool | None = None
    day: str | None = Field(default=None, max_length=8)
    time: str | None = Field(default=None, max_length=5)
    llama: bool | None = None
    anvil: bool | None = None
    radar: bool | None = None
    strata: bool | None = None
    qengine: bool | None = None
    basalt: bool | None = None


def set_schedule(body: ScheduleBody) -> dict[str, Any]:
    if body.day is not None:
        day = body.day.strip().lower()[:3] if body.day.strip().lower() != "daily" else "daily"
        if day not in DAYS:
            raise ValueError("Day must be daily or sun, mon, tue, wed, thu, fri, sat.")
        config.set_setting("auto_update_day", day)
    if body.time is not None:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", body.time.strip()):
            raise ValueError("Time must be HH:MM (24-hour).")
        config.set_setting("auto_update_time", body.time.strip())
    for key, value in (
        ("auto_update_enabled", body.enabled),
        ("auto_update_llama", body.llama),
        ("auto_update_anvil", body.anvil),
        ("auto_update_radar", body.radar),
        ("auto_update_strata", body.strata),
        ("auto_update_qengine", body.qengine),
        ("auto_update_basalt", body.basalt),
    ):
        if value is not None:
            config.set_setting(key, "true" if value else "false")
    return get_schedule()


def is_due(schedule: dict[str, Any], now: datetime) -> bool:
    if not schedule.get("enabled"):
        return False
    day = schedule.get("day") or "sun"
    if day != "daily" and _WEEKDAY_TO_KEY[now.weekday()] != day:
        return False
    hour, minute = (int(part) for part in str(schedule.get("time") or "03:00").split(":"))
    start = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    delta = (now - start).total_seconds()
    if delta < 0 or delta > 3600:
        return False
    last = str(schedule.get("last_run") or "")
    return not last.startswith(now.strftime("%Y-%m-%d"))


def next_run_label(now: datetime | None = None) -> str | None:
    get = lambda key: config.get_setting(key, SCHEDULE_DEFAULTS[key]) or SCHEDULE_DEFAULTS[key]  # noqa: E731
    if not config._as_bool(get("auto_update_enabled"), False):
        return None
    now = now or datetime.now()
    day = get("auto_update_day")
    try:
        hour, minute = (int(part) for part in get("auto_update_time").split(":"))
    except ValueError:
        hour, minute = 3, 0
    from datetime import timedelta

    for offset in range(0, 8):
        candidate = (now + timedelta(days=offset)).replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate < now:
            continue
        if day == "daily" or _WEEKDAY_TO_KEY[candidate.weekday()] == day:
            return candidate.strftime("%a %Y-%m-%d %H:%M")
    return None


# --------------------------------------------------------------------------------------------
# apply
# --------------------------------------------------------------------------------------------
# After SIGTERM, uvicorn can sit on "Waiting for background tasks to complete" if a
# request or shutdown hook hangs (a NAS model scan did this on v1.5.5 rollback).
# systemd Restart=always only starts the new dashboard once this process actually exits.
GRACEFUL_SHUTDOWN_SECONDS = 8.0


def announce_restart(reason: str = "restart", to_version: str | None = None) -> int:
    """v1.5.6: tell every open dashboard tab a restart is coming, so it shows "Updating…" and
    reconnects by itself instead of hitting a 502 from nginx."""
    try:
        from backend.telemetry.collector import publish_event

        return publish_event({"type": "restarting", "reason": reason, "from_version": __version__, "to_version": to_version or ""})
    except Exception:  # noqa: BLE001
        return 0


def _schedule_restart(delay: float = 2.0, force_after: float | None = None) -> bool:
    """Ask systemd (Restart=always) to bring the new code up.

    Sends SIGTERM first so lifespan can detach llama-server processes (KillMode=process).
    If the process is still alive after *force_after* seconds, SIGKILL follows — scheduled
    with a thread timer so a frozen event loop cannot block the force-restart.
    """
    if not os.environ.get("INVOCATION_ID") or os.environ.get("LLM_DASH_NO_SELF_RESTART"):
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    try:
        from backend.runner import manager as _manager

        _manager.mark_restart_pending()
    except Exception:  # noqa: BLE001
        pass
    pid = os.getpid()
    kill_after = delay + (GRACEFUL_SHUTDOWN_SECONDS if force_after is None else force_after)

    def _term() -> None:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    def _kill() -> None:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    loop.call_later(delay, _term)
    threading.Timer(kill_after, _kill).start()
    return True


def backup_code(label: str = "pre-update") -> Path:
    root = install_root()
    target = backups_root() / f"anvil-{__version__}-{label}-{time.strftime('%Y%m%d-%H%M%S')}.tar.gz"
    with tarfile.open(target, "w:gz") as handle:
        for name in CODE_ENTRIES:
            path = root / name
            if path.exists():
                handle.add(path, arcname=name, filter=lambda info: None if "__pycache__" in info.name else info)
    os.chmod(target, 0o600)
    return target


def _install_tree(source: Path) -> list[str]:
    root = install_root()
    replaced = []
    for name in CODE_ENTRIES:
        src = source / name
        if not src.exists() or name in PRESERVED:
            continue
        dest = root / name
        if src.is_dir():
            staged = root / f".{name}.new"
            old = root / f".{name}.old"
            shutil.rmtree(staged, ignore_errors=True)
            shutil.rmtree(old, ignore_errors=True)
            shutil.copytree(src, staged, ignore=shutil.ignore_patterns("__pycache__"))
            if dest.exists():
                dest.replace(old)
            staged.replace(dest)
            shutil.rmtree(old, ignore_errors=True)
        else:
            shutil.copy2(src, dest)
        replaced.append(name)
    return replaced


def _validate_tree(tree: Path) -> str:
    init = tree / "backend" / "__init__.py"
    if not init.is_file() or not (tree / "frontend" / "index.html").is_file():
        raise ValueError("Downloaded archive does not look like an Anvil-LLM release.")
    version = _version_from_init(init.read_text(encoding="utf-8"))
    if not version:
        raise ValueError("Downloaded archive has no backend version.")
    return version


async def _download_tarball(dest: Path) -> Path:
    url = f"{core.github_base()}/repos/{repo_slug()}/tarball/{branch()}"
    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
        async with client.stream("GET", url, headers=_headers()) as resp:
            if resp.status_code in {401, 403, 404}:
                raise HTTPException(status_code=502, detail="GitHub refused the download (private repo needs a token).")
            resp.raise_for_status()
            with open(dest, "wb") as handle:
                async for chunk in resp.aiter_bytes(1024 * 64):
                    handle.write(chunk)
    return dest


def _pip_install_if_changed(old_requirements: str) -> str:
    req = install_root() / "requirements.txt"
    try:
        new = req.read_text(encoding="utf-8")
    except OSError:
        return "skipped"
    if new.strip() == old_requirements.strip():
        return "unchanged"
    proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)], capture_output=True, text=True, timeout=600, check=False)
    return "installed" if proc.returncode == 0 else f"pip failed: {(proc.stderr or '')[-200:]}"


# --------------------------------------------------------------------------------------------
# v1.5.3a: rollback metadata, post-update self-check, automatic + manual rollback
# --------------------------------------------------------------------------------------------
ROLLBACK_META = "anvil-rollback.json"
SELF_CHECK_TIMEOUT = 180.0
_HISTORY_LIMIT = 20
_SELF_CHECK_SCRIPT = (
    "import json, sys\n"
    "from fastapi.testclient import TestClient\n"
    "from backend.main import app\n"
    "resp = TestClient(app).get('/api/health')\n"
    "print(json.dumps({'status': resp.status_code, 'body': resp.json() if resp.status_code == 200 else resp.text[:200]}))\n"
)


def _meta_path() -> Path:
    return config.DATA_DIR / ROLLBACK_META


def rollback_meta() -> dict[str, Any]:
    try:
        data = json.loads(_meta_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_meta(data: dict[str, Any]) -> dict[str, Any]:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = _meta_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return data


def _record_history(meta: dict[str, Any], event: str, **data: Any) -> dict[str, Any]:
    history = list(meta.get("history") or [])
    history.append({"event": event, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **data})
    meta["history"] = history[-_HISTORY_LIMIT:]
    return meta


def _git_head() -> str | None:
    if not _git_checkout():
        return None
    head = _git("rev-parse", "HEAD")
    sha = (head.stdout or "").strip()
    return sha if head.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def self_check(expected_version: str | None = None) -> dict[str, Any]:
    """Post-update health check of the code now on disk (before the service restarts).

    1. Byte-compile every backend module (syntax / bad merge).
    2. Import ``backend.main`` in a fresh interpreter against a throw-away data dir and call
       ``GET /api/health`` (missing dependency, import error, broken app wiring).
    """
    if os.environ.get("LLM_DASH_UPDATE_SELFCHECK", "1") == "0":
        return {"ok": True, "skipped": True}
    import tempfile

    root = install_root()
    backend_dir = root / "backend"
    if not backend_dir.is_dir():
        return {"ok": False, "error": "backend/ is missing after the update."}
    compiled = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(backend_dir)],
        capture_output=True, text=True, timeout=SELF_CHECK_TIMEOUT, check=False,
    )
    if compiled.returncode != 0:
        return {"ok": False, "stage": "compile", "error": (compiled.stdout + compiled.stderr).strip()[-400:] or "compileall failed"}
    if not (backend_dir / "main.py").is_file():
        return {"ok": True, "stage": "compile"}
    with tempfile.TemporaryDirectory(prefix="anvil-selfcheck-") as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_DASH_")}
        env.update(LLM_DASH_DATA_DIR=tmp, LLM_DASH_UPDATE_SCHEDULER="0", PYTHONDONTWRITEBYTECODE="1")
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _SELF_CHECK_SCRIPT],
                cwd=str(root), env=env, capture_output=True, text=True, timeout=SELF_CHECK_TIMEOUT, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "health", "error": "Health check timed out."}
    if proc.returncode != 0:
        return {"ok": False, "stage": "import", "error": (proc.stderr or proc.stdout).strip()[-400:] or f"exit {proc.returncode}"}
    try:
        result = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "stage": "health", "error": "Health check printed no result."}
    body = result.get("body") if isinstance(result.get("body"), dict) else {}
    if result.get("status") != 200 or body.get("status") != "ok":
        return {"ok": False, "stage": "health", "error": f"/api/health returned {result.get('status')}"}
    if expected_version and body.get("version") != expected_version:
        return {"ok": False, "stage": "health", "error": f"Expected v{expected_version} but the new code reports v{body.get('version')}"}
    return {"ok": True, "stage": "health", "version": body.get("version")}


def _restore_previous(meta: dict[str, Any]) -> str:
    """Put the previous code back (git reset to the recorded commit, else the tar backup)."""
    try:
        current_requirements = (install_root() / "requirements.txt").read_text(encoding="utf-8")
    except OSError:
        current_requirements = ""
    commit = str(meta.get("previous_commit") or "")
    if meta.get("method") == "git" and commit and _git_checkout():
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Recorded rollback commit is invalid.")
        reset = _git("reset", "--hard", commit, timeout=120.0)
        if reset.returncode != 0:
            raise RuntimeError(f"git reset failed: {(reset.stderr or '').strip()[:300]}")
        version = _version_from_init((install_root() / "backend" / "__init__.py").read_text(encoding="utf-8")) or meta.get("previous_version") or "?"
    else:
        backup = Path(str(meta.get("backup") or ""))
        if not backup.is_file():
            backup = _latest_code_backup() or backup
        if not backup.is_file():
            raise FileNotFoundError("The rollback archive is missing.")
        try:
            backup.resolve().relative_to(backups_root().resolve())
        except ValueError as exc:
            raise ValueError("Rollback archive is outside the backups directory.") from exc
        work = config.DATA_DIR / "anvil-rollback"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        with tarfile.open(backup, "r:gz") as handle:
            handle.extractall(work, filter="data")
        version = _validate_tree(work)
        _install_tree(work)
        shutil.rmtree(work, ignore_errors=True)
    _pip_install_if_changed(current_requirements)
    return version


def rollback_info() -> dict[str, Any]:
    meta = rollback_meta()
    status = meta.get("status")
    backup_ok = bool(meta.get("backup")) and Path(str(meta.get("backup"))).is_file()
    git_ok = meta.get("method") == "git" and bool(meta.get("previous_commit")) and _git_checkout()
    available = status in {"applied", "applying"} and (backup_ok or git_ok)
    legacy = _latest_code_backup()
    if not available and legacy is not None and not meta:
        match = re.match(r"anvil-([^-]+(?:-[a-z0-9]+)?)-", legacy.name)
        return {"available": True, "version": match.group(1) if match else None, "commit": None, "created_at": None, "method": "archive", "legacy": True}
    return {
        "available": bool(available),
        "version": meta.get("previous_version"),
        "commit": (meta.get("previous_commit") or "")[:12] or None,
        "created_at": meta.get("created_at"),
        "method": meta.get("method"),
        "to_version": meta.get("to_version"),
        "status": status,
        "verified_at": meta.get("verified_at"),
        "history": list(reversed(meta.get("history") or []))[:10],
    }


def mark_boot_ok() -> None:
    """Called on startup: the freshly updated version came up, so record it as verified."""
    meta = rollback_meta()
    if meta.get("status") == "applied" and meta.get("to_version") == __version__ and not meta.get("verified_at"):
        meta["verified_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _record_history(meta, "verified", version=__version__)
        _write_meta(meta)


async def apply_anvil(*, restart: bool = True) -> dict[str, Any]:
    from backend.backups import snapshot_db

    async with _apply_lock:
        snapshot = snapshot_db("pre-anvil-update")
        code_backup = backup_code()
        method = "git" if _git_checkout() else "github"
        previous = rollback_meta()
        meta: dict[str, Any] = {
            "status": "applying",
            "method": method,
            "previous_version": __version__,
            "previous_commit": await asyncio.to_thread(_git_head) if method == "git" else None,
            "backup": str(code_backup),
            "db_snapshot": str(snapshot) if snapshot else None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "history": previous.get("history") or [],
        }
        _write_meta(meta)
        try:
            old_requirements = (install_root() / "requirements.txt").read_text(encoding="utf-8")
        except OSError:
            old_requirements = ""
        modified = False
        try:
            if method == "git":
                status = await asyncio.to_thread(_git, "status", "--porcelain", "--untracked-files=no")
                if status.stdout.strip():
                    raise HTTPException(status_code=409, detail="Local code changes are present; commit or stash them before self-updating.")
                pull = await asyncio.to_thread(_git, "pull", "--ff-only", "origin", branch(), timeout=120.0)
                if pull.returncode != 0:
                    raise HTTPException(status_code=502, detail=f"git pull failed: {(pull.stderr or '').strip()[:300]}")
                modified = True
                new_version = _version_from_init((install_root() / "backend" / "__init__.py").read_text(encoding="utf-8"))
                replaced = ["git pull --ff-only"]
            else:
                work = config.DATA_DIR / "anvil-update"
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir(parents=True, exist_ok=True)
                try:
                    archive = await _download_tarball(work / "anvil.tar.gz")
                except HTTPException:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise HTTPException(status_code=502, detail=f"Could not download the Anvil-LLM update: {exc}") from exc
                unpacked = work / "unpacked"
                with tarfile.open(archive, "r:*") as handle:
                    handle.extractall(unpacked, filter="data")
                tops = [item for item in unpacked.iterdir() if item.is_dir()]
                tree = tops[0] if len(tops) == 1 else unpacked
                try:
                    new_version = _validate_tree(tree)
                except ValueError as exc:
                    raise HTTPException(status_code=502, detail=str(exc)) from exc
                modified = True
                replaced = await asyncio.to_thread(_install_tree, tree)
                shutil.rmtree(work, ignore_errors=True)
            pip = await asyncio.to_thread(_pip_install_if_changed, old_requirements)
            check = await asyncio.to_thread(self_check, new_version)
            if not check.get("ok"):
                raise HTTPException(status_code=500, detail=f"post-update health check failed ({check.get('stage')}): {check.get('error')}")
        except BaseException as exc:
            detail = getattr(exc, "detail", None) or str(exc) or exc.__class__.__name__
            if not modified:
                meta["status"] = "aborted"
                _record_history(meta, "aborted", error=str(detail)[:300])
                _write_meta(meta)
                raise
            _log("ERROR", f"self-update failed: {detail}; rolling back automatically")
            try:
                restored = await asyncio.to_thread(_restore_previous, meta)
            except Exception as rollback_exc:  # noqa: BLE001
                meta["status"] = "rollback-failed"
                _record_history(meta, "auto-rollback-failed", error=str(detail)[:300], rollback_error=str(rollback_exc)[:300])
                _write_meta(meta)
                _log("ERROR", f"automatic rollback FAILED: {rollback_exc}")
                raise HTTPException(status_code=500, detail=f"Update failed ({detail}) and the automatic rollback also failed: {rollback_exc}. Restore {code_backup.name} manually.") from exc
            meta["status"] = "auto-rolled-back"
            _record_history(meta, "auto-rollback", error=str(detail)[:300], restored_version=restored)
            _write_meta(meta)
            cache = _read_cache()
            cache.pop("anvil", None)
            _write_cache(cache)
            _log("WARN", f"automatic rollback complete: back on v{restored}")
            raise HTTPException(status_code=500, detail=f"Update failed ({detail}). Anvil-LLM automatically rolled back to v{restored}.") from exc
        meta.update(status="applied", to_version=new_version, applied_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), self_check=check)
        _record_history(meta, "applied", from_version=__version__, to_version=new_version)
        _write_meta(meta)
        _log("INFO", f"self-update applied: v{__version__} -> v{new_version} ({', '.join(replaced)}); health check {check.get('stage') or 'skipped'} OK")
        cache = _read_cache()
        cache.pop("anvil", None)
        _write_cache(cache)
        restarting = _schedule_restart() if restart else False
        if restarting:
            announce_restart("update", new_version)
        return {
            "ok": True,
            "from_version": __version__,
            "to_version": new_version,
            "replaced": replaced,
            "pip": pip,
            "self_check": check,
            "db_snapshot": str(snapshot) if snapshot else None,
            "code_backup": str(code_backup),
            "rollback_available": True,
            "restarting": restarting,
            "restart_required": not restarting,
        }


async def rollback_anvil(*, restart: bool = True) -> dict[str, Any]:
    from backend.backups import snapshot_db

    async with _apply_lock:
        meta = rollback_meta()
        info = rollback_info()
        if not info.get("available"):
            raise HTTPException(status_code=400, detail="No previous Anvil-LLM version is available to roll back to.")
        if not meta or info.get("legacy"):
            backup = _latest_code_backup()
            meta = {"method": "archive", "backup": str(backup) if backup else "", "previous_version": info.get("version"), "history": meta.get("history") or []}
        snapshot_db("pre-anvil-rollback")
        try:
            version = await asyncio.to_thread(_restore_previous, meta)
        except Exception as exc:  # noqa: BLE001
            _record_history(meta, "rollback-failed", error=str(exc)[:300])
            _write_meta(meta)
            raise HTTPException(status_code=500, detail=f"Rollback failed: {exc}") from exc
        backup = Path(str(meta.get("backup") or ""))
        if backup.is_file() and backup.name.endswith(".tar.gz") and ".restored" not in backup.name:
            restored_name = backup.with_name(backup.name.replace(".tar.gz", ".restored.tar.gz"))
            backup.rename(restored_name)
            meta["backup"] = str(restored_name)
        meta["status"] = "rolled-back"
        _record_history(meta, "manual-rollback", from_version=__version__, to_version=version)
        _write_meta(meta)
        cache = _read_cache()
        cache.pop("anvil", None)
        _write_cache(cache)
        restarting = _schedule_restart() if restart else False
        if restarting:
            announce_restart("rollback", version)
        _log("INFO", f"self-update rolled back to v{version}")
        return {"ok": True, "from_version": __version__, "to_version": version, "restarting": restarting, "restart_required": not restarting}


def core_reinstall_wanted() -> bool:
    """True when the cached release offers a newer build or a different asset than last installed."""
    info_available = False
    try:
        info_available = bool(llama_update_info().get("newer"))
    except Exception:  # noqa: BLE001
        pass
    state = core._read_cuda_state()
    asset = (((core._read_cache() or {}).get("release") or {}).get("asset") or {}).get("name")
    if asset and state.get("asset") and asset != state.get("asset"):
        return True
    return info_available


async def apply_core(*, restart_servers: bool = True) -> dict[str, Any]:
    """Stop real llama-server instances, swap the core (previous kept for rollback), restart them."""
    from backend import servers_store
    from backend.backups import snapshot_db
    from backend.runner import manager

    async with _apply_lock:
        if not (core._read_cache() or {}).get("release"):
            await core.updates_check()
        # v1.6.2j: an installed CUDA build whose runtime (cudart) is missing is repaired in place.
        if core.cuda_repair_needed() and not core_reinstall_wanted():
            status = await core.repair_cuda_runtime()
            _log("INFO", "llama.cpp CUDA runtime repair checked")
            return {**status, "ok": True, "stopped": [], "restarted": [], "repaired": True}
        snapshot = snapshot_db("pre-core-update")
        stopped: list[str] = []
        if core._real_llama_running():
            if not restart_servers:
                raise HTTPException(status_code=409, detail="Stop running llama-server instances before updating the core.")
            for runtime in list(manager.running_servers()):
                if runtime.emulated:
                    continue
                await manager.stop_runtime(runtime.id, user=False)
                stopped.append(runtime.id)
        error = None
        try:
            status = await core.updates_stage(None)
        except HTTPException as exc:
            error = exc
            status = core._status_payload()
        restarted: list[str] = []
        for sid in stopped:
            item = servers_store.get_config(sid)
            payload = dict((item or {}).get("start_payload") or {})
            if not payload:
                continue
            payload["id"] = sid
            try:
                body = manager.ServerStartBody(**{k: v for k, v in payload.items() if k in manager.ServerStartBody.model_fields})
                await manager.start_server(sid, body)
                restarted.append(sid)
            except Exception as exc:  # noqa: BLE001
                _log("WARN", f"could not restart {sid} after core update: {exc}")
        if error is not None:
            raise error
        _log("INFO", f"llama.cpp core updated; restarted {len(restarted)} server(s)")
        return {**status, "ok": True, "stopped": stopped, "restarted": restarted, "db_snapshot": str(snapshot) if snapshot else None}


async def run_auto_update(*, now: datetime | None = None) -> dict[str, Any]:
    from backend.backups import snapshot_db

    schedule = get_schedule()
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M")
    config.set_setting("auto_update_last_run", stamp)
    result: dict[str, Any] = {"ran_at": stamp, "llama": None, "radar": None, "anvil": None, "strata": None, "qengine": None, "basalt": None}
    snapshot = snapshot_db("pre-auto-update")
    result["db_snapshot"] = str(snapshot) if snapshot else None
    if schedule["llama"]:
        try:
            status = await core.updates_check()
            info = llama_update_info(status)
            if info["update_available"]:
                await apply_core(restart_servers=True)
                result["llama"] = f"updated to {info['latest']}"
            else:
                result["llama"] = "up to date"
        except HTTPException as exc:
            result["llama"] = f"failed: {exc.detail}"
        except Exception as exc:  # noqa: BLE001
            result["llama"] = f"failed: {exc}"
    if schedule.get("radar"):
        # v1.5.3a: GGUF-Radar rules/signatures update before Anvil-LLM (which restarts the service).
        try:
            from backend.updater import radar

            info = await radar.check()
            if info.get("update_available"):
                applied = await radar.apply()
                result["radar"] = f"updated to {(applied.get('installed') or {}).get('version')}"
            else:
                result["radar"] = info.get("message") or info.get("status")
        except HTTPException as exc:
            result["radar"] = f"failed: {exc.detail}"
        except Exception as exc:  # noqa: BLE001
            result["radar"] = f"failed: {exc}"
    try:
        from backend.updater import engines

        await engines.check_installed()
        for name in engines.ENGINES:
            if not schedule.get(name):
                continue
            row = engines.engine_status(name)
            if row is None:
                result[name] = "not installed"
                continue
            try:
                engines._refuse_if_busy(name)
            except HTTPException as exc:
                result[name] = f"skipped: {exc.detail}"
                continue
            if not row.get("can_update"):
                result[name] = "skipped: " + (" ".join(row.get("problems") or []) or "host cannot run it")
                continue
            if row.get("update_available"):
                await engines.apply_engine(name)
                result[name] = f"started update to {row.get('latest')}"
            else:
                result[name] = "up to date"
    except Exception as exc:  # noqa: BLE001
        result["engines"] = f"failed: {exc}"
    if schedule["anvil"]:
        try:
            info = await check_anvil()
            if info.get("update_available"):
                applied = await apply_anvil(restart=True)
                result["anvil"] = f"updated to v{applied['to_version']}"
            else:
                result["anvil"] = info.get("message") or info.get("status")
        except HTTPException as exc:
            result["anvil"] = f"failed: {exc.detail}"
        except Exception as exc:  # noqa: BLE001
            result["anvil"] = f"failed: {exc}"
    config.set_setting("auto_update_last_result", json.dumps(result))
    _log("INFO", f"auto-update ran: llama={result['llama']} radar={result['radar']} anvil={result['anvil']}")
    return result


async def _scheduler_loop() -> None:
    last_background = time.time() - BACKGROUND_CHECK_SECONDS + 120  # first passive check ~2 min after start
    while True:
        try:
            await asyncio.sleep(SCHEDULER_INTERVAL)
            schedule = get_schedule()
            if is_due(schedule, datetime.now()):
                await run_auto_update()
            elif time.time() - last_background >= BACKGROUND_CHECK_SECONDS:
                last_background = time.time()
                try:
                    await core.updates_check()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    await check_anvil()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    from backend.updater import radar

                    await radar.check()
                except Exception:  # noqa: BLE001
                    pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _log("WARN", f"auto-update scheduler error: {exc}")


def start_scheduler() -> None:
    global _scheduler_task
    if os.environ.get("LLM_DASH_UPDATE_SCHEDULER", "1") == "0":
        return
    if _scheduler_task and not _scheduler_task.done():
        return
    _scheduler_task = asyncio.create_task(_scheduler_loop(), name="anvil-auto-update")


async def stop_scheduler() -> None:
    global _scheduler_task
    task = _scheduler_task
    _scheduler_task = None
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


# --------------------------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------------------------
@router.get("/overview")
def updates_overview() -> dict:
    status = core._status_payload()
    return {
        **status,
        "llama_update": llama_update_info(status),
        "anvil": anvil_status(),
        "radar": _radar_status(),
        "engines": _engine_rows(),
        "schedule": get_schedule(),
        "notices": notices(status),
        "channels": _channels(),
    }


def _channels() -> dict[str, Any]:
    from backend.updater import channels

    return channels.get_channels()


@router.get("/channels")
def channels_get() -> dict:
    return _channels()


@router.post("/channels")
def channels_set(body: ChannelsBodyRef) -> dict:
    from backend.updater import channels

    return channels.set_channels(body)


def _engine_rows() -> list[dict[str, Any]]:
    try:
        from backend.updater import engines

        return engines.overview()
    except Exception:  # noqa: BLE001
        return []


def _radar_status() -> dict[str, Any] | None:
    try:
        from backend.updater import radar

        return radar.status()
    except Exception:  # noqa: BLE001
        return None


@router.get("/notices")
def updates_notices() -> dict:
    return {"notices": notices()}


@router.post("/check-all")
async def updates_check_all() -> dict:
    llama_error = None
    try:
        await core.updates_check()
    except HTTPException as exc:
        llama_error = exc.detail
    await check_anvil()
    radar_error = None
    try:
        from backend.updater import radar

        await radar.check()
    except Exception as exc:  # noqa: BLE001
        radar_error = str(exc)[:300]
    engine_error = None
    try:
        from backend.updater import engines

        await engines._check_names(list(engines.ENGINES))
    except Exception as exc:  # noqa: BLE001
        engine_error = str(exc)[:300]
    payload = updates_overview()
    payload["llama_error"] = llama_error
    payload["radar_error"] = radar_error
    payload["engine_error"] = engine_error
    return payload


@router.get("/anvil/status")
def anvil_status_endpoint() -> dict:
    return anvil_status()


@router.post("/anvil/check")
async def anvil_check_endpoint() -> dict:
    await check_anvil()
    return anvil_status()


class ApplyBody(BaseModel):
    restart: bool = True
    restart_servers: bool = True


@router.post("/anvil/apply")
async def anvil_apply_endpoint(body: ApplyBody | None = None) -> dict:
    return await apply_anvil(restart=(body or ApplyBody()).restart)


@router.post("/anvil/rollback")
async def anvil_rollback_endpoint(body: ApplyBody | None = None) -> dict:
    return await rollback_anvil(restart=(body or ApplyBody()).restart)


class TokenBody(BaseModel):
    token: str = Field(..., min_length=0, max_length=400)


@router.post("/anvil/token")
def anvil_token_endpoint(body: TokenBody) -> dict:
    token = body.token.strip()
    path = _token_file()
    if not token:
        path.unlink(missing_ok=True)
        return {"token_configured": bool(github_token())}
    if not re.fullmatch(r"[A-Za-z0-9_\-]{20,400}", token):
        raise HTTPException(status_code=400, detail="That does not look like a GitHub token.")
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(token)
    os.chmod(path, 0o600)
    return {"token_configured": True}


@router.post("/core/apply")
async def core_apply_endpoint(body: ApplyBody | None = None) -> dict:
    return await apply_core(restart_servers=(body or ApplyBody()).restart_servers)


@router.post("/engines/{name}/check")
async def engine_check_endpoint(name: str) -> dict:
    from backend.updater import engines

    return await engines.check_one(name)


@router.post("/engines/{name}/apply")
async def engine_apply_endpoint(name: str) -> dict:
    from backend.updater import engines

    return await engines.apply_engine(name)


@router.post("/engines/{name}/rollback")
def engine_rollback_endpoint(name: str) -> dict:
    from backend.updater import engines

    return engines.rollback_engine(name)


@router.get("/schedule")
def schedule_get() -> dict:
    return get_schedule()


@router.post("/schedule")
def schedule_set(body: ScheduleBody) -> dict:
    try:
        return set_schedule(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
