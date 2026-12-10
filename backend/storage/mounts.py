"""v1.5.2: Mount Network Drive (SMB/CIFS + NFS) from Settings -> Storage.

Safety rules:
* Managed mounts always live under ``/mnt/anvil-mounts/<name>`` (override the root with
  ``LLM_DASH_MOUNT_ROOT``). Existing system mounts such as ``/mnt/models`` are listed as
  system-managed and can never be mounted over, unmounted, or written to from here.
* Read-only is the default. Passwords go to a 0600 credentials file under
  ``<data>/creds/`` and are never logged or returned by the API.
* Commands run as argv lists (no shell) through ``sudo -n`` when the service is not root.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import config

router = APIRouter(prefix="/api/storage", tags=["storage"])

SCHEMA = """
CREATE TABLE IF NOT EXISTS storage_mounts (
    name TEXT PRIMARY KEY,
    protocol TEXT NOT NULL,
    host TEXT NOT NULL,
    share TEXT NOT NULL,
    mount_point TEXT NOT NULL UNIQUE,
    read_only INTEGER NOT NULL DEFAULT 1,
    guest INTEGER NOT NULL DEFAULT 0,
    username TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL DEFAULT '',
    has_credentials INTEGER NOT NULL DEFAULT 0,
    options TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0
);
"""

NETWORK_FS = {"cifs", "smb3", "smbfs", "nfs", "nfs4", "fuse.sshfs", "sshfs", "9p", "virtiofs", "fuse.virtiofs", "fuse.rclone", "davfs", "glusterfs", "ceph"}
VALID_PROTOCOLS = {"smb", "nfs"}
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-:\[\]]{0,252}$")
_SHARE_RE = re.compile(r"^[^\x00-\x1f,\"'`$;|&<>\\]{1,512}$")
_USER_RE = re.compile(r"^[^\x00-\x1f,=\"'`$;|&<>]{1,128}$")
_OPTION_RE = re.compile(r"^[A-Za-z0-9_.=:-]{1,64}$")
# Options the user may add; anything that could change ownership/exec semantics is refused.
_ALLOWED_EXTRA_OPTIONS = {"vers", "nfsvers", "sec", "port", "timeo", "retrans", "soft", "hard", "noatime", "nolock", "iocharset", "cache", "actimeo"}


def init_schema(conn) -> None:
    conn.executescript(SCHEMA)


def mount_root() -> Path:
    return Path(os.environ.get("LLM_DASH_MOUNT_ROOT") or "/mnt/anvil-mounts")


def creds_dir() -> Path:
    path = config.DATA_DIR / "creds"
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _unescape(point: str) -> str:
    return point.encode("utf-8").decode("unicode_escape")


def read_proc_mounts(path: str = "/proc/mounts") -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 4:
                    continue
                options = parts[3].split(",")
                entries.append({
                    "source": _unescape(parts[0]),
                    "mount_point": _unescape(parts[1]),
                    "fstype": parts[2],
                    "read_only": "ro" in options,
                    "options": options,
                })
    except OSError:
        pass
    return entries


def _mount_entry_for(point: str, entries: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    rows = entries if entries is not None else read_proc_mounts()
    found = None
    for entry in rows:
        if entry["mount_point"] == point and entry["fstype"] != "autofs":
            found = entry
    return found


def is_network_path(path: str | Path, entries: list[dict[str, Any]] | None = None) -> bool:
    """True if *path* lives on a network filesystem (or a /mnt or /media share)."""
    text = str(path)
    rows = entries if entries is not None else read_proc_mounts()
    best: dict[str, Any] | None = None
    for entry in rows:
        point = entry["mount_point"]
        if text == point or text.startswith(point.rstrip("/") + "/") or point == "/":
            if best is None or len(point) >= len(best["mount_point"]):
                best = entry
    if best is not None and best["fstype"] in NETWORK_FS:
        return True
    return text.startswith(("/mnt/", "/media/")) or text in {"/mnt", "/media"}


def model_location(path: str | Path, entries: list[dict[str, Any]] | None = None) -> str:
    """'NAS' for network shares and /mnt|/media mounts, otherwise 'LOCAL'."""
    return "NAS" if is_network_path(path, entries) else "LOCAL"


def system_mounts(entries: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Existing network / read-only data mounts that Anvil-LLM does not manage."""
    rows = entries if entries is not None else read_proc_mounts()
    root = str(mount_root()).rstrip("/") + "/"
    out = []
    seen = set()
    for entry in rows:
        point = entry["mount_point"]
        if entry["fstype"] == "autofs" or point.startswith(root):
            continue
        if entry["fstype"] in NETWORK_FS or (point.startswith(("/mnt/", "/media/")) and entry["read_only"]):
            if point in seen:
                continue
            seen.add(point)
            out.append({
                "mount_point": point,
                "source": entry["source"] if "@" not in entry["source"] else "(network share)",
                "fstype": entry["fstype"],
                "read_only": entry["read_only"],
                "system_managed": True,
            })
    return out


def public_mount(row: dict[str, Any] | Any, entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    item = dict(row)
    point = str(item.get("mount_point") or "")
    entry = _mount_entry_for(point, entries) if entries is not None or point else None
    return {
        "name": item.get("name"),
        "protocol": item.get("protocol"),
        "host": item.get("host"),
        "share": item.get("share"),
        "mount_point": point,
        "read_only": bool(item.get("read_only", 1)),
        "guest": bool(item.get("guest", 0)),
        "username": item.get("username") or "",
        "domain": item.get("domain") or "",
        "has_credentials": bool(item.get("has_credentials", 0)),
        "options": item.get("options") or "",
        "created_at": item.get("created_at"),
        "mounted": bool(entry),
        "system_managed": False,
    }


class MountBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=48)
    protocol: str = Field(..., min_length=3, max_length=5)
    host: str = Field(..., min_length=1, max_length=253)
    share: str = Field(..., min_length=1, max_length=512)
    mount_point: str | None = Field(default=None, max_length=512)
    read_only: bool = True
    guest: bool = False
    username: str | None = Field(default=None, max_length=128)
    password: str | None = Field(default=None, max_length=256)
    domain: str | None = Field(default=None, max_length=128)
    options: str | None = Field(default=None, max_length=256)
    add_to_library: bool = True
    recursive: bool = True


def _privileged(argv: list[str]) -> list[str]:
    if os.geteuid() == 0:
        return argv
    sudo = shutil.which("sudo") or "sudo"
    return [sudo, "-n", *argv]


def run_command(argv: list[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess:
    """Indirection point for tests; never uses a shell."""
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)


def _scrub(text: str, secret: str | None) -> str:
    out = str(text or "").strip()
    if secret:
        out = out.replace(secret, "********")
    return out[:400]


def validate_body(body: MountBody, existing: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    name = body.name.strip()
    if not _NAME_RE.match(name):
        raise ValueError("Name may only use letters, numbers, dot, dash and underscore.")
    protocol = body.protocol.strip().lower()
    if protocol in {"cifs", "smb3"}:
        protocol = "smb"
    if protocol not in VALID_PROTOCOLS:
        raise ValueError("Protocol must be SMB or NFS.")
    host = body.host.strip()
    if not _HOST_RE.match(host):
        raise ValueError("Server/Host must be a hostname or IP address.")
    share = body.share.strip().strip("/") if protocol == "smb" else body.share.strip()
    if protocol == "nfs" and not share.startswith("/"):
        share = "/" + share
    if not share or not _SHARE_RE.match(share) or ".." in share.split("/"):
        raise ValueError("Share/Export path contains unsupported characters.")
    root = mount_root()
    point = Path(body.mount_point.strip()) if body.mount_point and body.mount_point.strip() else root / name
    if not point.is_absolute():
        raise ValueError("Mount point must be an absolute path.")
    point = Path(os.path.normpath(str(point)))
    if point.parent != root:
        raise ValueError(f"Mount point must be directly under {root} (for example {root / name}).")
    entries = existing if existing is not None else read_proc_mounts()
    if any(entry["mount_point"] == str(point) and entry["fstype"] != "autofs" for entry in entries):
        raise ValueError(f"{point} is already mounted.")
    username = (body.username or "").strip()
    password = body.password or ""
    domain = (body.domain or "").strip()
    guest = bool(body.guest)
    if protocol == "nfs":
        username, password, domain, guest = "", "", "", False
    if username and not _USER_RE.match(username):
        raise ValueError("Username contains unsupported characters.")
    if domain and not _USER_RE.match(domain):
        raise ValueError("Domain contains unsupported characters.")
    if any(ch in password for ch in "\n\r\x00"):
        raise ValueError("Password contains unsupported characters.")
    if protocol == "smb" and not guest and not username:
        raise ValueError("Enter a username, or enable Guest / Anonymous.")
    extra: list[str] = []
    for raw in (body.options or "").split(","):
        opt = raw.strip()
        if not opt:
            continue
        if not _OPTION_RE.match(opt) or opt.split("=", 1)[0] not in _ALLOWED_EXTRA_OPTIONS:
            raise ValueError(f"Mount option '{opt}' is not allowed.")
        extra.append(opt)
    return {
        "name": name,
        "protocol": protocol,
        "host": host,
        "share": share,
        "mount_point": str(point),
        "read_only": bool(body.read_only),
        "guest": guest,
        "username": "" if guest else username,
        "password": "" if guest else password,
        "domain": "" if guest else domain,
        "options": ",".join(extra),
    }


def _cred_path(name: str) -> Path:
    return creds_dir() / f"mount-{name}.cred"


def write_credentials(name: str, username: str, password: str, domain: str = "") -> Path:
    path = _cred_path(name)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(f"username={username}\npassword={password}\n")
        if domain:
            handle.write(f"domain={domain}\n")
    os.chmod(path, 0o600)
    return path


def build_mount_command(spec: dict[str, Any], cred_file: Path | None) -> list[str]:
    opts = ["ro" if spec["read_only"] else "rw"]
    if spec["protocol"] == "smb":
        source = f"//{spec['host']}/{spec['share']}"
        if spec["guest"]:
            opts.append("guest")
        elif cred_file is not None:
            opts.append(f"credentials={cred_file}")
        opts.extend([f"uid={os.getuid()}", f"gid={os.getgid()}", "iocharset=utf8", "nounix"])
        if spec["read_only"]:
            opts.extend(["file_mode=0444", "dir_mode=0555"])
        fstype = "cifs"
    else:
        source = f"{spec['host']}:{spec['share']}"
        fstype = "nfs"
        opts.append("soft")
    if spec.get("options"):
        opts.extend(spec["options"].split(","))
    return ["mount", "-t", fstype, "-o", ",".join(opts), source, spec["mount_point"]]


def list_rows() -> list[dict[str, Any]]:
    with config.connect() as conn:
        init_schema(conn)
        return [dict(row) for row in conn.execute("SELECT * FROM storage_mounts ORDER BY name").fetchall()]


def _get_row(name: str) -> dict[str, Any] | None:
    with config.connect() as conn:
        init_schema(conn)
        row = conn.execute("SELECT * FROM storage_mounts WHERE name = ?", (name,)).fetchone()
    return dict(row) if row else None


def _add_scan_folder(path: str, recursive: bool) -> None:
    folders = config.get_folders()
    if any(item["path"] == path for item in folders):
        return
    folders.append({"path": path, "recursive": recursive})
    config.set_folders(folders)


def _remove_scan_folder(path: str) -> None:
    folders = config.get_folders()
    kept = [item for item in folders if item["path"] != path]
    if len(kept) != len(folders):
        config.set_folders(kept)


def mount_share(spec: dict[str, Any]) -> tuple[bool, str]:
    cred = None
    if spec["protocol"] == "smb" and not spec["guest"] and spec["username"]:
        cred = write_credentials(spec["name"], spec["username"], spec["password"], spec["domain"])
    mk = run_command(_privileged(["mkdir", "-p", spec["mount_point"]]))
    if mk.returncode != 0:
        return False, _scrub(mk.stderr or mk.stdout or "Could not create the mount point.", spec.get("password"))
    proc = run_command(_privileged(build_mount_command(spec, cred)), timeout=45.0)
    if proc.returncode != 0:
        message = _scrub(proc.stderr or proc.stdout or f"mount exited with {proc.returncode}", spec.get("password"))
        if "sudo" in message and "password" in message:
            message = "The Anvil-LLM service needs passwordless sudo for mount/umount to manage network drives."
        return False, message
    return True, ""


@router.get("/mounts")
def get_mounts() -> dict:
    entries = read_proc_mounts()
    return {
        "mount_root": str(mount_root()),
        "managed": [public_mount(row, entries) for row in list_rows()],
        "system": system_mounts(entries),
        "protocols": {"smb": bool(shutil.which("mount.cifs")), "nfs": bool(shutil.which("mount.nfs"))},
    }


@router.post("/mounts")
def create_mount(body: MountBody) -> dict:
    if _get_row(body.name.strip()):
        raise HTTPException(status_code=409, detail="A network drive with that name already exists.")
    try:
        spec = validate_body(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ok, message = mount_share(spec)
    if not ok:
        _cred_path(spec["name"]).unlink(missing_ok=True)
        raise HTTPException(status_code=502, detail=f"Mount failed: {message}")
    has_creds = spec["protocol"] == "smb" and not spec["guest"] and bool(spec["username"])
    with config.connect() as conn:
        init_schema(conn)
        conn.execute(
            "INSERT INTO storage_mounts (name, protocol, host, share, mount_point, read_only, guest, username, domain, "
            "has_credentials, options, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (spec["name"], spec["protocol"], spec["host"], spec["share"], spec["mount_point"],
             1 if spec["read_only"] else 0, 1 if spec["guest"] else 0, spec["username"], spec["domain"],
             1 if has_creds else 0, spec["options"], time.time()),
        )
    if body.add_to_library:
        _add_scan_folder(spec["mount_point"], body.recursive)
    row = _get_row(spec["name"]) or {}
    return {"mount": public_mount(row), **get_mounts()}


def unmount(row: dict[str, Any]) -> tuple[bool, str]:
    point = str(row["mount_point"])
    root = str(mount_root()).rstrip("/") + "/"
    if not point.startswith(root):
        return False, "Refusing to unmount a path outside the Anvil-LLM mount root."
    if not _mount_entry_for(point):
        return True, ""
    proc = run_command(_privileged(["umount", point]), timeout=30.0)
    if proc.returncode != 0:
        return False, _scrub(proc.stderr or proc.stdout or "umount failed", None)
    return True, ""


@router.delete("/mounts/{name}")
def delete_mount(name: str, force: bool = False) -> dict:
    row = _get_row(name)
    if not row:
        raise HTTPException(status_code=404, detail="That network drive is not managed by Anvil-LLM.")
    ok, message = unmount(row)
    if not ok and not force:
        raise HTTPException(status_code=502, detail=f"Unmount failed: {message}")
    _remove_scan_folder(str(row["mount_point"]))
    _cred_path(name).unlink(missing_ok=True)
    with config.connect() as conn:
        init_schema(conn)
        conn.execute("DELETE FROM storage_mounts WHERE name = ?", (name,))
    return {"ok": True, "removed": name, **get_mounts()}


@router.post("/mounts/{name}/remount")
def remount(name: str) -> dict:
    row = _get_row(name)
    if not row:
        raise HTTPException(status_code=404, detail="That network drive is not managed by Anvil-LLM.")
    if _mount_entry_for(str(row["mount_point"])):
        return {"ok": True, "mount": public_mount(row)}
    ok, message = _remount_row(row)
    if not ok:
        raise HTTPException(status_code=502, detail=f"Mount failed: {message}")
    return {"ok": True, "mount": public_mount(row)}


def _remount_row(row: dict[str, Any]) -> tuple[bool, str]:
    spec = {
        "name": row["name"], "protocol": row["protocol"], "host": row["host"], "share": row["share"],
        "mount_point": row["mount_point"], "read_only": bool(row["read_only"]), "guest": bool(row["guest"]),
        "username": row.get("username") or "", "password": "", "domain": row.get("domain") or "",
        "options": row.get("options") or "",
    }
    cred = _cred_path(row["name"]) if row.get("has_credentials") else None
    if cred is not None and not cred.is_file():
        return False, "Saved credentials are missing; remove and re-add this drive."
    mk = run_command(_privileged(["mkdir", "-p", spec["mount_point"]]))
    if mk.returncode != 0:
        return False, _scrub(mk.stderr or "mkdir failed", None)
    proc = run_command(_privileged(build_mount_command(spec, cred)), timeout=45.0)
    if proc.returncode != 0:
        return False, _scrub(proc.stderr or proc.stdout or "mount failed", None)
    return True, ""


def remount_all() -> list[str]:
    """Best-effort remount of managed drives after a reboot (never raises)."""
    mounted = []
    try:
        rows = list_rows()
    except Exception:
        return mounted
    for row in rows:
        try:
            if _mount_entry_for(str(row["mount_point"])):
                continue
            ok, _ = _remount_row(row)
            if ok:
                mounted.append(row["name"])
        except Exception:
            continue
    return mounted


def restore_mount_rows(conn, items: list[Any]) -> int:
    """Backup restore: re-create mount *definitions* only (no mount, no passwords)."""
    count = 0
    root = mount_root()
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        point = str(item.get("mount_point") or root / name)
        protocol = str(item.get("protocol") or "").lower()
        if not _NAME_RE.match(name) or protocol not in VALID_PROTOCOLS or Path(point).parent != root:
            continue
        conn.execute(
            "INSERT OR REPLACE INTO storage_mounts (name, protocol, host, share, mount_point, read_only, guest, username, "
            "domain, has_credentials, options, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (name, protocol, str(item.get("host") or "")[:253], str(item.get("share") or "")[:512], point,
             0 if item.get("read_only") is False else 1, 1 if item.get("guest") else 0,
             str(item.get("username") or "")[:128], str(item.get("domain") or "")[:128],
             str(item.get("options") or "")[:256], time.time()),
        )
        count += 1
    return count


def unmount_all_managed() -> None:
    for row in list_rows():
        try:
            unmount(row)
        except Exception:
            pass


# v1.6.2d: registers GET /api/storage/browse (read-only folder browser for mounted shares).
from backend.storage import browse as _browse  # noqa: E402,F401
