"""Plugin manifest (plugin.json) validation (v1.6.0). See the plugin spec, sections 3, 4 and 6."""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

ID_RE = re.compile(r"^[a-z0-9_]{3,32}$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
KEY_RE = re.compile(r"^[a-z0-9_]{1,64}$")
ZIP_NAME_RE = re.compile(r"^(?P<id>[a-z0-9_]{3,32})_(?P<tier>free|pro)\.zip$")

TIERS = ("free", "pro")
PERMISSIONS: dict[str, str] = {
    "status": "Read system status (CPU, RAM, GPUs)",
    "servers.read": "See your servers and cluster workers",
    "servers.control": "Start, stop and switch models on your servers",
    "chat": "Send chat requests to your models",
    "embeddings": "Create embeddings with your models",
    "images": "Generate images",
    "tools": "Offer tools to models (chat and /v1)",
    "notify": "Show notifications in Anvil",
    "network": "Make outbound internet / network requests",
    "routes.public": "Expose web routes that do not need an Anvil login",
    "subprocess": "Start programs on this machine",
    "speech": "Speech-to-text and text-to-speech",
    "models": "List the models in your library",
    "storage.read": "List folders on your mounted shares (read-only)",
    "listen": "Open its own network port on this machine",
}
SETTING_TYPES = ("text", "number", "bool", "choice", "list", "secret", "model", "server")
PANEL_LABEL_MAX = 24  # v1.6.2a
SETTING_WIDGETS: dict[str, tuple[str, ...]] = {"slider": ("number",), "folder_picker": ("list",)}  # v1.6.2d
PICKER_FORMATS = ("path", "name|path")  # v1.6.2d
REQUIRED = ("id", "name", "version", "description", "anvil_min", "tier", "entry", "permissions")


class ManifestError(ValueError):
    pass


def parse_version(text: str | None) -> tuple[int, ...]:
    """'1.6.0' -> (1, 6, 0); '1.5.10j' -> (1, 5, 10). Letters (hotfix suffixes) are ignored."""
    nums = re.findall(r"\d+", str(text or "").split("-")[0])
    parsed = [int(n) for n in nums[:3]]
    while len(parsed) < 3:
        parsed.append(0)
    return tuple(parsed) if parsed else (0, 0, 0)


def _safe_rel(value: Any, field: str) -> str:
    text = str(value or "").replace("\\", "/").strip()
    p = PurePosixPath(text)
    if not text or p.is_absolute() or any(part in ("", ".", "..") for part in p.parts) or re.match(r"^[A-Za-z]:", text):
        raise ManifestError(f"{field} must be a relative path inside the plugin folder")
    return text


def validate_setting(item: Any, index: int) -> dict:
    if not isinstance(item, dict):
        raise ManifestError(f"settings[{index}] must be an object")
    key = str(item.get("key") or "")
    if not KEY_RE.match(key):
        raise ManifestError(f"settings[{index}].key must be a-z, 0-9 and _")
    kind = str(item.get("type") or "text")
    if kind not in SETTING_TYPES:
        raise ManifestError(f"settings[{index}].type {kind!r} is not one of {', '.join(SETTING_TYPES)}")
    out = dict(item)
    out["key"] = key
    out["type"] = kind
    out["label"] = str(item.get("label") or key)
    # v1.6.2a: "widget": "slider" on a number setting shows an Anvil slider instead of a number box.
    # v1.6.2d: "widget": "folder_picker" on a list setting adds a Browse… button (mounted shares only).
    widget = ""
    if "widget" in item:
        widget = str(item.get("widget") or "").strip().lower()
        allowed_types = SETTING_WIDGETS.get(widget) if widget else None
        if widget and allowed_types is None:
            raise ManifestError(f"settings[{index}].widget must be \"slider\" or \"folder_picker\"")
        if widget and kind not in allowed_types:
            raise ManifestError(f"settings[{index}].widget {widget} is only for type {' or '.join(allowed_types)}")
        if widget:
            out["widget"] = widget
        else:
            out.pop("widget", None)
    if "picker_format" in item:
        if widget != "folder_picker":
            raise ManifestError(f"settings[{index}].picker_format is only for widget folder_picker")
        fmt = str(item.get("picker_format") or "path").strip().lower()
        if fmt not in PICKER_FORMATS:
            raise ManifestError(f"settings[{index}].picker_format must be \"path\" or \"name|path\"")
        out["picker_format"] = fmt
    # v1.6.1a: secret settings can offer a Generate button (prefix + secrets.token_urlsafe(32)).
    if "generate" in item or "generate_prefix" in item:
        if kind != "secret":
            raise ManifestError(f"settings[{index}].generate is only for type secret")
        if "generate" in item and not isinstance(item["generate"], bool):
            raise ManifestError(f"settings[{index}].generate must be true or false")
        prefix = item.get("generate_prefix", "")
        if prefix is None:
            prefix = ""
        if not isinstance(prefix, str) or len(prefix) > 32 or not re.fullmatch(r"[A-Za-z0-9_.\-]*", prefix):
            raise ManifestError(f"settings[{index}].generate_prefix must be up to 32 characters of A-Z a-z 0-9 _ . -")
        out["generate"] = bool(item.get("generate", False))
        out["generate_prefix"] = prefix
    if kind == "choice":
        opts = item.get("options") or []
        if not isinstance(opts, list) or not opts:
            raise ManifestError(f"settings[{index}] (choice) needs options")
        out["options"] = [
            {"value": str(o.get("value")), "label": str(o.get("label") or o.get("value"))} if isinstance(o, dict)
            else {"value": str(o), "label": str(o)}
            for o in opts
        ]
    return out


def validate(data: Any, *, folder_name: str | None = None) -> dict:
    """Return a cleaned manifest or raise ManifestError with a readable reason."""
    if not isinstance(data, dict):
        raise ManifestError("plugin.json must be a JSON object")
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise ManifestError(f"plugin.json is missing: {', '.join(missing)}")
    pid = str(data["id"])
    if not ID_RE.match(pid):
        raise ManifestError("id must be 3-32 characters of a-z, 0-9 and _")
    if folder_name is not None and folder_name != pid:
        raise ManifestError(f"folder name {folder_name!r} must equal id {pid!r}")
    if not SEMVER_RE.match(str(data["version"])):
        raise ManifestError("version must be MAJOR.MINOR.PATCH")
    tier = str(data["tier"])
    if tier not in TIERS:
        raise ManifestError("tier must be \"free\" or \"pro\"")
    perms = data.get("permissions")
    if not isinstance(perms, list) or not all(isinstance(p, str) for p in perms):
        raise ManifestError("permissions must be a list of strings")
    unknown = [p for p in perms if p not in PERMISSIONS]
    if unknown:
        raise ManifestError(f"unknown permission(s): {', '.join(unknown)}")
    requires = data.get("requires") or []
    if not isinstance(requires, list) or not all(isinstance(r, str) and ID_RE.match(r) for r in requires):
        raise ManifestError("requires must be a list of plugin ids")
    settings_raw = data.get("settings") or []
    if not isinstance(settings_raw, list):
        raise ManifestError("settings must be a list")
    settings = [validate_setting(item, i) for i, item in enumerate(settings_raw)]
    keys = [s["key"] for s in settings]
    if len(keys) != len(set(keys)):
        raise ManifestError("settings keys must be unique")
    ui = data.get("ui") or {}
    if not isinstance(ui, dict):
        raise ManifestError("ui must be an object")
    clean_ui = {}
    for slot in ("settings_tab", "page"):
        if ui.get(slot):
            rel = _safe_rel(ui[slot], f"ui.{slot}")
            if not rel.endswith(".js"):
                raise ManifestError(f"ui.{slot} must be a .js file")
            clean_ui[slot] = rel
    # v1.6.2a: ui.panel_label renames the plugin's panel button on the Plugins page (default "Open panel").
    if ui.get("panel_label") is not None:
        if not isinstance(ui["panel_label"], str):
            raise ManifestError("ui.panel_label must be text")
        panel_label = " ".join(ui["panel_label"].split())[:PANEL_LABEL_MAX].strip()
        if panel_label:
            clean_ui["panel_label"] = panel_label
    # v2.0: ui.page_label names the plugin's top-bar tab (default: the plugin name).
    if ui.get("page_label") is not None:
        if not isinstance(ui["page_label"], str):
            raise ManifestError("ui.page_label must be text")
        page_label = " ".join(ui["page_label"].split())[:PANEL_LABEL_MAX].strip()
        if page_label:
            clean_ui["page_label"] = page_label
    out = {
        "id": pid,
        "name": str(data["name"])[:80],
        "version": str(data["version"]),
        "description": str(data["description"])[:300],
        "author": str(data.get("author") or "")[:80],
        "anvil_min": str(data["anvil_min"]),
        "anvil_max": str(data.get("anvil_max") or "") or None,
        "tier": tier,
        "entry": _safe_rel(data["entry"], "entry"),
        "icon": _safe_rel(data["icon"], "icon") if data.get("icon") else None,
        "requires": list(dict.fromkeys(requires)),
        "permissions": list(dict.fromkeys(perms)),
        "settings": settings,
        "ui": clean_ui,
    }
    # v1.6.1: ports the plugin listens on, so the core can check/open the firewall (LDP-113c).
    ports_raw = data.get("ports") or []
    if not isinstance(ports_raw, list):
        raise ManifestError("ports must be a list")
    ports = []
    for i, item in enumerate(ports_raw[:8]):
        if not isinstance(item, dict):
            raise ManifestError(f"ports[{i}] must be an object")
        proto = str(item.get("protocol") or "tcp").lower()
        if proto not in ("tcp", "udp"):
            raise ManifestError(f"ports[{i}].protocol must be tcp or udp")
        clean = {"protocol": proto}
        if item.get("setting"):
            if str(item["setting"]) not in keys:
                raise ManifestError(f"ports[{i}].setting must name one of the plugin's settings")
            clean["setting"] = str(item["setting"])
        for k in ("port", "default"):
            if item.get(k) is not None:
                try:
                    n = int(item[k])
                except (TypeError, ValueError):
                    raise ManifestError(f"ports[{i}].{k} must be a number") from None
                if not 1 <= n <= 65535:
                    raise ManifestError(f"ports[{i}].{k} must be 1-65535")
                clean[k] = n
        if "setting" not in clean and "port" not in clean:
            raise ManifestError(f"ports[{i}] needs a setting or a port")
        if item.get("host_setting"):
            clean["host_setting"] = str(item["host_setting"])
        if item.get("label"):
            clean["label"] = str(item["label"])[:60]
        ports.append(clean)
    if ports:
        out["ports"] = ports
    if not out["entry"].endswith(".py"):
        raise ManifestError("entry must be a .py file")
    return out


def load(folder: Path) -> dict:
    path = Path(folder) / "plugin.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ManifestError("plugin.json is missing") from None
    except (OSError, ValueError) as exc:
        raise ManifestError(f"plugin.json is not valid JSON: {exc}") from None
    return validate(raw, folder_name=Path(folder).name)


def version_ok(manifest: dict, anvil_version: str) -> str | None:
    """None when this Anvil version is supported, else the reason."""
    current = parse_version(anvil_version)
    if parse_version(manifest["anvil_min"]) > current:
        return f"needs Anvil-LLM {manifest['anvil_min']} or newer"
    return None


def version_warning(manifest: dict, anvil_version: str) -> str | None:
    if manifest.get("anvil_max") and parse_version(manifest["anvil_max"]) < parse_version(anvil_version):
        return f"only tested up to Anvil-LLM {manifest['anvil_max']}"
    return None
