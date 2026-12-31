"""Anvil-LLM plugin loader (v1.6.0). See the plugin spec (sections 1, 8, 9, 15).

* Plugins live in ``<data>/plugins/<id>/``. First-party built-ins ship in ``backend/builtin_plugins/``.
* ``plugin.sig`` is verified when a plugin is installed and again every time Anvil starts. Only
  public keys are embedded in Anvil (the licence public keys).
* An installed plugin without a valid signature still loads if the user installed it by hand, but
  it is flagged with a big warning and is ALWAYS treated as Free, whatever its manifest says.
* A signed Pro plugin also needs the core Pro licence; Pro-only ctx calls check the licence in core.
* Plugin code runs in-process. Every call into a plugin (import, setup, teardown, event handlers,
  routes, tools, background tasks) is wrapped so an exception is logged and marks the plugin
  failed instead of taking Anvil down.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import inspect
import json
import logging
import shutil
import sys
import time
import types
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.plugins import manifest as mf
from backend.plugins import signature

log = logging.getLogger("anvil.plugins")

BUILTIN_DIR = Path(__file__).resolve().parent.parent / "builtin_plugins"
SETUP_TIMEOUT = 15.0
TEARDOWN_TIMEOUT = 10.0
EVENTS = {
    "anvil_started", "anvil_stopping", "server_started", "server_stopped", "server_failed", "model_loaded",
    "model_switched", "download_finished", "download_failed", "request_finished", "worker_connected",
    "tools_changed",
    "worker_disconnected", "licence_changed", "settings_changed", "before_chat", "route_model", "release_vram",
}
RELEASE_VRAM_TIMEOUT = 8.0


def plugins_dir() -> Path:
    from backend import config

    return Path(config.DATA_DIR) / "plugins"


def plugin_data_root() -> Path:
    from backend import config

    return Path(config.DATA_DIR) / "plugin_data"


def deps_dir(plugin_id: str) -> Path:
    from backend import config

    return Path(config.DATA_DIR) / "plugin_deps" / plugin_id


@dataclass
class PluginRecord:
    id: str
    folder: Path
    source: str  # "builtin" | "installed"
    manifest: dict | None = None
    manifest_error: str | None = None
    sig_state: str = "unsigned"  # signed | unsigned | invalid | builtin
    sig_reasons: list[str] = field(default_factory=list)
    signer: str | None = None
    enabled: bool = False
    state: str = "off"  # off | running | failed | blocked | loading
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    ctx: Any = None
    module_prefix: str = ""
    private_app: Any = None
    public_app: Any = None
    loaded_at: float = 0.0
    logs: deque = field(default_factory=lambda: deque(maxlen=200))
    firewall: dict | None = None  # v1.6.1: last port/firewall report (LDP-113c)

    @property
    def declared_tier(self) -> str:
        return (self.manifest or {}).get("tier") or "free"

    @property
    def effective_tier(self) -> str:
        """Unsigned or badly signed installed plugins are always Free."""
        if self.source == "builtin" or self.sig_state == "signed":
            return self.declared_tier
        return "free"

    @property
    def trusted(self) -> bool:
        return self.source == "builtin" or self.sig_state == "signed"

    def add_log(self, level: str, text: str) -> None:
        self.logs.append({"ts": time.time(), "level": level, "message": str(text)[:2000]})

    def _packages_state(self) -> dict:
        """v1.6.2: plugin card notice "Needs Python packages" (requirements.txt not installed yet)."""
        if not (self.folder / "requirements.txt").is_file():
            return {"packages_installed": False, "needs_packages": False}
        target = deps_dir(self.id)
        try:
            installed = target.is_dir() and any(target.iterdir())
        except OSError:
            installed = False
        return {"packages_installed": installed,
                "needs_packages": (not installed) or _module_missing(self.error or self.manifest_error or "")}

    def public(self) -> dict:
        m = self.manifest or {}
        ctx = self.ctx
        return {
            "id": self.id,
            "name": m.get("name") or self.id,
            "version": m.get("version"),
            "description": m.get("description") or "",
            "author": m.get("author") or "",
            "tier": self.declared_tier,
            "effective_tier": self.effective_tier,
            "source": self.source,
            "signed": self.sig_state == "signed",
            "signature": self.sig_state,
            "signature_reasons": self.sig_reasons[:12],
            "signer": self.signer[:16] if self.signer else None,
            "trusted": self.trusted,
            "enabled": self.enabled,
            "state": self.state,
            "error": self.error or self.manifest_error,
            "warnings": list(self.warnings),
            "permissions": [{"id": p, "label": mf.PERMISSIONS.get(p, p)} for p in m.get("permissions") or []],
            "requires": m.get("requires") or [],
            "settings_schema": [_schema_public(s) for s in m.get("settings") or []],
            "ui": m.get("ui") or {},
            "icon": m.get("icon") or "",
            "has_ui_css": bool(m.get("ui", {}).get("settings_tab") or m.get("ui", {}).get("page"))
            and any((self.folder / Path(p).parent / "panel.css").is_file() for k, p in (m.get("ui") or {}).items() if k in ("settings_tab", "page")),  # v1.6.2a: skip ui.panel_label
            "listeners": ctx.listeners() if ctx is not None else [],
            "tools": [],
            "has_requirements": (self.folder / "requirements.txt").is_file(),
            **self._packages_state(),
            "loaded_at": self.loaded_at or None,
            "ports": m.get("ports") or [],
            "firewall": self.firewall,
            "licence_locked": self.effective_tier == "pro" and not PluginManager.licence_is_pro(),
            "licence_lock_reason": (
                "Needs a Pro licence" if self.effective_tier == "pro" and not PluginManager.licence_is_pro() else ""
            ),
        }


def _module_missing(text: str) -> bool:
    low = str(text or "").lower()
    return "no module named" in low or "modulenotfounderror" in low


def _schema_public(item: dict) -> dict:
    return {k: v for k, v in item.items() if k != "default" or item.get("type") != "secret"}


def _bool_setting(key: str, default: bool) -> bool:
    from backend.config import get_setting

    raw = get_setting(key, None)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


class PluginManager:
    def __init__(self) -> None:
        self.records: dict[str, PluginRecord] = {}
        self._lock: asyncio.Lock | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.started = False

    # ------------------------------------------------------------------ helpers
    @property
    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @staticmethod
    def licence_is_pro() -> bool:
        try:
            from backend.licensing.gate import effective_tier

            return effective_tier() == "pro"
        except Exception:  # noqa: BLE001
            return False

    def log_for(self, plugin_id: str, level: str, text: str) -> None:
        rec = self.records.get(plugin_id)
        if rec is not None:
            rec.add_log(level, text)
        log.log(logging.ERROR if level == "ERROR" else logging.WARNING if level == "WARN" else logging.INFO,
                "[plugin:%s] %s", plugin_id, text)
        if level in {"WARN", "ERROR"}:
            try:
                from backend.runner.manager import append_log

                append_log(level, f"plugin:{plugin_id}", "plugins", text)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ discovery
    def _read_record(self, folder: Path, source: str) -> PluginRecord:
        rec = PluginRecord(id=folder.name, folder=folder, source=source)
        try:
            rec.manifest = mf.load(folder)
        except mf.ManifestError as exc:
            rec.manifest_error = str(exc)
            rec.state = "failed"
            rec.error = str(exc)
        if source == "builtin":
            rec.sig_state = "builtin"
        else:
            try:
                result = signature.verify_folder(folder)
                rec.signer = result.signer
                if result.ok:
                    rec.sig_state = "signed"
                else:
                    rec.sig_state = "invalid" if result.has_sig else "unsigned"
                    rec.sig_reasons = list(result.reasons)
            except Exception as exc:  # noqa: BLE001
                rec.sig_state = "invalid"
                rec.sig_reasons = [f"signature check failed: {exc}"]
        rec.enabled = _bool_setting(f"plugin_enabled:{rec.id}", False)
        if rec.manifest:
            from backend import __version__

            warn = mf.version_warning(rec.manifest, __version__)
            if warn:
                rec.warnings.append(warn)
        if rec.sig_state == "unsigned":
            rec.warnings.append("Not approved by Anvil: this plugin is not signed. It runs as Free and has full access to what its permissions allow. Only keep it if you trust where it came from.")
        elif rec.sig_state == "invalid":
            rec.warnings.append("Signature check FAILED: the files were changed after the plugin was signed, or the signature is not from Anvil. It runs as Free. Reinstall it from the catalogue if you did not change it yourself.")
        if rec.manifest and rec.declared_tier == "pro" and not rec.trusted:
            rec.warnings.append("This plugin says it is Pro, but unsigned plugins are always treated as Free, so Pro features are off.")
        return rec

    def discover(self) -> None:
        """(Re)read every plugin folder and verify signatures. Running plugins keep running."""
        found: dict[str, PluginRecord] = {}
        roots = [(BUILTIN_DIR, "builtin"), (plugins_dir(), "installed")]
        for root, source in roots:
            if not root.is_dir():
                continue
            for folder in sorted(root.iterdir()):
                if not folder.is_dir() or folder.name.startswith((".", "_")) or folder.is_symlink():
                    continue
                if folder.name in found:
                    # an installed copy never overrides a built-in with the same id
                    continue
                found[folder.name] = self._read_record(folder, source)
        for pid, rec in found.items():
            old = self.records.get(pid)
            if old is not None and old.state in {"running", "loading"}:
                # keep the live objects; refresh signature/manifest info only if the folder is the same
                old.sig_state, old.sig_reasons, old.signer = rec.sig_state, rec.sig_reasons, rec.signer
                old.warnings = rec.warnings
                found[pid] = old
        for pid, old in self.records.items():
            if pid not in found and old.state in {"running", "loading"}:
                found[pid] = old
        self.records = found

    def refresh_one(self, plugin_id: str) -> PluginRecord | None:
        for root, source in ((BUILTIN_DIR, "builtin"), (plugins_dir(), "installed")):
            folder = root / plugin_id
            if folder.is_dir():
                rec = self._read_record(folder, source)
                self.records[plugin_id] = rec
                return rec
        self.records.pop(plugin_id, None)
        return None

    # ------------------------------------------------------------------ settings
    def settings_for(self, plugin_id: str, *, include_secrets: bool) -> dict:
        from backend.config import get_setting

        rec = self.records.get(plugin_id)
        schema = ((rec.manifest or {}).get("settings") or []) if rec else []
        try:
            saved = json.loads(get_setting(f"plugin_settings:{plugin_id}", "{}") or "{}")
        except ValueError:
            saved = {}
        saved = saved if isinstance(saved, dict) else {}
        out: dict[str, Any] = {}
        for item in schema:
            key = item["key"]
            value = saved.get(key, item.get("default", [] if item["type"] == "list" else (False if item["type"] == "bool" else None)))
            if item["type"] == "secret" and not include_secrets:
                out[key] = {"set": bool(value)}
            else:
                out[key] = value
        return out

    def save_settings(self, plugin_id: str, patch: dict) -> tuple[dict, list[str]]:
        from backend.config import get_setting, set_setting

        rec = self.records.get(plugin_id)
        if rec is None or not rec.manifest:
            raise KeyError(plugin_id)
        schema = {s["key"]: s for s in rec.manifest.get("settings") or []}
        try:
            saved = json.loads(get_setting(f"plugin_settings:{plugin_id}", "{}") or "{}")
        except ValueError:
            saved = {}
        saved = saved if isinstance(saved, dict) else {}
        current = self.settings_for(plugin_id, include_secrets=True)
        changed: list[str] = []
        for key, value in (patch or {}).items():
            item = schema.get(key)
            if item is None:
                raise ValueError(f"unknown setting {key!r}")
            if item["type"] == "secret" and value is None:
                continue  # unchanged
            value = _coerce_setting(item, value)
            if current.get(key) != value:
                changed.append(key)
            saved[key] = value
        for key, item in schema.items():
            if item.get("required") and item["type"] != "bool" and saved.get(key, item.get("default")) in (None, "", []):
                raise ValueError(f"{item.get('label') or key} is required")
        set_setting(f"plugin_settings:{plugin_id}", json.dumps(saved))
        if changed and rec.state == "running" and rec.ctx is not None:
            self._spawn(rec.ctx._dispatch("settings_changed", {"changed": changed}))
        return self.settings_for(plugin_id, include_secrets=False), changed

    # ------------------------------------------------------------------ events
    def _spawn(self, coro) -> None:
        loop = self.loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None:
            running.create_task(coro)
        elif loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(coro, loop)
        else:
            coro.close()

    def emit(self, event: str, payload: dict | None = None) -> None:
        """Send an event to every running plugin. Safe from sync or async code, any thread."""
        if event not in EVENTS:
            return
        data = dict(payload or {})
        for rec in list(self.records.values()):
            if rec.state == "running" and rec.ctx is not None and rec.ctx._handlers.get(event):
                self._spawn(rec.ctx._dispatch(event, data))

    async def release_vram(self, gpu_index: int | None = None, reason: str = "") -> None:
        """v1.8.1h: ask every running plugin to drop GPU memory. Best-effort and never raises."""
        payload = {"gpu_index": gpu_index, "reason": str(reason or "")}
        for rec in list(self.records.values()):
            if rec.state != "running" or rec.ctx is None:
                continue
            await self._release_plugin_vram(rec, payload)

    async def _release_plugin_vram(self, rec: PluginRecord, payload: dict) -> None:
        ctx = rec.ctx
        module = getattr(rec, "_module", None)
        hook = getattr(module, "release_vram", None) if module is not None else None
        if callable(hook):
            try:
                result = _call_release_vram(hook, ctx, payload)
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=RELEASE_VRAM_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                self.log_for(rec.id, "WARN", f"release_vram failed: {type(exc).__name__}: {exc}")
        if ctx is None:
            return
        for handler in list(getattr(ctx, "_handlers", {}).get("release_vram") or []):
            try:
                result = handler(dict(payload))
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=RELEASE_VRAM_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                self.log_for(rec.id, "WARN", f"release_vram handler failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        plugins_dir().mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self.discover)
        async with self.lock:
            for pid in self._load_order([p for p, r in self.records.items() if r.enabled]):
                await self._load(pid)
        self.started = True
        for pid, rec in list(self.records.items()):
            if rec.state == "running" and ((rec.manifest or {}).get("ports") or "listen" in ((rec.manifest or {}).get("permissions") or [])):
                self._spawn(self._firewall_after_enable(pid, delay=10.0))
        from backend import __version__

        self.emit("anvil_started", {"version": __version__})

    async def stop(self) -> None:
        self.emit("anvil_stopping", {})
        await asyncio.sleep(0)
        async with self.lock:
            for pid in reversed(self._load_order([p for p, r in self.records.items() if r.state == "running"])):
                await self._unload(pid, state="off")

    def _load_order(self, ids: list[str]) -> list[str]:
        order: list[str] = []
        visiting: set[str] = set()
        bad: set[str] = set()

        def visit(pid: str, chain: list[str]) -> bool:
            if pid in order:
                return True
            if pid in visiting:
                for item in chain[chain.index(pid):]:
                    bad.add(item)
                return False
            rec = self.records.get(pid)
            if rec is None or not rec.manifest:
                return False
            visiting.add(pid)
            ok = all(visit(req, chain + [req]) for req in rec.manifest.get("requires") or [])
            visiting.discard(pid)
            if ok and pid not in bad:
                order.append(pid)
            return ok and pid not in bad

        for pid in ids:
            visit(pid, [pid])
        for pid in bad:
            rec = self.records.get(pid)
            if rec is not None:
                rec.state, rec.error = "failed", "circular 'requires' between plugins"
        return order

    def _block_reason(self, rec: PluginRecord) -> str | None:
        from backend import __version__

        if not rec.manifest:
            return rec.manifest_error or "plugin.json is invalid"
        reason = mf.version_ok(rec.manifest, __version__)
        if reason:
            return reason
        if rec.effective_tier == "pro" and not self.licence_is_pro():
            return "needs a Pro licence"
        for req in rec.manifest.get("requires") or []:
            dep = self.records.get(req)
            if dep is None or dep.state != "running":
                return f"needs the plugin '{req}' to be installed and enabled first"
        return None

    def _purge_modules(self, prefix: str) -> None:
        if not prefix:
            return
        for name in [n for n in sys.modules if n == prefix or n.startswith(prefix + ".")]:
            sys.modules.pop(name, None)

    def _import_entry(self, rec: PluginRecord):
        prefix = f"anvil_plugin_{rec.id}"
        self._purge_modules(prefix)
        pkg = types.ModuleType(prefix)
        pkg.__path__ = [str(rec.folder)]  # type: ignore[attr-defined]
        pkg.__package__ = prefix
        sys.modules[prefix] = pkg
        deps = deps_dir(rec.id)
        if deps.is_dir() and str(deps) not in sys.path:
            sys.path.append(str(deps))
        entry = rec.manifest["entry"]
        mod_name = prefix + "." + entry[:-3].replace("/", ".")
        path = rec.folder / entry
        if not path.is_file():
            raise FileNotFoundError(f"entry file {entry} is missing")
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {entry}")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = prefix
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        rec.module_prefix = prefix
        return module

    async def _load(self, plugin_id: str) -> None:
        from backend.plugins.context import PluginContext

        rec = self.records.get(plugin_id)
        if rec is None:
            return
        if rec.state == "running":
            return
        # Re-verify right before loading (every start and every enable).
        if rec.source == "installed":
            fresh = await asyncio.to_thread(self._read_record, rec.folder, "installed")
            fresh.enabled = rec.enabled
            fresh.logs = rec.logs
            self.records[plugin_id] = rec = fresh
        reason = self._block_reason(rec)
        if reason:
            rec.state = "blocked" if reason == "needs a Pro licence" else "failed"
            rec.error = reason
            rec.add_log("WARN", f"not loaded: {reason}")
            return
        rec.state, rec.error = "loading", None
        ctx = None
        try:
            module = await asyncio.to_thread(self._import_entry, rec)
            setup = getattr(module, "setup", None)
            if not callable(setup):
                raise AttributeError("the entry file has no setup(ctx) function")
            ctx = PluginContext(rec, self)
            rec.ctx = ctx
            started = time.monotonic()
            from backend.plugins import tools as plugin_tools

            plugin_tools.begin_batch()
            try:
                result = setup(ctx)
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=SETUP_TIMEOUT)
            finally:
                plugin_tools.end_batch()
            took = time.monotonic() - started
            if took > 5:
                ctx.log.warning("setup() took %.1fs; plugins should return in under 5s and use ctx.background()", took)
            rec._module = module  # type: ignore[attr-defined]
            rec.private_app, rec.public_app = self._build_apps(rec, ctx)
            rec.state, rec.loaded_at = "running", time.time()
            rec.add_log("INFO", f"started (v{rec.manifest['version']}, {rec.effective_tier}, {rec.sig_state})")
        except BaseException as exc:  # noqa: BLE001  # includes SystemExit from bad plugin code
            if isinstance(exc, asyncio.CancelledError):
                raise
            msg = "setup() took too long" if isinstance(exc, asyncio.TimeoutError) else f"{type(exc).__name__}: {exc}"
            rec.state, rec.error = "failed", msg[:500]
            self.log_for(plugin_id, "ERROR", f"failed to start: {msg}")
            if ctx is not None:
                with contextlib.suppress(BaseException):
                    await ctx._shutdown()
            self._drop_tts_providers(plugin_id)
            self._drop_temps(plugin_id)
            rec.ctx = None
            rec.private_app = rec.public_app = None
            self._purge_modules(rec.module_prefix)

    def _drop_temps(self, plugin_id: str) -> None:
        """v1.6.2j / v1.8.0g: a stopped plugin's temperatures and stats leave the Telemetry card."""
        try:
            from backend.telemetry import collector

            collector.clear_plugin_temps(plugin_id)
            collector.clear_plugin_stats(plugin_id)
        except Exception:  # noqa: BLE001
            pass

    def _drop_tts_providers(self, plugin_id: str) -> None:
        """v1.6.2g: a stopped / disabled / reloading plugin's TTS backends leave the picker straight away."""
        try:
            from backend.engines import tts_providers

            gone = tts_providers.unregister_owner(plugin_id)
        except Exception:  # noqa: BLE001
            return
        if gone:
            self.log_for(plugin_id, "INFO", f"Text-to-Speech backend removed: {', '.join(gone)} (Anvil falls back to Piper / Kokoro)")

    def _build_apps(self, rec: PluginRecord, ctx) -> tuple[Any, Any]:
        from fastapi import FastAPI

        private = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        private.include_router(ctx.router)
        public = None
        if ctx._has_public:
            public = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
            public.include_router(ctx._public_router)
        return private, public

    async def _unload(self, plugin_id: str, *, state: str = "off") -> None:
        rec = self.records.get(plugin_id)
        if rec is None or rec.ctx is None:
            if rec is not None and rec.state in {"running", "loading"}:
                rec.state = state
            return
        ctx = rec.ctx
        module = getattr(rec, "_module", None)
        teardown = getattr(module, "teardown", None) if module is not None else None
        if callable(teardown):
            try:
                result = teardown(ctx)
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=TEARDOWN_TIMEOUT)
            except BaseException as exc:  # noqa: BLE001
                if isinstance(exc, asyncio.CancelledError):
                    raise
                self.log_for(plugin_id, "ERROR", f"teardown failed: {type(exc).__name__}: {exc}")
        with contextlib.suppress(BaseException):
            await ctx._shutdown()
        self._drop_tts_providers(plugin_id)
        self._drop_temps(plugin_id)
        rec.ctx = None
        rec.private_app = rec.public_app = None
        rec._module = None  # type: ignore[attr-defined]
        self._purge_modules(rec.module_prefix)
        rec.state = state
        rec.add_log("INFO", "stopped")

    # ------------------------------------------------------------------ public operations
    async def set_enabled(self, plugin_id: str, enabled: bool) -> PluginRecord:
        from backend.config import set_setting

        async with self.lock:
            rec = self.records.get(plugin_id)
            if rec is None:
                raise KeyError(plugin_id)
            rec.enabled = bool(enabled)
            set_setting(f"plugin_enabled:{plugin_id}", "true" if enabled else "false")
            if enabled:
                await self._load(plugin_id)
                if self.records[plugin_id].state == "running":
                    self._spawn(self._firewall_after_enable(plugin_id))
            else:
                # stop anything that depends on it first
                for other in list(self.records.values()):
                    if other.state == "running" and plugin_id in ((other.manifest or {}).get("requires") or []):
                        await self._unload(other.id, state="failed")
                        other.error = f"needs the plugin '{plugin_id}', which was disabled"
                await self._unload(plugin_id, state="off")
                rec.error = None
            return self.records[plugin_id]

    async def _firewall_after_enable(self, plugin_id: str, delay: float = 3.0) -> None:
        """v1.6.1 (LDP-113c): a plugin with its own port was enabled; let ufw allow the LAN."""
        await asyncio.sleep(delay)  # give the plugin time to open its listener
        rec = self.records.get(plugin_id)
        if rec is None or rec.state != "running":
            return
        try:
            from backend.plugins import firewall

            if not firewall.plugin_ports(rec):
                return
            report = await asyncio.to_thread(firewall.open_ports, rec)
            rec.firewall = report
            for item in report.get("ports") or []:
                if item.get("state") == "opened":
                    rec.add_log("INFO", f"firewall: allowed {item['protocol']}/{item['port']} from {report.get('subnet')}")
                elif item.get("state") in {"blocked", "unknown"}:
                    rec.add_log("WARN", f"port {item['port']} may be blocked by the firewall. Run: {item['command']}")
        except Exception as exc:  # noqa: BLE001
            rec.add_log("WARN", f"firewall check failed: {exc}")

    async def reload(self, plugin_id: str) -> PluginRecord:
        async with self.lock:
            await self._unload(plugin_id, state="off")
            rec = self.refresh_one(plugin_id)
            if rec is None:
                raise KeyError(plugin_id)
            if rec.enabled:
                await self._load(plugin_id)
            return self.records[plugin_id]

    async def on_licence_change(self, tier: str) -> None:
        """Called by the licence watcher when the tier changes."""
        async with self.lock:
            for rec in list(self.records.values()):
                if rec.effective_tier != "pro":
                    continue
                if tier != "pro" and rec.state == "running":
                    await self._unload(rec.id, state="blocked")
                    rec.error = "needs a Pro licence"
                elif tier != "pro" and rec.enabled:
                    rec.state = "blocked"
                    rec.error = "needs a Pro licence"
                elif tier == "pro" and rec.enabled and rec.state in {"blocked", "off"}:
                    await self._load(rec.id)
        self.emit("licence_changed", {"tier": tier})

    def list_public(self) -> list[dict]:
        from backend.plugins import tools

        by_plugin: dict[str, list[dict]] = {}
        for tool in tools.all_tools():
            by_plugin.setdefault(tool.plugin_id, []).append({"name": tool.full_name, "description": tool.description, "read_only": tool.read_only})
        out = []
        for rec in sorted(self.records.values(), key=lambda r: ((r.manifest or {}).get("name") or r.id).lower()):
            item = rec.public()
            item["tools"] = by_plugin.get(rec.id, [])
            out.append(item)
        return out

    # ------------------------------------------------------------------ routing
    def is_public_path(self, path: str) -> bool:
        parts = path.split("/", 5)  # ['', 'api', 'plugins', '<id>', 'public', ...]
        if len(parts) < 5 or parts[4] != "public":
            return False
        rec = self.records.get(parts[3])
        return bool(rec and rec.state == "running" and rec.public_app is not None
                    and "routes.public" in (rec.manifest or {}).get("permissions", []))

    async def dispatch(self, scope, receive, send) -> bool:
        """Serve /api/plugins/<id>/... Returns False when the path isn't a plugin route."""
        path = scope.get("path") or ""
        if not path.startswith("/api/plugins/"):
            return False
        rest = path[len("/api/plugins/"):]
        pid, _, sub = rest.partition("/")
        sub = "/" + sub
        rec = self.records.get(pid)
        if rec is None or rec.state != "running" or rec.private_app is None:
            await _json(scope, receive, send, 404, {"detail": f"Plugin '{pid}' is not running."})
            return True
        app = rec.private_app
        if sub == "/public" or sub.startswith("/public/"):
            if rec.public_app is None or "routes.public" not in rec.manifest.get("permissions", []):
                await _json(scope, receive, send, 404, {"detail": "Not Found"})
                return True
            app = rec.public_app
            sub = sub[len("/public"):] or "/"
        child = dict(scope)
        child["path"] = sub
        child["raw_path"] = sub.encode("utf-8")
        child["root_path"] = ""
        started = {"v": False}

        async def guarded_send(message):
            if message.get("type") in {"http.response.start", "websocket.accept"}:
                started["v"] = True
            await send(message)

        try:
            await app(child, receive, guarded_send)
        except Exception as exc:  # noqa: BLE001
            self.log_for(pid, "ERROR", f"route {sub} failed: {type(exc).__name__}: {exc}")
            if not started["v"] and scope.get("type") == "http":
                with contextlib.suppress(Exception):
                    await _json(scope, receive, send, 500, {"detail": f"Plugin '{pid}' failed handling this request."})
        return True


async def _json(scope, receive, send, status: int, body: dict) -> None:
    if scope.get("type") == "websocket":
        await send({"type": "websocket.close", "code": 4404})
        return
    from starlette.responses import JSONResponse

    await JSONResponse(body, status_code=status)(scope, receive, send)


def _coerce_setting(item: dict, value: Any) -> Any:
    kind = item["type"]
    label = item.get("label") or item["key"]
    if kind == "bool":
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if kind == "number":
        if value in (None, ""):
            return item.get("default")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number") from None
        if item.get("min") is not None and num < float(item["min"]):
            raise ValueError(f"{label} must be at least {item['min']}")
        if item.get("max") is not None and num > float(item["max"]):
            raise ValueError(f"{label} must be at most {item['max']}")
        return int(num) if num.is_integer() and not isinstance(item.get("step"), float) else num
    if kind == "list":
        if isinstance(value, str):
            value = [line.strip() for line in value.splitlines() if line.strip()]
        if not isinstance(value, list):
            raise ValueError(f"{label} must be a list")
        return [str(v)[:2000] for v in value][:500]
    if kind == "choice":
        allowed = {o["value"] for o in item.get("options") or []}
        if str(value) not in allowed:
            raise ValueError(f"{label} must be one of {', '.join(sorted(allowed))}")
        return str(value)
    text = "" if value is None else str(value)
    limit = int(item.get("max_length") or 10000)
    return text[:limit]


_MANAGER: PluginManager | None = None


def _call_release_vram(hook, ctx, payload: dict):
    """Call a plugin's release_vram with whatever signature it declared."""
    gpu_index = payload.get("gpu_index")
    reason = payload.get("reason") or ""
    try:
        params = inspect.signature(hook).parameters
    except (TypeError, ValueError):
        params = {}
    names = set(params)
    accepts_var = any(p.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD} for p in params.values())
    kwargs = {}
    if accepts_var or "gpu_index" in names:
        kwargs["gpu_index"] = gpu_index
    if accepts_var or "reason" in names:
        kwargs["reason"] = reason
    if "ctx" in names:
        return hook(ctx, **kwargs)
    positional = [p for p in params.values() if p.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}]
    if positional and positional[0].name not in {"gpu_index", "reason"}:
        return hook(ctx, **kwargs)
    if kwargs or not positional:
        return hook(**kwargs)
    return hook(payload)


def get_manager() -> PluginManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = PluginManager()
    return _MANAGER


def emit(event: str, payload: dict | None = None) -> None:
    """Fire-and-forget event for core code. Never raises."""
    try:
        if _MANAGER is not None:
            _MANAGER.emit(event, payload)
    except Exception:  # noqa: BLE001
        pass


def is_public_plugin_path(path: str) -> bool:
    try:
        return _MANAGER is not None and _MANAGER.is_public_path(path)
    except Exception:  # noqa: BLE001
        return False


class PluginDispatchMiddleware:
    """Pure ASGI: hands /api/plugins/<id>/... to the plugin's own routes (after auth has run)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") in {"http", "websocket"} and (scope.get("path") or "").startswith("/api/plugins/"):
            if scope["type"] == "websocket" and not _websocket_allowed(scope):
                await send({"type": "websocket.close", "code": 4401})
                return
            if await get_manager().dispatch(scope, receive, send):
                return
        await self.app(scope, receive, send)


def _websocket_allowed(scope) -> bool:
    """Websockets skip the HTTP auth guard, so check the login cookie here."""
    try:
        from starlette.requests import HTTPConnection

        from backend.auth import COOKIE_NAME, login_is_required, user_from_token

        if not login_is_required():
            return True
        conn = HTTPConnection(scope)
        if user_from_token(conn.cookies.get(COOKIE_NAME)):
            return True
        return is_public_plugin_path(scope.get("path") or "")
    except Exception:  # noqa: BLE001
        return False
