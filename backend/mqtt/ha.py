"""Home Assistant MQTT Discovery for Anvil-LLM (sensors, per-instance buttons + model select)."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import __version__, config
from backend.mqtt.client import MQTTClient, MQTTError

router = APIRouter(prefix="/api/mqtt", tags=["mqtt"])

DEFAULTS = {
    "mqtt_enabled": "false",
    "mqtt_host": "",
    "mqtt_port": "1883",
    "mqtt_username": "",
    "mqtt_base_topic": "anvil_llm",
    "mqtt_node_id": "anvil_llm",
    "mqtt_discovery_prefix": "homeassistant",
    "mqtt_interval": "15",
    "mqtt_tls": "false",
}
_HOST_RE = re.compile(r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$")
_TOPIC_RE = re.compile(r"^[A-Za-z0-9_\-]+(?:/[A-Za-z0-9_\-]+){0,4}$")
_NODE_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_USER_RE = re.compile(r"^[^\x00-\x1f]{0,128}$")
MAX_MODEL_OPTIONS = 100

SENSORS = (
    # key, name, unit, icon, state_class
    ("cpu", "CPU", "%", "mdi:cpu-64-bit", "measurement"),
    ("ram", "RAM", "%", "mdi:memory", "measurement"),
    ("gpu", "GPU", "%", "mdi:expansion-card", "measurement"),
    ("vram", "VRAM", "%", "mdi:expansion-card-variant", "measurement"),
    ("tg_tps", "Generation tok/s", "tok/s", "mdi:speedometer", "measurement"),
    ("pp_tps", "Prompt tok/s", "tok/s", "mdi:speedometer-medium", "measurement"),
    ("active_requests", "Active requests", None, "mdi:swap-horizontal", "measurement"),
    ("active_model", "Active model", None, "mdi:brain", None),
    ("server_status", "Server status", None, "mdi:server", None),
)

_state: dict[str, Any] = {"connected": False, "last_error": "", "last_publish": None, "broker": "", "discovery_hash": ""}
_task: asyncio.Task | None = None


# --------------------------------------------------------------------------------------------
# settings (the password lives in a 0600 file, never in SQLite, backups or API responses)
# --------------------------------------------------------------------------------------------
def _password_file() -> Path:
    return config.DATA_DIR / "creds" / "mqtt_password"


def _read_password() -> str:
    try:
        return _password_file().read_text(encoding="utf-8")
    except OSError:
        return ""


def _write_password(value: str) -> None:
    path = _password_file()
    if not value:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(value)
    os.chmod(path, 0o600)


def get_config() -> dict[str, Any]:
    raw = {key: (config.get_setting(key, default) or default) for key, default in DEFAULTS.items()}
    try:
        port = int(raw["mqtt_port"])
    except ValueError:
        port = 1883
    try:
        interval = max(5, min(3600, int(raw["mqtt_interval"])))
    except ValueError:
        interval = 15
    return {
        "enabled": config._as_bool(raw["mqtt_enabled"], False),
        "host": raw["mqtt_host"],
        "port": port if 1 <= port <= 65535 else 1883,
        "username": raw["mqtt_username"],
        "has_password": bool(_read_password()),
        "base_topic": raw["mqtt_base_topic"] if _TOPIC_RE.match(raw["mqtt_base_topic"]) else "anvil_llm",
        "node_id": raw["mqtt_node_id"] if _NODE_RE.match(raw["mqtt_node_id"]) else "anvil_llm",
        "discovery_prefix": raw["mqtt_discovery_prefix"] if _TOPIC_RE.match(raw["mqtt_discovery_prefix"]) else "homeassistant",
        "interval": interval,
        "tls": config._as_bool(raw["mqtt_tls"], False),
    }


def validate_host(host: str) -> str:
    text = str(host or "").strip()
    if not text:
        return ""
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        pass
    if not _HOST_RE.match(text):
        raise ValueError("Broker host must be a hostname or IP address.")
    return text


class MQTTSettingsBody(BaseModel):
    enabled: bool | None = None
    host: str | None = Field(default=None, max_length=253)
    port: int | None = Field(default=None, ge=1, le=65535)
    username: str | None = Field(default=None, max_length=128)
    password: str | None = Field(default=None, max_length=256)
    clear_password: bool = False
    base_topic: str | None = Field(default=None, max_length=120)
    node_id: str | None = Field(default=None, max_length=64)
    discovery_prefix: str | None = Field(default=None, max_length=120)
    interval: int | None = Field(default=None, ge=5, le=3600)
    tls: bool | None = None


def save_config(body: MQTTSettingsBody) -> dict[str, Any]:
    if body.host is not None:
        config.set_setting("mqtt_host", validate_host(body.host))
    if body.port is not None:
        config.set_setting("mqtt_port", str(body.port))
    if body.username is not None:
        if not _USER_RE.match(body.username):
            raise ValueError("Username contains control characters.")
        config.set_setting("mqtt_username", body.username.strip())
    for name, key in (("base_topic", "mqtt_base_topic"), ("discovery_prefix", "mqtt_discovery_prefix")):
        value = getattr(body, name)
        if value is not None:
            value = value.strip().strip("/")
            if not _TOPIC_RE.match(value):
                raise ValueError(f"{name.replace('_', ' ').capitalize()} may only use letters, digits, _ and - (up to 5 levels).")
            config.set_setting(key, value)
    if body.node_id is not None:
        if not _NODE_RE.match(body.node_id.strip()):
            raise ValueError("Node id may only use letters, digits, _ and -.")
        config.set_setting("mqtt_node_id", body.node_id.strip())
    if body.interval is not None:
        config.set_setting("mqtt_interval", str(body.interval))
    if body.tls is not None:
        config.set_setting("mqtt_tls", "true" if body.tls else "false")
    if body.clear_password:
        _write_password("")
    elif body.password:
        if any(ord(ch) < 32 for ch in body.password):
            raise ValueError("Password contains control characters.")
        _write_password(body.password)
    if body.enabled is not None:
        if body.enabled and not get_config()["host"]:
            raise ValueError("Set the broker host before enabling MQTT.")
        config.set_setting("mqtt_enabled", "true" if body.enabled else "false")
    restart_service()
    return status()


def status() -> dict[str, Any]:
    cfg = get_config()
    return {**cfg, "status": {k: v for k, v in _state.items() if k != "discovery_hash"}}


# --------------------------------------------------------------------------------------------
# discovery + state payloads
# --------------------------------------------------------------------------------------------
def topic_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", str(value or ""))[:64] or "server"


def device_info(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "identifiers": [cfg["node_id"]],
        "name": "Anvil-LLM",
        "manufacturer": "Anvil-LLM",
        "model": "Anvil-LLM local LLM server",
        "sw_version": __version__,
    }


def _servers() -> list[dict[str, Any]]:
    try:
        from backend import servers_store

        return [{"id": item["id"], "name": item.get("name") or item["id"]} for item in servers_store.list_configs()]
    except Exception:  # noqa: BLE001
        return []


def _model_options() -> list[str]:
    try:
        from backend.switching import library_models

        names = sorted({str(item.get("name") or "") for item in library_models() if item.get("name")})
    except Exception:  # noqa: BLE001
        names = []
    return names[:MAX_MODEL_OPTIONS]


def discovery_messages(cfg: dict[str, Any] | None = None, servers: list[dict[str, Any]] | None = None,
                       models: list[str] | None = None) -> list[tuple[str, dict[str, Any]]]:
    cfg = cfg or get_config()
    servers = _servers() if servers is None else servers
    models = _model_options() if models is None else models
    base, node, prefix = cfg["base_topic"], cfg["node_id"], cfg["discovery_prefix"]
    device = device_info(cfg)
    availability = {"availability_topic": f"{base}/availability", "payload_available": "online", "payload_not_available": "offline"}
    out: list[tuple[str, dict[str, Any]]] = []
    for key, name, unit, icon, state_class in SENSORS:
        payload = {
            "name": name,
            "unique_id": f"{node}_{key}",
            "object_id": f"{node}_{key}",
            "state_topic": f"{base}/state",
            "value_template": f"{{{{ value_json.{key} }}}}",
            "icon": icon,
            "device": device,
            **availability,
        }
        if unit:
            payload["unit_of_measurement"] = unit
        if state_class:
            payload["state_class"] = state_class
        out.append((f"{prefix}/sensor/{node}/{key}/config", payload))
    for server in servers:
        sid = topic_id(server["id"])
        label = server["name"]
        server_topic = f"{base}/server/{sid}"
        out.append((f"{prefix}/sensor/{node}/{sid}_status/config", {
            "name": f"{label} status", "unique_id": f"{node}_{sid}_status", "object_id": f"{node}_{sid}_status",
            "state_topic": f"{server_topic}/state", "value_template": "{{ value_json.status }}",
            "json_attributes_topic": f"{server_topic}/state", "icon": "mdi:server", "device": device, **availability,
        }))
        for action, icon in (("start", "mdi:play"), ("stop", "mdi:stop"), ("restart", "mdi:restart")):
            out.append((f"{prefix}/button/{node}/{sid}_{action}/config", {
                "name": f"{label} {action}", "unique_id": f"{node}_{sid}_{action}", "object_id": f"{node}_{sid}_{action}",
                "command_topic": f"{server_topic}/command", "payload_press": action, "icon": icon, "device": device, **availability,
            }))
        out.append((f"{prefix}/select/{node}/{sid}_model/config", {
            "name": f"{label} model", "unique_id": f"{node}_{sid}_model", "object_id": f"{node}_{sid}_model",
            "command_topic": f"{server_topic}/model/set", "state_topic": f"{server_topic}/model",
            "options": models or ["(no models)"], "icon": "mdi:swap-horizontal-bold", "device": device, **availability,
        }))
    return out


def state_payload() -> dict[str, Any]:
    from backend.runner.manager import list_runtimes
    from backend.telemetry.collector import get_snapshot

    snap = get_snapshot("all") or {}
    host = snap.get("host") or {}
    gpu = snap.get("gpu") or {}
    tp = snap.get("throughput") or {}
    runtimes = list_runtimes()
    running = [item for item in runtimes if item.get("status") == "running"]
    loading = [item for item in runtimes if item.get("status") == "loading"]
    errored = [item for item in runtimes if item.get("status") == "error"]
    return {
        "cpu": round(float(host.get("cpu_percent") or 0), 1),
        "ram": round(float((host.get("memory") or {}).get("percent") or 0), 1),
        "gpu": round(float(gpu.get("util_percent") or 0), 1),
        "vram": round(float((gpu.get("memory") or {}).get("percent") or 0), 1),
        "tg_tps": round(float(tp.get("tokens_per_sec") or 0), 1),
        "pp_tps": round(float(tp.get("prompt_tokens_per_sec") or 0), 1),
        "active_requests": int(tp.get("inflight_count") or tp.get("active_requests") or 0),
        "active_model": ", ".join(item.get("model_name") or "" for item in running)[:250] or "none",
        "server_status": "running" if running else "loading" if loading else "error" if errored else "idle",
        "version": __version__,
    }


def server_states() -> dict[str, dict[str, Any]]:
    from backend.runner.manager import get_runtime

    out = {}
    for server in _servers():
        runtime = get_runtime(server["id"])
        out[topic_id(server["id"])] = {
            "status": runtime.status if runtime else "stopped",
            "model": (runtime.model_name if runtime else "") or "",
            "port": runtime.port if runtime else None,
            "name": server["name"],
        }
    return out


# --------------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------------
def _server_for_topic(sid_topic: str) -> str | None:
    for server in _servers():
        if topic_id(server["id"]) == sid_topic:
            return server["id"]
    return None


async def handle_command(topic: str, payload: bytes, cfg: dict[str, Any] | None = None) -> str:
    """Execute a Home Assistant command safely. Returns a short result string (for logs/tests)."""
    from backend import servers_store
    from backend.runner import manager

    cfg = cfg or get_config()
    base = cfg["base_topic"] + "/server/"
    if not topic.startswith(base):
        return "ignored"
    rest = topic[len(base):].split("/")
    sid = _server_for_topic(rest[0]) if rest else None
    if not sid:
        return "unknown-server"
    text = payload.decode("utf-8", "replace").strip()[:4096]
    saved = servers_store.get_config(sid) or {}
    start_payload = dict(saved.get("start_payload") or {})
    start_payload["id"] = sid
    label = saved.get("name") or sid
    if rest[1:] == ["command"]:
        action = text.lower()
        if action not in {"start", "stop", "restart"}:
            return "bad-action"
        manager.append_log("INFO", "mqtt", label, f"Home Assistant: {action}")
        if action == "stop":
            if manager.get_runtime(sid):
                await manager.stop_runtime(sid, user=True)
            return "stopped"
        if not start_payload.get("model"):
            manager.append_log("WARN", "mqtt", label, f"cannot {action}: start the server once from the dashboard first")
            return "no-saved-settings"
        body = manager.ServerStartBody(**{k: v for k, v in start_payload.items() if k in manager.ServerStartBody.model_fields})
        if action == "start":
            await manager.start_server(sid, body)
        else:
            await manager.restart_server(sid, body)
        return action
    if rest[1:] == ["model", "set"]:
        from backend import switching

        model = switching.find_library_model(text)
        if not model:
            manager.append_log("WARN", "mqtt", label, "Home Assistant asked for a model that is not in the Library")
            return "unknown-model"
        manager.append_log("INFO", "mqtt", label, f"Home Assistant: swap to {model['name']}")
        if switching.is_pro():
            asyncio.get_running_loop().create_task(_swap_quietly(model["name"], sid))
            return "swapping"
        if not start_payload.get("model"):
            return "no-saved-settings"
        detected, enabled = manager._capabilities_for_model(model["path"])
        start_payload.update(model=model["path"], model_name=model["name"], detected_capabilities=detected, enabled_capabilities=enabled)
        body = manager.ServerStartBody(**{k: v for k, v in start_payload.items() if k in manager.ServerStartBody.model_fields})
        await manager.restart_server(sid, body)
        return "restarting"
    return "ignored"


async def _swap_quietly(model: str, sid: str) -> None:
    from backend import switching
    from backend.runner.manager import append_log

    try:
        await switching.switch_model(model, server_id=sid, reason="mqtt", client="home-assistant")
    except HTTPException as exc:
        append_log("WARN", "mqtt", sid, f"swap failed: {exc.detail}")
    except Exception as exc:  # noqa: BLE001
        append_log("WARN", "mqtt", sid, f"swap failed: {exc}")


# --------------------------------------------------------------------------------------------
# service
# --------------------------------------------------------------------------------------------
def _client(cfg: dict[str, Any], password: str | None = None) -> MQTTClient:
    return MQTTClient(
        cfg["host"], cfg["port"], client_id=f"{cfg['node_id']}-{os.getpid()}", username=cfg["username"],
        password=_read_password() if password is None else password, use_tls=cfg["tls"],
    )


def _discovery_hash(messages: list[tuple[str, dict[str, Any]]]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


async def publish_discovery(client: MQTTClient, cfg: dict[str, Any]) -> int:
    messages = discovery_messages(cfg)
    for topic, payload in messages:
        await client.publish(topic, json.dumps(payload), retain=True)
    _state["discovery_hash"] = _discovery_hash(messages)
    return len(messages)


async def publish_state(client: MQTTClient, cfg: dict[str, Any]) -> None:
    base = cfg["base_topic"]
    await client.publish(f"{base}/state", json.dumps(state_payload()), retain=True)
    for sid, data in server_states().items():
        await client.publish(f"{base}/server/{sid}/state", json.dumps(data), retain=True)
        await client.publish(f"{base}/server/{sid}/model", data["model"] or "", retain=True)
    _state["last_publish"] = time.time()


async def _session(cfg: dict[str, Any]) -> None:
    from backend.runner.manager import append_log

    client = _client(cfg)
    base = cfg["base_topic"]
    await client.connect(will_topic=f"{base}/availability", will_payload=b"offline")
    _state.update(connected=True, last_error="", broker=f"{cfg['host']}:{cfg['port']}")
    try:
        append_log("INFO", "mqtt", "all", f"connected to MQTT broker {cfg['host']}:{cfg['port']}")
        await client.publish(f"{base}/availability", "online", retain=True)
        await publish_discovery(client, cfg)
        await client.subscribe([f"{base}/server/+/command", f"{base}/server/+/model/set", f"{cfg['discovery_prefix']}/status"])

        async def on_message(topic: str, payload: bytes) -> None:
            if topic == f"{cfg['discovery_prefix']}/status" and payload.strip() == b"online":
                await publish_discovery(client, cfg)
                return
            await handle_command(topic, payload, cfg)

        reader = asyncio.create_task(client.loop(on_message))
        try:
            while not reader.done():
                await publish_state(client, cfg)
                if _discovery_hash(discovery_messages(cfg)) != _state.get("discovery_hash"):
                    await publish_discovery(client, cfg)
                await asyncio.wait({reader}, timeout=cfg["interval"])
            reader.result()
        finally:
            reader.cancel()
            try:
                await client.publish(f"{base}/availability", "offline", retain=True)
            except Exception:  # noqa: BLE001
                pass
    finally:
        await client.disconnect()
        _state["connected"] = False


async def _service_loop() -> None:
    backoff = 5.0
    while True:
        cfg = get_config()
        if not cfg["enabled"] or not cfg["host"]:
            _state.update(connected=False)
            await asyncio.sleep(5)
            continue
        try:
            await _session(cfg)
            backoff = 5.0
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _state.update(connected=False, last_error=f"{exc.__class__.__name__}: {exc}"[:300])
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 120.0)


def start_service() -> None:
    global _task
    if os.environ.get("LLM_DASH_MQTT", "1") == "0":
        return
    if _task and not _task.done():
        return
    try:
        _task = asyncio.get_running_loop().create_task(_service_loop(), name="anvil-mqtt")
    except RuntimeError:
        _task = None


def restart_service() -> None:
    global _task
    task = _task
    _task = None
    if task and not task.done():
        task.cancel()
    start_service()


async def stop_service() -> None:
    global _task
    task, _task = _task, None
    if task:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass


async def test_connection(cfg: dict[str, Any], password: str | None = None) -> dict[str, Any]:
    if not cfg.get("host"):
        raise HTTPException(status_code=400, detail="Set the broker host first.")
    client = _client(cfg, password)
    started = time.perf_counter()
    try:
        await client.connect()
        await client.publish(f"{cfg['base_topic']}/test", json.dumps({"from": "Anvil-LLM", "version": __version__}), retain=False)
    except (OSError, MQTTError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not connect to {cfg['host']}:{cfg['port']}: {exc or exc.__class__.__name__}") from exc
    finally:
        await client.disconnect()
    return {"ok": True, "latency_ms": round((time.perf_counter() - started) * 1000, 1), "broker": f"{cfg['host']}:{cfg['port']}"}


# --------------------------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------------------------
@router.get("")
def read_mqtt() -> dict[str, Any]:
    return status()


@router.post("")
def write_mqtt(body: MQTTSettingsBody) -> dict[str, Any]:
    try:
        return save_config(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/test")
async def test_mqtt(body: MQTTSettingsBody | None = None) -> dict[str, Any]:
    cfg = get_config()
    password = None
    if body is not None:
        try:
            if body.host is not None:
                cfg["host"] = validate_host(body.host)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if body.port is not None:
            cfg["port"] = body.port
        if body.username is not None:
            cfg["username"] = body.username.strip()
        if body.tls is not None:
            cfg["tls"] = body.tls
        if body.base_topic and _TOPIC_RE.match(body.base_topic.strip("/")):
            cfg["base_topic"] = body.base_topic.strip("/")
        if body.password:
            password = body.password
    return await test_connection(cfg, password)


@router.get("/discovery")
def preview_discovery() -> dict[str, Any]:
    messages = discovery_messages()
    return {"count": len(messages), "topics": [topic for topic, _ in messages], "state": state_payload()}
