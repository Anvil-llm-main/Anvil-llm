"""Where a llama-server's layers actually run (local CPU/GPU and/or RPC workers)."""

from __future__ import annotations

from typing import Any

# llama.cpp treats these n-gpu-layers values as "all layers".
_ALL_LAYERS = {99, 999, -1}


def _offload_layers(runtime: Any) -> int:
    try:
        layers = int(getattr(runtime, "layers", 0) or 0)
    except (TypeError, ValueError):
        layers = 0
    config = getattr(runtime, "config", None) or {}
    if isinstance(config, dict) and config.get("layers") is not None:
        try:
            layers = int(config.get("layers") or 0)
        except (TypeError, ValueError):
            pass
    extra = str(getattr(runtime, "extra_flags", "") or "")
    if not extra and isinstance(config, dict):
        extra = str(config.get("extra_flags") or "")
    tokens = extra.replace("=", " ").split()
    for flag in ("--n-gpu-layers", "-ngl"):
        if flag not in tokens:
            continue
        index = tokens.index(flag)
        if index + 1 < len(tokens):
            try:
                layers = int(tokens[index + 1])
            except ValueError:
                pass
    return layers


def _model_layers(runtime: Any) -> int:
    path = str(getattr(runtime, "model", "") or "").strip()
    if not path:
        return 0
    try:
        from pathlib import Path

        from backend.models.gguf_info import describe_info

        info = describe_info(Path(path))
        return int((info or {}).get("block_count") or 0)
    except Exception:  # noqa: BLE001
        return 0


def _rpc_names(runtime: Any) -> list[str]:
    ids = [str(item) for item in (getattr(runtime, "rpc_workers", None) or []) if item]
    endpoints = [str(item) for item in (getattr(runtime, "rpc_endpoints", None) or []) if item]
    if not ids and not endpoints:
        return []
    names: list[str] = []
    seen: set[str] = set()
    try:
        from backend.cluster import store
        from backend.cluster.master import _worker_label
    except Exception:  # noqa: BLE001
        store = None  # type: ignore[assignment]
        _worker_label = None  # type: ignore[assignment]
    for wid in ids:
        label = wid
        if store is not None and _worker_label is not None:
            try:
                label = _worker_label(store.get_worker(wid), wid)
            except Exception:  # noqa: BLE001
                label = wid
        if label and label not in seen:
            seen.add(label)
            names.append(label)
    if names:
        return names
    return ["RPC GPU"] if endpoints or ids else []


def _full_rpc_offload(runtime: Any, layers: int) -> bool:
    if layers <= 0:
        return False
    if layers in _ALL_LAYERS or layers >= 99:
        return True
    known = _model_layers(runtime)
    if known > 0:
        return layers >= known
    # Unknown depth: offloaded layers run on the worker; only call it a partial
    # split when we know the model has more layers than n-gpu-layers.
    return True


def placement_label(runtime: Any) -> str:
    """Short label for the in-flight row, e.g. ``RPC worker name``, ``RPC GPU``, ``CPU + RPC``."""
    if runtime is None:
        return "CPU"
    try:
        from backend.runner.llama import host_has_gpu

        local_gpu = bool(host_has_gpu())
    except Exception:  # noqa: BLE001
        local_gpu = False
    names = _rpc_names(runtime)
    rpc_active = bool(names or getattr(runtime, "rpc_endpoints", None) or getattr(runtime, "rpc_workers", None))
    layers = _offload_layers(runtime)
    worker_only = False
    if rpc_active and getattr(runtime, "rpc_endpoints", None):
        try:
            from backend.cluster.master import rpc_worker_only_enabled

            worker_only = rpc_worker_only_enabled(runtime)
        except Exception:  # noqa: BLE001
            worker_only = bool(getattr(runtime, "rpc_worker_only", False) or (getattr(runtime, "config", None) or {}).get("rpc_worker_only"))
    if rpc_active and layers > 0:
        rpc = ", ".join(names) if names else "RPC GPU"
        if worker_only:
            local_gpu = False
        if local_gpu:
            return f"GPU + {rpc}"
        if _full_rpc_offload(runtime, layers):
            return rpc
        # Known partial offload (some layers stay on the CPU-only master).
        return f"CPU + {rpc}" if names and rpc != "RPC GPU" else "CPU + RPC"
    if local_gpu and layers > 0:
        return "GPU"
    return "CPU"
