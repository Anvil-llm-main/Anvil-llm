"""Real llama.cpp ``llama-server`` runner (Live inference mode)."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from backend.runner.base import Runner, ServerRuntime

DEFAULT_START_TIMEOUT = 600.0
MIN_START_TIMEOUT = 60.0
MAX_START_TIMEOUT = 3600.0
STOP_TIMEOUT = 10.0


def start_timeout() -> float:
    """Seconds to wait for llama-server to become healthy.

    Default is 10 minutes so large NAS + vision (mmproj) models can finish
    loading on a 1 Gb link. Override with ``LLM_DASH_LLAMA_START_TIMEOUT``
    (clamped to 60–3600 seconds). Invalid values fall back to the default.
    """
    raw = os.environ.get("LLM_DASH_LLAMA_START_TIMEOUT", str(int(DEFAULT_START_TIMEOUT)))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = DEFAULT_START_TIMEOUT
    return max(MIN_START_TIMEOUT, min(MAX_START_TIMEOUT, value))


# Back-compat alias; prefer :func:`start_timeout` so env changes are honoured at
# launch time rather than at import time.
START_TIMEOUT = DEFAULT_START_TIMEOUT
MAX_THREADS = 8
# Flags the dashboard already controls; extra_flags may not override them.
_RESERVED_FLAGS = {"-m", "--model", "--port", "--host", "-c", "--ctx-size", "-ngl", "--n-gpu-layers", "-t", "--threads"}


def find_binary() -> Path | None:
    override = os.environ.get("LLM_DASH_LLAMA_SERVER")
    if override:
        path = Path(override).expanduser()
        return path if path.is_file() and os.access(path, os.X_OK) else None
    from backend.updater.core import find_llama_server

    return find_llama_server()


def host_has_gpu() -> bool:
    try:
        from backend.system import detect_backend

        return str(detect_backend().get("detected_backend") or "cpu").lower() != "cpu"
    except Exception:  # noqa: BLE001
        return False


def default_threads() -> int:
    return max(1, min(os.cpu_count() or 1, MAX_THREADS))


def cpu_safe_defaults() -> dict[str, Any]:
    gpu = host_has_gpu()
    return {
        "context": 4096 if gpu else 2048,
        "layers": 33 if gpu else 0,
        "threads": default_threads(),
        "has_gpu": gpu,
    }


def _extra_args(extra: str) -> list[str]:
    if not extra or not extra.strip():
        return []
    try:
        parts = shlex.split(extra)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Extra flags could not be parsed: {exc}") from exc
    for part in parts:
        flag = part.split("=", 1)[0]
        if flag in _RESERVED_FLAGS:
            raise HTTPException(status_code=400, detail=f"{flag} is set by Anvil-LLM; change it in the instance settings instead.")
    return parts


def bind_host(runtime: ServerRuntime) -> str:
    """127.0.0.1 by default; 0.0.0.0 when LAN Bind is enabled for this server."""
    return "0.0.0.0" if (runtime.lan_bind or runtime.config.get("lan_bind")) else "127.0.0.1"


_MMPROJ_FLAGS = {"--mmproj", "-mm", "--no-mmproj", "--mmproj-url", "-mmu"}
_REASONING_FLAGS = {"--reasoning-budget", "--reasoning-format"}


def _user_flags(extra: str) -> set[str]:
    try:
        return {part.split("=", 1)[0] for part in shlex.split(extra or "")}
    except ValueError:
        return set()


def _inside_model_folders(path: Path, model: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    try:
        if resolved.parent == model.resolve().parent:
            return True
    except OSError:
        pass
    try:
        from backend.config import get_folders

        for folder in get_folders():
            root = Path(folder["path"]).expanduser()
            try:
                resolved.relative_to(root.resolve())
                return True
            except (ValueError, OSError):
                continue
    except Exception:  # noqa: BLE001
        pass
    return False


def resolve_mmproj(runtime: ServerRuntime) -> Path | None:
    """The projector to pass with --mmproj for this runtime, or None.

    ``auto`` pairs a matching mmproj*.gguf in the model's folder, ``none`` disables it and an
    absolute path picks one explicitly (must be a projector inside a model folder).
    Turning the Vision capability off also skips the projector (saves RAM).
    """
    from backend.models.gguf_info import find_mmproj, is_projector_file

    choice = str(runtime.mmproj or runtime.config.get("mmproj") or "auto").strip()
    if choice.lower() in {"none", "off"}:
        return None
    if _user_flags(runtime.extra_flags) & _MMPROJ_FLAGS:
        return None
    flags = runtime.enabled_capabilities or {}
    if flags.get("Vision") is False:
        return None
    model = Path(runtime.model or "")
    if choice.lower() in {"", "auto"}:
        return find_mmproj(model) if model.is_file() else None
    candidate = Path(choice).expanduser()
    if not candidate.is_absolute() or not candidate.is_file() or not is_projector_file(candidate):
        raise HTTPException(status_code=400, detail=f"Vision projector not found or not an mmproj GGUF: {choice}")
    if not _inside_model_folders(candidate, model):
        raise HTTPException(status_code=400, detail="Vision projector must be in the model's folder or a configured model folder.")
    return candidate


def thinking_disabled(runtime: ServerRuntime) -> bool:
    flags = runtime.enabled_capabilities or {}
    return (not runtime.thinking) or flags.get("Thinking") is False


_EMBEDDING_FLAGS = {"--embedding", "--embeddings"}


def runtime_capabilities(runtime: ServerRuntime) -> set[str]:
    caps = {str(item) for item in (runtime.detected_capabilities or [])}
    if caps or not runtime.model:
        return caps
    try:
        from backend.models.gguf_info import detect_capabilities

        return {str(item) for item in detect_capabilities(Path(runtime.model))}
    except Exception:  # noqa: BLE001
        return set()


def embedding_mode(runtime: ServerRuntime) -> bool:
    """v1.5.2: embedding models (nomic-embed, bge, ...) are launched with --embedding."""
    caps = runtime_capabilities(runtime)
    if "Embedding" not in caps or "Chat" in caps:
        return False
    return (runtime.enabled_capabilities or {}).get("Embedding", True) is not False


def build_command(binary: Path, runtime: ServerRuntime) -> list[str]:
    layers = int(runtime.layers or 0) if host_has_gpu() else 0
    threads = int(runtime.config.get("threads") or 0) or default_threads()
    command = [
        str(binary),
        "--model", runtime.model,
        "--host", bind_host(runtime),
        "--port", str(int(runtime.port)),
        "--ctx-size", str(max(256, int(runtime.context or 2048))),
        "--n-gpu-layers", str(max(0, layers)),
        "--threads", str(threads),
        "--alias", runtime.model_name or Path(runtime.model).stem,
        "--metrics",
    ]
    projector = resolve_mmproj(runtime)
    runtime.mmproj_path = str(projector) if projector else ""
    if projector:
        command.extend(["--mmproj", str(projector)])
    if thinking_disabled(runtime) and not (_user_flags(runtime.extra_flags) & {"--reasoning-budget"}):
        command.extend(["--reasoning-budget", "0"])
    if embedding_mode(runtime) and not (_user_flags(runtime.extra_flags) & _EMBEDDING_FLAGS):
        command.append("--embedding")
    command.extend(gpu_args(runtime))
    command.extend(_extra_args(runtime.extra_flags))
    return command


_TENSOR_FLAGS = {"--tensor-split", "-ts"}
_MAIN_GPU_FLAGS = {"--main-gpu", "-mg"}
_SPLIT_FLAGS = {"--split-mode", "-sm"}


def gpu_args(runtime: ServerRuntime) -> list[str]:
    """v1.5.3a: --main-gpu / --tensor-split / --split-mode from the instance's GPU settings."""
    cfg = runtime.config or {}
    if not host_has_gpu():
        return []
    user = _user_flags(runtime.extra_flags)
    args: list[str] = []
    split = str(cfg.get("tensor_split") or "").strip()
    assignment = str(runtime.gpu_assignment or cfg.get("gpu_assignment") or "auto").strip().lower()
    if split and not (user & _TENSOR_FLAGS):
        args += ["--tensor-split", split]
        if not (user & _SPLIT_FLAGS):
            args += ["--split-mode", "layer"]
    elif assignment == "split" and not (user & _SPLIT_FLAGS):
        args += ["--split-mode", "layer"]
    try:
        main_gpu = int(cfg.get("main_gpu", -1))
    except (TypeError, ValueError):
        main_gpu = -1
    if main_gpu >= 0 and not (user & _MAIN_GPU_FLAGS):
        args += ["--main-gpu", str(main_gpu)]
    return args


def gpu_env(runtime: ServerRuntime) -> dict[str, str]:
    """Pin an instance to specific GPUs (CUDA / ROCm / Vulkan device visibility).

    CPU-only hosts always get an empty env: setting ``CUDA_VISIBLE_DEVICES=0``
    when ``host_has_gpu()`` is false is misleading and can confuse backends.
    """
    if not host_has_gpu():
        return {}
    assignment = str(runtime.gpu_assignment or (runtime.config or {}).get("gpu_assignment") or "auto").strip().lower().replace(" ", "")
    if assignment in {"", "auto", "split", "all"}:
        return {}
    import re as _re

    if not _re.fullmatch(r"\d{1,2}(,\d{1,2}){0,15}", assignment):
        return {}
    return {"CUDA_VISIBLE_DEVICES": assignment, "HIP_VISIBLE_DEVICES": assignment, "GGML_VK_VISIBLE_DEVICES": assignment}


def _env_for(binary: Path, api_key: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(extra or {})
    # llama-server reads LLAMA_API_KEY, which keeps the key out of `ps` output.
    env.pop("LLAMA_API_KEY", None)
    if api_key:
        env["LLAMA_API_KEY"] = api_key
    lib_dir = str(binary.parent)
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def _log_level(line: str) -> str:
    lower = line.lower()
    if "error" in lower or "failed" in lower:
        return "ERROR"
    if "warn" in lower:
        return "WARN"
    return "INFO"


class LlamaServerRunner(Runner):
    name = "llama-server"

    def __init__(self) -> None:
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._readers: dict[str, asyncio.Task] = {}
        # Key each process was launched with; proxies keep using it until a restart.
        self._launch_keys: dict[str, str] = {}

    def upstream_headers(self, runtime: ServerRuntime) -> dict[str, str]:
        key = self._launch_keys.get(runtime.id)
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def start(self, runtime: ServerRuntime) -> ServerRuntime:
        from backend.runner.manager import append_log

        binary = find_binary()
        if not binary:
            raise HTTPException(
                status_code=503,
                detail="llama-server is not installed. Install the llama.cpp core from Settings → Updates & Core Sync, or switch Inference Mode to Emulated.",
            )
        model = Path(runtime.model or "")
        if not runtime.model or not model.is_file():
            raise HTTPException(status_code=400, detail="Choose a .gguf model that exists on this host before starting.")
        runtime.emulated = False
        command = build_command(binary, runtime)
        from backend.inference_key import active_key

        api_key = active_key()
        label = runtime.name or runtime.id
        append_log("INFO", self.name, label, "exec " + " ".join(shlex.quote(part) for part in command))
        if api_key:
            append_log("INFO", self.name, label, "API key authentication is on for this instance (key hidden)")
        pinned = gpu_env(runtime)
        if pinned:
            append_log("INFO", self.name, label, f"GPU pinning: CUDA_VISIBLE_DEVICES={pinned['CUDA_VISIBLE_DEVICES']}")
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=_env_for(binary, api_key, gpu_env(runtime)),
                start_new_session=True,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not launch llama-server: {exc}") from exc
        self._procs[runtime.id] = proc
        if api_key:
            self._launch_keys[runtime.id] = api_key
        else:
            self._launch_keys.pop(runtime.id, None)
        self._readers[runtime.id] = asyncio.create_task(self._pump(runtime, proc))

        base = f"http://127.0.0.1:{int(runtime.port)}"
        try:
            await self._wait_healthy(runtime, proc, base)
        except BaseException:
            await self._terminate(runtime.id)
            raise
        runtime.status = "running"
        runtime.progress = 100
        runtime.status_text = "Running"
        runtime.endpoint = f"{base}/v1"
        append_log("INFO", self.name, label, f"healthy on {base}")
        return runtime

    async def _wait_healthy(self, runtime: ServerRuntime, proc: asyncio.subprocess.Process, base: str) -> None:
        timeout = start_timeout()
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=3.0) as client:
            while time.monotonic() < deadline:
                if proc.returncode is not None:
                    raise HTTPException(status_code=500, detail=f"llama-server exited during startup (code {proc.returncode}). See Live Server Logs.")
                try:
                    response = await client.get(f"{base}/health")
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                elapsed = timeout - (deadline - time.monotonic())
                runtime.progress = min(95, int(elapsed * 4))
                await asyncio.sleep(0.5)
        raise HTTPException(status_code=504, detail="llama-server did not become healthy in time.")

    async def _pump(self, runtime: ServerRuntime, proc: asyncio.subprocess.Process) -> None:
        from backend.runner.manager import append_log

        label = runtime.name or runtime.id
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                append_log(_log_level(line), self.name, label, line[:2000])
        code = await proc.wait()
        if self._procs.get(runtime.id) is proc:
            self._procs.pop(runtime.id, None)
            if runtime.status == "running":
                runtime.status = "error"
                runtime.error = f"llama-server exited unexpectedly (code {code})."
                runtime.status_text = runtime.error
                runtime.endpoint = ""
                append_log("ERROR", self.name, label, runtime.error)
                try:
                    from backend.runner.manager import handle_unexpected_exit

                    handle_unexpected_exit(runtime, code)
                except Exception as exc:  # noqa: BLE001
                    append_log("ERROR", "auto-restart", label, f"auto-restart hook failed: {exc}")

    async def _terminate(self, server_id: str) -> None:
        proc = self._procs.pop(server_id, None)
        self._launch_keys.pop(server_id, None)
        if not proc or proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=STOP_TIMEOUT)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
        reader = self._readers.pop(server_id, None)
        if reader:
            try:
                await asyncio.wait_for(reader, timeout=2)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                reader.cancel()

    async def stop(self, runtime: ServerRuntime) -> ServerRuntime:
        await self._terminate(runtime.id)
        runtime.status = "stopped"
        runtime.progress = 0
        runtime.status_text = ""
        runtime.endpoint = ""
        runtime.error = ""
        return runtime

    async def stop_all(self) -> None:
        for server_id in list(self._procs):
            await self._terminate(server_id)

    def openai_models(self, runtime: ServerRuntime) -> dict[str, Any]:
        try:
            response = httpx.get(f"{runtime.endpoint}/models", headers=self.upstream_headers(runtime), timeout=10.0)
            response.raise_for_status()
            return response.json()
        except Exception:  # noqa: BLE001
            return super().openai_models(runtime)

    def openai_chat(self, runtime: ServerRuntime, body: dict[str, Any]) -> dict[str, Any]:
        payload = dict(body or {})
        payload["stream"] = False
        started = time.perf_counter()
        try:
            response = httpx.post(
                f"{runtime.endpoint}/chat/completions",
                json=payload,
                headers=self.upstream_headers(runtime),
                timeout=300.0,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach llama-server: {exc}") from exc
        if response.status_code >= 400:
            raise HTTPException(status_code=response.status_code, detail=response.text[:500])
        data = response.json()
        from backend import throughput

        throughput.record_from_response(runtime.id, data, time.perf_counter() - started)
        return data


_runner: LlamaServerRunner | None = None


def get_runner() -> LlamaServerRunner:
    global _runner
    if _runner is None:
        _runner = LlamaServerRunner()
    return _runner
