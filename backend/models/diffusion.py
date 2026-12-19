"""v1.5.5: detect diffusion (image-generation) model files in the main models folders.

stable-diffusion.cpp reads SD 1.x / 2.x / SDXL / SD3 / FLUX / Qwen-Image weights as GGUF,
.safetensors or .ckpt, plus separate companions (VAE, CLIP-L/G, T5-XXL, an LLM text encoder).
The Library and pickers use :func:`classify` to show a DIFFUSION pill, keep diffusion models
out of llama-server pickers and offer them to diffusion servers only.

The old image-model folder (``<data>/engines/image/models``) is still read, and
:func:`migrate_legacy` moves its files into the main models folder only when the user
asks (Library → "Move to main models folder").
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

from backend import config

DIFFUSION_SUFFIXES = (".safetensors", ".ckpt", ".sft")
# general.architecture values written by stable-diffusion.cpp / city96 / ComfyUI-GGUF converters.
DIFFUSION_ARCHS = {
    "sd1", "sd2", "sdxl", "sd3", "sd3.5", "flux", "flux2", "chroma", "qwen_image", "qwen-image",
    "wan", "hidream", "lumina2", "ltxv", "hyvid", "hunyuan_video", "cosmos", "aura", "z_image",
    "stable-diffusion", "stable_diffusion", "ovis_image",
}
TEXT_ENCODER_ARCHS = {"t5", "t5encoder", "umt5", "clip_text", "clip-text"}
_MODEL_NAME_RE = re.compile(
    r"stable[-_ ]?diffusion|(?:^|[^a-z0-9])sd[-_]?(?:v?1[-_.]?[45]|v?2[-_.]?[01]|xl|3(?:[-_.]5)?|turbo)(?:[^a-z0-9]|$)"
    r"|sdxl|flux|qwen[-_]?image|realvis|realistic[-_]?vision|deliberate|dreamshaper|juggernaut|pony"
    r"|hidream|chroma|wan2|z[-_]image|illustrious|animagine|kontext|playground[-_]?v2",
    re.I,
)
_VAE_NAME_RE = re.compile(r"(?:^|[^a-z0-9])vae(?:[^a-z0-9]|$)|^ae\.(?:safetensors|sft|gguf)$|taesd", re.I)
_TEXT_ENCODER_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])clip[-_]?[lg](?:[^a-z0-9]|$)|t5[-_]?xxl|t5[-_]?v1[-_.]?1[-_]?xxl|umt5|text[-_]?encoder|llava[-_]?llama3", re.I
)
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.", re.I)
_FOLDER_ROLES = {
    "vae": "vae",
    "text_encoders": "text_encoder",
    "text_encoder": "text_encoder",
    "clip": "text_encoder",
    "diffusion_models": "model",
    "unet": "model",
    "checkpoints": "model",
    "stable-diffusion": "model",
    "image-models": "model",
}
ROLE_LABELS = {"model": "Diffusion model", "vae": "VAE", "text_encoder": "Text encoder"}


def _folder_role(path: Path) -> str:
    for part in reversed(path.parent.parts[-3:]):
        role = _FOLDER_ROLES.get(part.lower())
        if role:
            return role
    return ""


def is_side_file(name: str) -> bool:
    """A non-GGUF diffusion weight file (.safetensors / .ckpt / .sft) worth listing."""
    lower = name.lower()
    if name.startswith(".") or lower.endswith(".part"):
        return False
    if not lower.endswith(DIFFUSION_SUFFIXES):
        return False
    if _SHARD_RE.search(lower) or lower.startswith(("adapter_model", "consolidated")):
        return False
    return True


def classify(path: Path | str, architecture: str = "", *, legacy: bool = False) -> str:
    """Return "" for an LLM / other GGUF, else "model", "vae" or "text_encoder"."""
    file = Path(path)
    name = file.name
    lower = name.lower()
    arch = str(architecture or "").strip().lower()
    if lower.endswith(".gguf"):
        if arch in DIFFUSION_ARCHS:
            return "model"
        if arch in TEXT_ENCODER_ARCHS:
            return "text_encoder"
        if arch and not legacy:
            # A real LLM architecture (llama, qwen2, gemma3 …) is never treated as diffusion,
            # unless it sits in a text_encoders folder (e.g. Qwen2.5-VL for Qwen-Image).
            return "text_encoder" if _folder_role(file) == "text_encoder" else ""
    elif not lower.endswith(DIFFUSION_SUFFIXES):
        return ""
    elif lower == "model.safetensors" and (file.parent / "config.json").is_file() and not _folder_role(file):
        return ""  # a Hugging Face transformers repo, not a diffusion checkpoint
    if _VAE_NAME_RE.search(lower) or re.search(r"flux[-_.]?2[-_.]?(?:vae|ae)", lower):
        return "vae"
    if _TEXT_ENCODER_NAME_RE.search(lower):
        return "text_encoder"
    folder = _folder_role(file)
    if folder:
        return folder
    if _MODEL_NAME_RE.search(lower):
        return "model"
    if legacy or not lower.endswith(".gguf"):
        # Anything in the old image-model folder, and any loose .safetensors/.ckpt, is image weights.
        return "model"
    return ""


def annotate(item: dict[str, Any], role: str, *, legacy: bool = False) -> dict[str, Any]:
    item["kind"] = "diffusion" if role else "llm"
    item["diffusion_role"] = role
    item["legacy_image_dir"] = bool(legacy)
    if role:
        item["diffusion_label"] = ROLE_LABELS.get(role, "Diffusion")
    return item


# --------------------------------------------------------------------------------------------
# old image-model folder (read-only compatibility + user-triggered migration)
# --------------------------------------------------------------------------------------------
def legacy_dir() -> Path:
    override = os.environ.get("LLM_DASH_ENGINES_DIR")
    root = Path(override) if override else config.DATA_DIR / "engines"
    return root / "image" / "models"


def migration_target() -> Path:
    """``<main models folder>/diffusion``: the default models folder when it is configured,
    else the first writable configured folder, else the default models folder."""
    override = os.environ.get("LLM_DASH_DIFFUSION_DIR")
    if override:
        return Path(override)
    from backend.models import scanner

    default = scanner.default_models_dir().resolve()
    folders = [Path(entry["path"]) for entry in config.get_folders() if entry.get("path")]
    if any(scanner._folder_key(folder) == str(default) for folder in folders):
        return default / "diffusion"
    for folder in folders:
        if folder.is_dir() and scanner.is_folder_writable(folder):
            return folder.resolve() / "diffusion"
    return scanner.ensure_default_upload_dir() / "diffusion"


def legacy_files() -> list[Path]:
    root = legacy_dir()
    if not root.is_dir():
        return []
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [name for name in dirnames if not name.startswith(".")]
        for name in sorted(filenames):
            lower = name.lower()
            if name.startswith(".") or lower.endswith(".part"):
                continue
            if lower.endswith(".gguf") or is_side_file(name):
                found.append(Path(dirpath) / name)
    return found


def legacy_status() -> dict[str, Any]:
    files = legacy_files()
    return {
        "legacy_dir": str(legacy_dir()),
        "target_dir": str(migration_target()),
        "files": [str(item) for item in files],
        "count": len(files),
        "bytes": sum(item.stat().st_size for item in files if item.exists()),
    }


def _rewrite_paths(mapping: dict[str, str]) -> dict[str, int]:
    """Point the image engine setting and saved diffusion servers at the moved files."""
    updated = {"engine_setting": 0, "servers": 0}
    if not mapping:
        return updated
    current = config.get_setting("engine_image_model", "") or ""
    if current in mapping:
        config.set_setting("engine_image_model", mapping[current])
        updated["engine_setting"] = 1
    try:
        from backend import servers_store

        updated["servers"] = servers_store.rewrite_model_paths(mapping)
    except Exception:  # noqa: BLE001
        pass
    return updated


def migrate_legacy(target: Path | None = None) -> dict[str, Any]:
    """Move every file in the old image-model folder into the main models folder.

    Name clashes are skipped (never overwritten). Settings and saved diffusion servers that
    pointed at a moved file are rewritten to its new path.
    """
    source_root = legacy_dir()
    files = legacy_files()
    dest_root = Path(target) if target else migration_target()
    moved: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    if files:
        dest_root.mkdir(parents=True, exist_ok=True)
    for src in files:
        rel = src.relative_to(source_root)
        dest = dest_root / rel
        if dest.exists():
            skipped.append({"path": str(src), "reason": f"{dest} already exists"})
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
        except OSError as exc:
            failed.append({"path": str(src), "reason": str(exc)[:200]})
            continue
        moved.append({"from": str(src), "to": str(dest)})
    mapping = {item["from"]: item["to"] for item in moved}
    rewritten = _rewrite_paths(mapping)
    if moved:
        try:
            from backend.models.scanner import ensure_folder_registered, find_configured

            if not any(find_configured(str(parent)) for parent in [dest_root, *dest_root.parents]):
                ensure_folder_registered(dest_root)
        except Exception:  # noqa: BLE001
            pass
    return {
        "ok": not failed,
        "moved": moved,
        "skipped": skipped,
        "failed": failed,
        "target_dir": str(dest_root),
        "rewritten": rewritten,
        "remaining": len(legacy_files()),
    }


# --------------------------------------------------------------------------------------------
# v1.5.5 (item 15): architecture + required components, marked present / missing
# --------------------------------------------------------------------------------------------
# Component slots: id -> (label, sd.cpp flag, filename regex used to find it in the models dir).
COMPONENTS: dict[str, tuple[str, str, str]] = {
    "vae_sd": ("VAE (optional, baked in)", "--vae", r"(?:^|[^a-z0-9])(?:sd|sdxl|sd15|sd-?v?1[-_.]?5)?[-_]?vae|taesd"),
    "vae_flux2": ("FLUX.2 VAE", "--vae", r"flux[-_.]?2[-_.]?(?:vae|ae)"),
    "vae_ae": ("VAE (ae.safetensors)", "--vae", r"^ae\.(?:safetensors|sft|gguf)$|flux.*(?:^|[^a-z])vae|(?:^|[^a-z])ae[-_.]"),
    "vae_qwen": ("Qwen-Image VAE", "--vae", r"qwen[-_]?image.*vae|vae.*qwen"),
    "vae_wan": ("Wan VAE", "--vae", r"wan.*vae|vae.*wan"),
    "clip_l": ("CLIP-L text encoder", "--clip_l", r"clip[-_]?l(?:[^a-z0-9]|$)"),
    "clip_g": ("CLIP-G text encoder", "--clip_g", r"clip[-_]?g(?:[^a-z0-9]|$)"),
    "t5xxl": ("T5-XXL text encoder", "--t5xxl", r"(?<!um)t5[-_]?xxl|t5[-_]?v1[-_.]?1[-_]?xxl"),
    "umt5": ("UMT5-XXL text encoder", "--t5xxl", r"umt5"),
    "qwen25vl": ("Qwen2.5-VL 7B text encoder", "--llm", r"qwen[-_]?2[._]?5[-_]?vl"),
    "llama31": ("Llama 3.1 8B text encoder", "--llm", r"llama[-_]?3[._]?1[-_].*8b|llama-3\.1-8b"),
    "qwen3_4b": ("Qwen3 4B text encoder", "--llm", r"qwen[-_]?3[-_]?4b"),
    "qwen3_8b": ("Qwen3 8B text encoder", "--llm", r"qwen[-_]?3[-_]?8b"),
}
# Architecture label, detection regex on the file name, arch keys, and (component, required).
ARCHITECTURES: list[tuple[str, str, tuple[str, ...], list[tuple[str, bool]]]] = [
    ("Qwen-Image", r"qwen[-_]?image", ("qwen_image", "qwen-image"), [("vae_qwen", True), ("qwen25vl", True)]),
    ("Z-Image", r"z[-_]image", ("z_image",), [("vae_ae", True), ("qwen3_4b", True)]),
    ("HiDream", r"hidream", ("hidream",), [("vae_ae", True), ("clip_l", True), ("clip_g", True), ("t5xxl", True), ("llama31", True)]),
    ("Chroma", r"chroma", ("chroma",), [("vae_ae", True), ("t5xxl", True)]),
    ("FLUX.2 Klein", r"flux[-_.]?2[-_.]?klein", ("flux2_klein",), [("vae_flux2", True), ("qwen3_4b", True)]),
    ("Flux", r"flux|kontext", ("flux", "flux2"), [("vae_ae", True), ("clip_l", True), ("t5xxl", True)]),
    ("Wan", r"wan2|(?:^|[^a-z])wan[-_]", ("wan",), [("vae_wan", True), ("umt5", True)]),
    ("SD3", r"(?:^|[^a-z0-9])sd[-_]?3|stable[-_]?diffusion[-_]?3", ("sd3", "sd3.5"), [("clip_l", True), ("clip_g", True), ("t5xxl", True)]),
    ("SDXL", r"sdxl|sd[-_]?xl|realvisxl|juggernaut[-_]?xl|pony|illustrious|animagine|playground", ("sdxl",), [("vae_sd", False)]),
    ("SD2", r"(?:^|[^a-z0-9])sd[-_]?v?2[-_.]?[01]|stable[-_]?diffusion[-_]?2", ("sd2",), [("vae_sd", False)]),
    ("SD1.5", r"(?:^|[^a-z0-9])sd[-_]?v?1[-_.]?[45]|stable[-_]?diffusion[-_]?v?1|realistic[-_]?vision|deliberate|dreamshaper", ("sd1",), [("vae_sd", False)]),
]
_SD3_BUNDLED_RE = re.compile(r"incl[-_]?clips|with[-_]?clips|all[-_]?in[-_]?one|aio", re.I)


def architecture_for(name: str, architecture: str = "") -> str:
    arch = str(architecture or "").lower()
    lower = Path(str(name or "")).name.lower()
    if re.search(r"flux[-_.]?2[-_.]?klein", lower) or arch in {"flux2_klein", "flux2-klein"}:
        return "FLUX.2 Klein"
    for label, pattern, keys, _ in ARCHITECTURES:
        if arch in keys:
            return label
    for label, pattern, keys, _ in ARCHITECTURES:
        if re.search(pattern, lower, re.I):
            return label
    return "Unknown"


# Stock Image Generation defaults (SD 1.5 / SDXL). Used to tell "the user never set this"
# from a client that always sends cfg 7 / 20 steps (the Image Generation tab used to do that).
STOCK_CFG = 7.0
STOCK_STEPS = 20


def generation_defaults(name: str, architecture: str = "") -> dict[str, Any]:
    """Recommended cfg / sampler / steps from the sd.cpp model docs (docs/models/*.md).

    Applied when the request does not set them (or only sends the stock cfg 7 / 20 steps).
    Flux.dev: cfg 1, euler, 20 steps. Flux schnell: cfg 1, euler, 4 steps.
    """
    arch = architecture_for(name, architecture)
    lower = Path(str(name or "")).name.lower()
    cfg, sampler, steps, hint = STOCK_CFG, "", STOCK_STEPS, ""
    if arch == "FLUX.2 Klein":
        cfg, sampler, steps = 1.0, "euler", 4
        hint = "FLUX.2 Klein: CFG 1, euler and 4 steps applied automatically"
    elif arch == "Flux":
        if re.search(r"schnell", lower):
            cfg, sampler, steps = 1.0, "euler", 4
            hint = "Flux schnell: CFG 1, euler and 4 steps applied automatically"
        else:
            cfg, sampler, steps = 1.0, "euler", 20
            hint = "Flux: CFG 1 and euler applied automatically"
    elif arch == "SD3":
        cfg, sampler = 4.5, "euler"
        hint = "SD3: CFG 4.5 and euler applied automatically"
    elif arch == "Chroma":
        cfg, sampler = 4.0, "euler"
        hint = "Chroma: CFG 4 and euler applied automatically"
    elif arch == "Z-Image":
        if re.search(r"turbo", lower):
            cfg, steps = 1.0, 8
            hint = "Z-Image-Turbo: CFG 1 and 8 steps applied automatically"
        else:
            cfg = 5.0
            hint = "Z-Image: CFG 5 applied automatically"
    elif arch == "Qwen-Image":
        cfg, sampler = 2.5, "euler"
        hint = "Qwen-Image: CFG 2.5 and euler applied automatically"
    elif arch in {"SDXL", "SD1.5", "SD2"} and re.search(r"lightning|turbo|hyper", lower):
        cfg, sampler, steps = 1.0, "euler", 8
        hint = f"{arch} Lightning/Turbo: CFG 1 and 8 steps applied automatically"
    return {
        "architecture": arch,
        "cfg_scale": cfg,
        "sampler": sampler,
        "steps": steps,
        "hint": hint,
    }


def required_components(name: str, architecture: str = "") -> list[tuple[str, bool]]:
    label = architecture_for(name, architecture)
    for arch_label, _, _, components in ARCHITECTURES:
        if arch_label == label:
            if label == "SD3" and _SD3_BUNDLED_RE.search(Path(str(name)).name):
                return [(cid, False) for cid, _ in components]
            if label == "FLUX.2 Klein" and re.search(r"9b", Path(str(name)).name, re.I):
                return [("vae_flux2", True), ("qwen3_8b", True)]
            return list(components)
    return []


def component_for_file(name: str) -> str:
    lower = Path(str(name or "")).name.lower()
    for cid, (_, _, pattern) in COMPONENTS.items():
        if cid == "vae_sd":
            continue
        if re.search(pattern, lower, re.I):
            return cid
    if _VAE_NAME_RE.search(lower):
        return "vae_sd"
    return ""


# v1.5.9b: architectures whose weights are normally split (transformer + separate encoders/VAE) and
# so load with --diffusion-model; SD 1.x / 2.x / SDXL checkpoints always load with -m.
SPLIT_ARCHS = {"Qwen-Image", "Z-Image", "HiDream", "Chroma", "Flux", "FLUX.2 Klein", "Wan", "SD3"}
CHECKPOINT_ARCHS = {"SD1.5", "SD2", "SDXL"}


def allowed_components(name: str, architecture: str = "") -> dict[str, set[str]] | None:
    """sd.cpp flag -> component ids this architecture uses; None when the architecture is unknown."""
    label = architecture_for(name, architecture)
    if label == "Unknown":
        return None
    out: dict[str, set[str]] = {}
    for cid, _required in required_components(name, architecture):
        out.setdefault(COMPONENTS[cid][1], set()).add(cid)
    return out


def companion_fits(path: str, flag: str, allowed: dict[str, set[str]] | None) -> bool:
    """Whether a selected companion file may be passed to a model with these allowed components."""
    if allowed is None:
        return True  # unknown architecture: trust the user's choice
    if flag not in allowed:
        return False
    cid = component_for_file(path)
    return not cid or cid in allowed[flag]


def describe_requirements(name: str, architecture: str = "", available: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Architecture label plus each component, marked present (with matching paths) or missing."""
    files = available if available is not None else []
    components = []
    for cid, required in required_components(name, architecture):
        label, flag, pattern = COMPONENTS[cid]
        matches = [
            str(item.get("path") or "")
            for item in files
            if item.get("path") and Path(str(item["path"])).name != Path(str(name)).name
            and re.search(pattern, Path(str(item["path"])).name.lower(), re.I)
            # v1.5.9b: the file must *be* this component (wan_2.1_vae is a Wan VAE, never an SD VAE).
            and component_for_file(str(item["path"])) == cid
            and (item.get("diffusion_role") in {"vae", "text_encoder"} or flag == "--llm")
        ]
        components.append({
            "id": cid,
            "label": label,
            "flag": flag,
            "required": bool(required),
            "present": bool(matches),
            "matches": matches[:8],
        })
    arch = architecture_for(name, architecture)
    return {
        "architecture": arch,
        "components": components,
        "missing": [item["label"] for item in components if item["required"] and not item["present"]],
        "complete": all(item["present"] or not item["required"] for item in components),
    }


def annotate_requirements(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach ``diffusion_arch`` / ``diffusion_components`` to every diffusion model in a scan."""
    for item in models:
        if item.get("kind") != "diffusion":
            continue
        if item.get("diffusion_role") == "model":
            info = describe_requirements(item.get("filename") or item.get("path") or "", item.get("architecture") or "", models)
            item["diffusion_arch"] = info["architecture"]
            item["diffusion_components"] = info["components"]
            item["diffusion_missing"] = info["missing"]
            family = video_family(item.get("filename") or item.get("path") or "", item.get("architecture") or "")
            item["video_model"] = bool(family)
            if family:
                item["video_family"] = family
        else:
            item["diffusion_component"] = component_for_file(item.get("filename") or item.get("path") or "")
            cid = item["diffusion_component"]
            item["diffusion_arch"] = COMPONENTS[cid][0] if cid else item.get("diffusion_label", "")
    return models


# ---------------------------------------------------------------------------------------
# v1.5.9: video-only diffusion families. stable-diffusion.cpp refuses them in generate_image()
# ("Wan 2.2 I2V cannot be run with generate_image(); use generate_video() or --mode vid_gen"),
# so they are never offered or run as image models.
# ---------------------------------------------------------------------------------------
VIDEO_ARCHS = {"wan", "ltxv", "ltx_video", "hyvid", "hunyuan_video", "cosmos", "mochi", "cogvideox"}
_VIDEO_NAME_RE = re.compile(
    r"wan[-_. ]?2|(?:^|[^a-z0-9])wan[-_. ]?(?:2|t2v|i2v|ti2v|flf2v|vace|fun)"
    r"|(?:^|[^a-z0-9])(?:t2v|i2v|ti2v|flf2v|s2v|vace)(?:[^a-z0-9]|$)"
    r"|ltx[-_]?v(?:ideo)?(?:[^a-z]|$)|hunyuan[-_]?video|hyvid|mochi|cogvideo|cosmos[-_].*(?:video|2world|t2w|v2w)",
    re.I,
)
VIDEO_NOTE = "Video model, not supported for images"


def video_family(name: str, architecture: str = "") -> str:
    """'' for image models; otherwise a short family label (e.g. 'Wan 2.2 I2V')."""
    arch = str(architecture or "").strip().lower()
    base = Path(str(name or "")).name
    if arch not in VIDEO_ARCHS and not _VIDEO_NAME_RE.search(base):
        return ""
    lower = base.lower()
    if arch == "wan" or "wan" in lower:
        version = re.search(r"wan[-_. ]?(2(?:[._]\d)?)", lower)
        mode = re.search(r"(?:^|[^a-z0-9])(ti2v|flf2v|t2v|i2v|s2v|vace)(?:[^a-z0-9]|$)", lower)
        label = "Wan" + (f" {version.group(1).replace('_', '.')}" if version else "")
        return label + (f" {mode.group(1).upper()}" if mode else "")
    for key, label in (("ltx", "LTX-Video"), ("hunyuan", "HunyuanVideo"), ("hyvid", "HunyuanVideo"),
                       ("mochi", "Mochi"), ("cogvideo", "CogVideoX"), ("cosmos", "Cosmos")):
        if key in lower or key in arch:
            return label
    return "Video model"


def is_video_model(name: str, architecture: str = "") -> bool:
    return bool(video_family(name, architecture))


def video_rejection(name: str, architecture: str = "") -> str:
    family = video_family(name, architecture) or "This"
    return (f"{Path(str(name)).name} is a {family} video model. stable-diffusion.cpp can only run it as video "
            "(not image) generation, which Anvil-LLM does not support yet. Pick an image model "
            "(SD / SDXL / Flux / Qwen-Image / Z-Image).")


def image_fallback(library: list[dict[str, Any]], exclude: str = "") -> dict[str, Any] | None:
    """The best image (not video) diffusion model in a scan: complete ones first."""
    candidates = [
        item for item in library
        if item.get("kind") == "diffusion" and item.get("diffusion_role") == "model"
        and not item.get("video_model") and item.get("path") != exclude
    ]
    candidates.sort(key=lambda item: (bool(item.get("diffusion_missing")), str(item.get("name") or "").lower()))
    return candidates[0] if candidates else None


def sd_config_for(path: str, library: list[dict[str, Any]], architecture: str = "") -> dict[str, str]:
    """``sd_*`` companion settings for a model, from the files present in the library."""
    flag_to_key = {"--vae": "sd_vae", "--clip_l": "sd_clip_l", "--clip_g": "sd_clip_g", "--t5xxl": "sd_t5xxl", "--llm": "sd_llm"}
    cfg = {key: "" for key in flag_to_key.values()}
    cfg["sd_model_mode"] = "auto"
    info = describe_requirements(Path(path).name, architecture, library)
    for comp in info["components"]:
        key = flag_to_key.get(comp["flag"])
        if key and comp["required"] and comp["present"] and comp["matches"]:
            cfg[key] = comp["matches"][0]
    return cfg
