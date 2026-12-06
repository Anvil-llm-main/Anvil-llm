"""Anvil-LLM v1.5.9m: Flash Attention flag mapping, inline negative-prompt parser,
and ggml-rpc-server discovery."""

from __future__ import annotations

import json
from pathlib import Path

from backend.media.prompts import apply_negative_prompt, split_negative_prompt
from backend.runner import llama
from backend.cluster import agent


# --------------------------------------------------------------------------------------------
# Negative prompt parser
# --------------------------------------------------------------------------------------------
def test_split_negative_prompt_basic_flag():
    positive, negative = split_negative_prompt("a red bus -negative_prompt blurry, low quality")
    assert positive == "a red bus"
    assert negative == "blurry, low quality"


def test_split_negative_prompt_aliases():
    cases = [
        ("a cat --negative_prompt ugly, deformed", "a cat", "ugly, deformed"),
        ("a cat -negative-prompt ugly", "a cat", "ugly"),
        ("a cat --neg low quality", "a cat", "low quality"),
        ("photo of a dog negative_prompt: ugly, deformed", "photo of a dog", "ugly, deformed"),
        ("photo negative_prompt:blurry", "photo", "blurry"),
    ]
    for prompt, want_pos, want_neg in cases:
        positive, negative = split_negative_prompt(prompt)
        assert positive == want_pos, prompt
        assert negative == want_neg, prompt


def test_split_negative_prompt_stops_at_next_flag():
    positive, negative = split_negative_prompt(
        "a red bus -negative_prompt low quality, blurry --seed 4 extra"
    )
    assert positive == "a red bus --seed 4 extra"
    assert negative == "low quality, blurry"


def test_split_negative_prompt_no_flag_unchanged():
    positive, negative = split_negative_prompt("  a seaside donkey ride  ")
    assert positive == "a seaside donkey ride"
    assert negative == ""


def test_split_negative_prompt_does_not_match_negotiation():
    prompt = "a tense negotiation at a cafe --negative_prompt blurry"
    positive, negative = split_negative_prompt(prompt)
    assert positive == "a tense negotiation at a cafe"
    assert negative == "blurry"
    # bare --neg must not eat a longer word
    positive, negative = split_negative_prompt("a tense negotiation at a cafe")
    assert positive == "a tense negotiation at a cafe"
    assert negative == ""


def test_apply_negative_prompt_explicit_field_wins():
    body = apply_negative_prompt({
        "prompt": "a red bus -negative_prompt ignored text",
        "negative_prompt": "from the field",
    })
    assert body["prompt"] == "a red bus"
    assert body["negative_prompt"] == "from the field"


def test_apply_negative_prompt_empty_explicit_field_wins():
    body = apply_negative_prompt({
        "prompt": "a red bus -negative_prompt blurry",
        "negative_prompt": "",
    })
    assert body["prompt"] == "a red bus"
    assert body["negative_prompt"] == ""


def test_apply_negative_prompt_parses_when_field_missing():
    body = apply_negative_prompt({"prompt": "a red bus --neg blurry, ugly", "steps": 20})
    assert body["prompt"] == "a red bus"
    assert body["negative_prompt"] == "blurry, ugly"
    assert body["steps"] == 20


def test_apply_negative_prompt_none_field_is_not_explicit():
    body = apply_negative_prompt({"prompt": "a cat --neg ugly", "negative_prompt": None})
    assert body["prompt"] == "a cat"
    assert body["negative_prompt"] == "ugly"


# --------------------------------------------------------------------------------------------
# Flash Attention flag syntax
# --------------------------------------------------------------------------------------------
NEW_HELP = """
-m,  --model FNAME
-fa, --flash-attn [on|off|auto]  set Flash Attention use (default: auto)
-ngl, --n-gpu-layers N
"""
OLD_HELP = """
-m, --model FNAME
-fa, --flash-attn                enable Flash Attention
-ngl, --n-gpu-layers N
"""


def test_flash_attn_syntax_detects_valued_and_bare():
    new_flags = llama.parse_help_flags(NEW_HELP) if hasattr(llama, "parse_help_flags") else None
    from backend.runner.moe import parse_help_flags

    new_flags = parse_help_flags(NEW_HELP)
    old_flags = parse_help_flags(OLD_HELP)
    assert llama.flash_attn_syntax(NEW_HELP, new_flags) == "value"
    assert llama.flash_attn_syntax(OLD_HELP, old_flags) == "flag"
    assert llama.flash_attn_syntax("", {"--ctx-size", "--model"}) == ""


def test_flash_attn_args_auto_omits_flag(tmp_path, monkeypatch):
    from backend.runner.base import ServerRuntime

    runtime = ServerRuntime(id="s1", model="/m/q.gguf")
    runtime.config = {"flash_attn": "auto"}
    binary = tmp_path / "llama-server"
    binary.write_text("x")
    monkeypatch.setattr(llama, "flash_attn_syntax", lambda *a, **k: "value")
    assert llama.flash_attn_args(runtime, binary) == []


def test_flash_attn_args_on_off_match_syntax(tmp_path, monkeypatch):
    from backend.runner.base import ServerRuntime
    from backend.runner import moe

    runtime = ServerRuntime(id="s1", model="/m/q.gguf")
    binary = tmp_path / "llama-server"
    binary.write_text("x")

    monkeypatch.setattr(moe, "help_output", lambda _b: (parse_set := {"--flash-attn", "-fa", "--model"}, NEW_HELP))
    runtime.config = {"flash_attn": "on"}
    assert llama.flash_attn_args(runtime, binary) == ["--flash-attn", "on"]
    runtime.config = {"flash_attn": "off"}
    assert llama.flash_attn_args(runtime, binary) == ["--flash-attn", "off"]

    monkeypatch.setattr(moe, "help_output", lambda _b: ({"--flash-attn", "-fa", "--model"}, OLD_HELP))
    runtime.config = {"flash_attn": "on"}
    assert llama.flash_attn_args(runtime, binary) == ["--flash-attn"]
    runtime.config = {"flash_attn": "off"}
    assert llama.flash_attn_args(runtime, binary) == []


def test_flash_attn_args_extra_flags_win(tmp_path, monkeypatch):
    from backend.runner.base import ServerRuntime
    from backend.runner import moe

    runtime = ServerRuntime(id="s1", model="/m/q.gguf", extra_flags="--flash-attn on")
    runtime.config = {"flash_attn": "off"}
    binary = tmp_path / "llama-server"
    binary.write_text("x")
    monkeypatch.setattr(moe, "help_output", lambda _b: ({"--flash-attn", "--model"}, NEW_HELP))
    assert llama.flash_attn_args(runtime, binary) == []


def test_normalize_flash_attn():
    assert llama.normalize_flash_attn("ON") == "on"
    assert llama.normalize_flash_attn("yes") == "on"
    assert llama.normalize_flash_attn("0") == "off"
    assert llama.normalize_flash_attn("") == "auto"
    assert llama.normalize_flash_attn("default") == "auto"


# --------------------------------------------------------------------------------------------
# ggml-rpc-server discovery + llama_build recording
# --------------------------------------------------------------------------------------------
def test_rpc_server_names_include_ggml_prefix():
    names = {n.lower() for n in agent.RPC_SERVER_NAMES}
    assert "ggml-rpc-server.exe" in names
    assert "ggml-rpc-server" in names
    assert "rpc-server.exe" in names
    assert "rpc-server" in names


def test_is_rpc_server_accepts_ggml_name(tmp_path):
    ggml = tmp_path / "ggml-rpc-server.exe"
    ggml.write_bytes(b"MZ")
    old = tmp_path / "rpc-server"
    old.write_bytes(b"x")
    other = tmp_path / "llama-server.exe"
    other.write_bytes(b"MZ")
    assert agent._is_rpc_server(ggml)
    assert agent._is_rpc_server(old)
    assert not agent._is_rpc_server(other)
    found = agent._rpc_servers_under(tmp_path)
    assert ggml in found and old in found


def test_remember_rpc_server_records_llama_build(tmp_path, monkeypatch):
    home = tmp_path / "worker"
    llama_dir = home / "llama" / "b12977" / "bin"
    llama_dir.mkdir(parents=True)
    binary = llama_dir / "ggml-rpc-server.exe"
    binary.write_bytes(b"MZ")
    cfg_path = home / "config.json"
    monkeypatch.setenv("ANVIL_WORKER_HOME", str(home))
    monkeypatch.setenv("ANVIL_WORKER_CONFIG", str(cfg_path))
    cfg = agent.remember_rpc_server({}, binary, backend="cuda")
    assert cfg["rpc_server"] == str(binary)
    assert cfg["llama_build"] == "b12977"
    assert cfg["backend"] == "cuda"
    saved = json.loads(cfg_path.read_text())
    assert saved["llama_build"] == "b12977"
    assert saved["rpc_server"] == str(binary)
