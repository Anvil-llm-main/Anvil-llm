"""Kokoro ONNX command-line runner (v1.5.4m).

This file is *copied* into ``engines/tts/kokoro/bin/kokoro_tts.py`` at install time and executed
by the Kokoro virtualenv's Python through the ``kokoro-tts`` shell launcher, so it must only
depend on ``kokoro-onnx`` and ``soundfile`` (never on the Anvil-LLM backend).

Usage: ``kokoro-tts --model kokoro-v1.0.onnx --voices voices-v1.0.bin --voice bf_emma
--speed 1.0 --output out.wav [--text "Hello"]`` (text is read from stdin when --text is absent).
"""

from __future__ import annotations

import argparse
import sys


def lang_for_voice(voice: str) -> str:
    return "en-gb" if str(voice or "").startswith(("bf_", "bm_")) else "en-us"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kokoro-tts", description="Kokoro ONNX text-to-speech")
    parser.add_argument("--model", required=True)
    parser.add_argument("--voices", required=True)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--lang", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--text", default=None)
    args = parser.parse_args(argv)

    text = args.text if args.text is not None else sys.stdin.read()
    text = (text or "").strip()
    if not text:
        print("kokoro-tts: no input text", file=sys.stderr)
        return 2

    import soundfile
    from kokoro_onnx import Kokoro

    engine = Kokoro(args.model, args.voices)
    available = list(engine.get_voices())
    if args.voice not in available:
        print(f"kokoro-tts: unknown voice '{args.voice}'. Available: {', '.join(sorted(available))}", file=sys.stderr)
        return 3
    speed = min(2.0, max(0.5, args.speed))
    samples, rate = engine.create(text, voice=args.voice, speed=speed, lang=args.lang or lang_for_voice(args.voice))
    soundfile.write(args.output, samples, rate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
