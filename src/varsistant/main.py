"""Start VARsistant: speak into the microphone and hear the reply.

This file only starts the parts and connects them. The work happens in adapters/.

Usage: uv run varsistant [--asr-only | --no-voice] [--asr-device cuda|cpu] [--tts-device cuda|cpu]
"""

import argparse
import asyncio
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from varsistant import llama_server
from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.adapters.parakeet_asr import ParakeetASR
from varsistant.domain import TTS, AudioChunk, Message, Timing
from varsistant.microphone import record_until_enter
from varsistant.pipeline.offline import OfflinePipeline
from varsistant.speaker import play

ASR_MODEL_DIR = llama_server.ROOT / "models" / "parakeet-v2"
TTS_MODEL_DIR = llama_server.ROOT / "models" / "kokoro"
SYSTEM = "You are a voice assistant. Answer in one or two short spoken sentences."
HISTORY = 8  # earlier messages sent with each question; even, so the oldest one is a question


def talk(
    pipeline: OfflinePipeline,
    record: Callable[[], AudioChunk],
    speak: Callable[[AudioChunk], None],
) -> None:
    """Listen, answer and speak, until the user types q."""
    history: list[Message] = []

    def show_heard(text: str) -> None:
        if not text:
            print("I heard no words. Is the right microphone selected?")
            return
        print(f"You: {text}")
        if pipeline.llm is not None:
            print("Bot: ", end="", flush=True)

    def show_piece(piece: str) -> None:
        print(piece, end="", flush=True)

    with asyncio.Runner() as runner:  # one event loop for all replies keeps the connection open
        while input("\nPress Enter to talk (q = quit) ").strip().lower() != "q":
            turn = runner.run(
                pipeline.run(record(), history[-HISTORY:], on_heard=show_heard, on_piece=show_piece)
            )
            if not turn.heard:
                continue
            if pipeline.llm is not None:
                print()
                history += [Message("user", turn.heard), Message("assistant", turn.reply)]
            print(f"     [{describe(turn.timing)}]")
            if turn.voice is not None:
                speak(turn.voice)


def describe(timing: Timing) -> str:
    """For example: ASR 150 ms, first word 110 ms, full reply 350 ms, voice 220 ms, ..."""
    stages = {
        "ASR": timing.asr_ms,
        "first word": timing.llm_first_piece_ms,
        "full reply": timing.llm_ms,
        "voice": timing.tts_ms,
        "total": timing.total_ms,
    }
    return ", ".join(f"{name} {ms:.0f} ms" for name, ms in stages.items() if ms is not None)


def load_tts(device: str) -> TTS:
    print("Loading Kokoro...", flush=True)
    from varsistant.adapters.kokoro_tts import KokoroTTS  # slow to import, so only when needed

    tts = KokoroTTS(TTS_MODEL_DIR, device=device)
    tts.synthesize("Hello.")  # warm up
    return tts


def main() -> None:
    parser = argparse.ArgumentParser(prog="varsistant", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--asr-only", action="store_true", help="only write down what I say")
    mode.add_argument("--no-voice", action="store_true", help="show the reply without speaking it")
    parser.add_argument("--llm-model", type=Path, default=llama_server.MODEL, help="a .gguf file")
    parser.add_argument("--asr-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--tts-device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if not ASR_MODEL_DIR.is_dir():
        parser.error("Parakeet is missing. Run: uv run python bench/download_asr.py")
    voice = not (args.asr_only or args.no_voice)
    if voice and not TTS_MODEL_DIR.is_dir():
        parser.error("Kokoro is missing. Run: uv run python bench/download_tts.py")

    try:
        if not args.asr_only:
            print("Starting llama-server...", flush=True)
        with nullcontext() if args.asr_only else llama_server.running(args.llm_model) as url:
            print("Loading Parakeet...", flush=True)
            asr = ParakeetASR(ASR_MODEL_DIR, device=args.asr_device)
            asr.transcribe(AudioChunk(np.zeros(32_000, dtype=np.float32), 16_000))  # warm up
            tts = load_tts(args.tts_device) if voice else None
            llm = LlamaCppLLM(url, "local") if url else None
            talk(OfflinePipeline(asr, llm, tts, system=SYSTEM), record_until_enter, play)
    except FileNotFoundError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
