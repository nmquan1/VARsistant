"""Start VARsistant: speak into the microphone and hear the reply.

This file only starts the parts and connects them. The work happens in adapters/.

Usage: uv run varsistant [--asr-only | --no-voice] [--asr-device cuda|cpu] [--tts-device cuda|cpu]
"""

import argparse
import asyncio
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from varsistant import llama_server
from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.adapters.parakeet_asr import ParakeetASR
from varsistant.domain import ASR, LLM, TTS, AudioChunk, Message
from varsistant.microphone import record_until_enter
from varsistant.speaker import play

ASR_MODEL_DIR = llama_server.ROOT / "models" / "parakeet-v2"
TTS_MODEL_DIR = llama_server.ROOT / "models" / "kokoro"
SYSTEM = "You are a voice assistant. Answer in one or two short spoken sentences."
HISTORY = 9  # messages sent with each question; odd, so the oldest one is mine and not the reply


async def answer(llm: LLM, history: list[Message]) -> str:
    """Print the reply while it is written, and return all of it."""
    start = time.perf_counter()
    first_ms = None
    reply = ""
    print("Bot: ", end="", flush=True)
    async for piece in llm.stream([Message("system", SYSTEM), *history[-HISTORY:]]):
        if first_ms is None:
            first_ms = (time.perf_counter() - start) * 1000
        print(piece, end="", flush=True)
        reply += piece
    print("" if first_ms is None else f"   [first word {first_ms:.0f} ms]")
    return reply


def talk(
    asr: ASR,
    llm: LLM | None,
    tts: TTS | None,
    record: Callable[[], AudioChunk],
    speak: Callable[[AudioChunk], None],
) -> None:
    """Listen, write down, answer and speak, until the user types q."""
    history: list[Message] = []
    with asyncio.Runner() as runner:  # one event loop for all replies keeps the connection open
        while input("\nPress Enter to talk (q = quit) ").strip().lower() != "q":
            audio = record()
            start = released = time.perf_counter()
            text = asr.transcribe(audio)
            asr_ms = (time.perf_counter() - start) * 1000
            if not text:
                print("I heard no words. Is the right microphone selected?")
                continue
            print(f"You: {text}   [ASR {asr_ms:.0f} ms, {audio.duration_s:.1f} s of sound]")
            if llm is not None:
                history.append(Message("user", text))
                reply = runner.run(answer(llm, history))
                history.append(Message("assistant", reply))
                if tts is not None:
                    start = time.perf_counter()
                    voice = tts.synthesize(reply)
                    done = time.perf_counter()
                    print(
                        f"     [voice {(done - start) * 1000:.0f} ms, "
                        f"{(done - released) * 1000:.0f} ms from the end of the recording]"
                    )
                    speak(voice)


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
            talk(asr, llm, tts, record_until_enter, play)
    except FileNotFoundError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
