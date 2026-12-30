"""Start VARsistant: speak into the microphone and read the reply.

This file only starts the parts and connects them. The work happens in adapters/.

Usage: uv run varsistant [--asr-only] [--asr-device cuda|cpu]
"""

import argparse
import asyncio
import time
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np

from varsistant import llama_server
from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.adapters.parakeet_asr import ParakeetASR
from varsistant.domain import ASR, LLM, AudioChunk, Message
from varsistant.microphone import record_until_enter

ASR_MODEL_DIR = llama_server.ROOT / "models" / "parakeet-v2"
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


def talk(asr: ASR, llm: LLM | None, record: Callable[[], AudioChunk]) -> None:
    """Listen, write down and answer, until the user types q."""
    history: list[Message] = []
    with asyncio.Runner() as runner:  # one event loop for all replies keeps the connection open
        while input("\nPress Enter to talk (q = quit) ").strip().lower() != "q":
            audio = record()
            start = time.perf_counter()
            text = asr.transcribe(audio)
            asr_ms = (time.perf_counter() - start) * 1000
            if not text:
                print("I heard no words. Is the right microphone selected?")
                continue
            print(f"You: {text}   [ASR {asr_ms:.0f} ms, {audio.duration_s:.1f} s of sound]")
            if llm is not None:
                history.append(Message("user", text))
                history.append(Message("assistant", runner.run(answer(llm, history))))


def main() -> None:
    parser = argparse.ArgumentParser(prog="varsistant", description=__doc__)
    parser.add_argument("--asr-only", action="store_true", help="only write down what I say")
    parser.add_argument("--asr-device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if not ASR_MODEL_DIR.is_dir():
        parser.error("Parakeet is missing. Run: uv run python bench/download_asr.py")

    try:
        if not args.asr_only:
            print("Starting llama-server...", flush=True)
        with nullcontext() if args.asr_only else llama_server.running() as url:
            print("Loading Parakeet...", flush=True)
            asr = ParakeetASR(ASR_MODEL_DIR, device=args.asr_device)
            asr.transcribe(AudioChunk(np.zeros(32_000, dtype=np.float32), 16_000))  # warm up
            talk(asr, LlamaCppLLM(url, "local") if url else None, record_until_enter)
    except FileNotFoundError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
