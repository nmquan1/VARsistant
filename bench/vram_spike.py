"""Run ASR, LLM and TTS together: peak GPU memory, and the time of each stage.

Kokoro first speaks 20 questions. Each question then goes through the whole chain, one at a
time: speech to text, the complete reply, reply to speech. This is what the app does today,
without the microphone and the speaker. A second, untimed pass samples GPU memory.

With --gap the GPU rests before each question, as it does while a person thinks and talks.

Usage: python bench/vram_spike.py --out FILE [--llm-model FILE] [--gap SECONDS]
       [--asr-device cuda|cpu] [--tts-device cuda|cpu]
Run download_asr.py, download_tts.py and download_llm.py in this folder first.
"""

import argparse
import asyncio
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

from common import gpu, peak_memory_mib, summarize
from llm_spike import PROMPTS, SYSTEM

from varsistant import llama_server
from varsistant.adapters.kokoro_tts import KokoroTTS
from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.adapters.parakeet_asr import ParakeetASR
from varsistant.domain import AudioChunk, Message

ROOT = Path(__file__).resolve().parent.parent
SERVER_FLAGS = ["--temp", "0", "--predict", "128"]


async def reply_to(llm: LlamaCppLLM, text: str) -> tuple[str, float]:
    """Return the complete reply and the time of its first piece."""
    first = None
    reply = ""
    async for piece in llm.stream([Message("system", SYSTEM), Message("user", text)]):
        if first is None:
            first = time.perf_counter()
        reply += piece
    if first is None:
        raise RuntimeError(f"empty reply to {text!r}")
    return reply, first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-model", type=Path, default=llama_server.MODEL)
    parser.add_argument("--asr-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--tts-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--gap", type=float, default=0, help="seconds of rest before a question")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    before = {
        "memory_used_mib": int(gpu("memory.used")),
        "gpu_utilization_percent": int(gpu("utilization.gpu")),
    }
    server = llama_server.running(args.llm_model, extra=SERVER_FLAGS)
    with server as url, asyncio.Runner() as runner:
        asr = ParakeetASR(ROOT / "models" / "parakeet-v2", device=args.asr_device)
        tts = KokoroTTS(ROOT / "models" / "kokoro", device=args.tts_device)
        llm = LlamaCppLLM(url, args.llm_model.stem)
        questions = [tts.synthesize(prompt) for prompt in PROMPTS]

        def ask(question: AudioChunk) -> dict:
            start = time.perf_counter()
            heard = asr.transcribe(question)
            asr_done = time.perf_counter()
            reply, first_piece = runner.run(reply_to(llm, heard))
            llm_done = time.perf_counter()
            voice = tts.synthesize(reply)
            end = time.perf_counter()
            return {
                "heard": heard,
                "reply": reply,
                "question_s": question.duration_s,
                "reply_s": voice.duration_s,
                "asr_ms": (asr_done - start) * 1000,
                "llm_first_piece_ms": (first_piece - asr_done) * 1000,
                "llm_ms": (llm_done - asr_done) * 1000,
                "tts_ms": (end - llm_done) * 1000,
                "total_ms": (end - start) * 1000,
            }

        ask(questions[0])  # warm-up, not recorded
        requests = []
        for prompt, question in zip(PROMPTS, questions, strict=True):
            time.sleep(args.gap)
            requests.append({"question": prompt, **ask(question)})
        peak = peak_memory_mib(lambda: [ask(question) for question in questions])

    total = int(gpu("memory.total"))
    result = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "gpu": gpu("name"),
        "driver": gpu("driver_version"),
        "llm_model": args.llm_model.name,
        "server_flags": SERVER_FLAGS,
        "asr_device": args.asr_device,
        "tts_device": args.tts_device,
        "gap_s": args.gap,
        "gpu_before_load": before,
        "gpu_memory_total_mib": total,
        "gpu_memory_peak_mib": peak,
        "gpu_memory_headroom_mib": total - peak,
        "gpu_memory_added_at_peak_mib": peak - before["memory_used_mib"],
        "summary": {
            name: summarize([request[name] for request in requests])
            for name in ("asr_ms", "llm_first_piece_ms", "llm_ms", "tts_ms", "total_ms")
        },
        "requests": requests,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "requests"}, indent=2))


if __name__ == "__main__":
    main()
