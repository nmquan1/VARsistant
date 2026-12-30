"""Measure the TTS stage alone: load time, time to first audio, real-time factor, GPU memory.

Sends one warm-up sentence (not recorded), then 10 sentences once each through KokoroTTS.
Kokoro returns a sentence only when all of it is ready, so the time to first audio is the
time for the whole sentence. A second, untimed pass samples GPU memory.

Usage: python bench/tts_spike.py [--device cuda|cpu] [--out FILE] [--save-audio FOLDER]
Run python bench/download_tts.py first.
"""

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import soundfile
from common import gpu, peak_memory_mib, summarize

from varsistant.adapters.kokoro_tts import REPO, KokoroTTS

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "kokoro"
OUT = ROOT / "bench" / "results" / "tts.json"
VOICE = "af_heart"
WARM_UP = "This is a warm-up sentence."
SENTENCES = {
    "short": [
        "Yes, of course.",
        "It is about seven minutes.",
        "The capital of Australia is Canberra.",
        "Try a short walk before you go to bed.",
    ],
    "medium": [
        "A graphics card draws images and runs AI models very quickly.",
        "William Shakespeare wrote Romeo and Juliet in the 1590s.",
        "I read that book yesterday, and you can read it tomorrow.",
        "Dr. Nguyen lives in Hanoi, but she works in Leicester on Wednesdays.",
    ],
    "long": [
        "The sky looks blue because air scatters blue light much more than red light, "
        "so blue reaches your eyes from every direction.",
        "To remove a coffee stain, rinse the shirt with cold water, rub in a little soap, "
        "wait ten minutes, and then wash it as usual.",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--save-audio", type=Path, help="folder for the 10 .wav files")
    args = parser.parse_args()

    before = {
        "memory_used_mib": int(gpu("memory.used")),
        "gpu_utilization_percent": int(gpu("utilization.gpu")),
    }
    start = time.perf_counter()
    tts = KokoroTTS(MODEL_DIR, device=args.device, voice=VOICE)
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    tts.synthesize(WARM_UP)
    warm_up_ms = (time.perf_counter() - start) * 1000

    results = []
    for length, sentences in SENTENCES.items():
        for text in sentences:
            start = time.perf_counter()
            audio = tts.synthesize(text)
            seconds = time.perf_counter() - start
            results.append(
                {
                    "length": length,
                    "text": text,
                    "first_audio_ms": seconds * 1000,
                    "audio_s": audio.duration_s,
                    "rtf": seconds / audio.duration_s,
                }
            )
            if args.save_audio:
                args.save_audio.mkdir(parents=True, exist_ok=True)
                path = args.save_audio / f"{len(results):02d}.wav"
                soundfile.write(path, audio.samples, audio.sample_rate)

    peak = peak_memory_mib(lambda: [tts.synthesize(result["text"]) for result in results])

    result = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "gpu": gpu("name"),
        "driver": gpu("driver_version"),
        "packages": {name: version(name) for name in ("kokoro", "misaki", "torch")},
        "model": REPO,
        "voice": VOICE,
        "device": args.device,
        "gpu_before_load": before,
        "load_s": load_s,
        "warm_up_ms": warm_up_ms,
        "gpu_memory_peak_mib": peak,
        "gpu_memory_added_at_peak_mib": peak - before["memory_used_mib"],
        "summary": {
            name: summarize([sentence[name] for sentence in results])
            for name in ("first_audio_ms", "rtf")
        },
        "first_audio_ms_p50_by_length": {
            length: summarize([r["first_audio_ms"] for r in results if r["length"] == length])[
                "p50"
            ]
            for length in SENTENCES
        },
        "sentences": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sentences"}, indent=2))


if __name__ == "__main__":
    main()
