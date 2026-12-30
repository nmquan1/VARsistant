"""Measure the ASR stage alone: load time, time per clip, real-time factor, GPU memory.

Sends one warm-up clip of silence (not recorded), then the 10 clips once each through
ParakeetASR. Once each matters: the first clip of a new length is slower than a repeat, and
a real question nearly always has a new length. A second, untimed pass samples GPU memory.

Usage: python bench/asr_spike.py [--device cuda|cpu] [--out FILE]
Run python bench/download_asr.py first.
"""

import argparse
import json
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile

from varsistant.adapters.parakeet_asr import MODEL, ParakeetASR
from varsistant.domain import AudioChunk

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "bench" / "clips"
MODEL_DIR = ROOT / "models" / "parakeet-v2"
OUT = ROOT / "bench" / "results" / "asr.json"


def gpu(field: str) -> str:
    command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return subprocess.check_output(command, text=True).strip()


def load_clips() -> list[tuple[dict, AudioChunk]]:
    listing = json.loads((CLIPS / "asr.json").read_text(encoding="utf-8"))
    clips = []
    for clip in listing["clips"]:
        samples, sample_rate = soundfile.read(CLIPS / f"{clip['id']}.flac", dtype="float32")
        clips.append((clip, AudioChunk(samples, sample_rate)))
    return clips


def measure(asr: ParakeetASR, clip: dict, audio: AudioChunk) -> dict:
    start = time.perf_counter()
    text = asr.transcribe(audio)
    seconds = time.perf_counter() - start
    if not text:
        raise RuntimeError(f"no text for {clip['id']}")
    return {
        "clip": clip["id"],
        "reference": clip["text"],
        "text": text,
        "audio_s": audio.duration_s,
        "time_ms": seconds * 1000,
        "rtf": seconds / audio.duration_s,
    }


def peak_memory_mib(asr: ParakeetASR, clips: list[tuple[dict, AudioChunk]]) -> int:
    """Highest total GPU memory use seen while all clips run once more, sampled by nvidia-smi."""
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    sampler = subprocess.Popen([*command, "-lms", "20"], stdout=subprocess.PIPE, text=True)
    try:
        time.sleep(0.5)
        for _, audio in clips:
            asr.transcribe(audio)
    finally:
        sampler.terminate()
    output, _ = sampler.communicate(timeout=10)
    return max(int(line) for line in output.split() if line.isdigit())


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "p50": statistics.median(values),
        "p95": statistics.quantiles(values, n=20, method="inclusive")[-1],
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    clips = load_clips()
    before = {
        "memory_used_mib": int(gpu("memory.used")),
        "gpu_utilization_percent": int(gpu("utilization.gpu")),
    }

    start = time.perf_counter()
    asr = ParakeetASR(MODEL_DIR, device=args.device)
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    asr.transcribe(AudioChunk(np.zeros(32_000, dtype=np.float32), 16_000))
    warm_up_ms = (time.perf_counter() - start) * 1000

    results = [measure(asr, clip, audio) for clip, audio in clips]
    peak = peak_memory_mib(asr, clips)

    result = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "gpu": gpu("name"),
        "driver": gpu("driver_version"),
        "packages": {name: version(name) for name in ("onnx-asr", "onnxruntime-gpu", "torch")},
        "model": MODEL,
        "precision": "fp16",
        "device": args.device,
        "gpu_before_load": before,
        "load_s": load_s,
        "warm_up_ms": warm_up_ms,
        "gpu_memory_peak_mib": peak,
        "gpu_memory_added_at_peak_mib": peak - before["memory_used_mib"],
        "summary": {
            name: summarize([clip[name] for clip in results]) for name in ("time_ms", "rtf")
        },
        "clips": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
    main()
