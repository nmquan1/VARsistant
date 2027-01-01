"""Compare two engines for Kokoro-82M: the official package (torch) and kokoro-onnx (ONNX Runtime).

Each call is one run of the 10 sentences of tts_spike.py, after one warm-up sentence. The run is
added to the result file, so alternate the engines and repeat.

Usage: python bench/tts_engines.py torch|onnx cuda|cpu [--onnx-files FOLDER] [--out FILE]
kokoro-onnx needs its own environment; see bench/README.md.
"""

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from common import gpu, peak_memory_mib, summarize

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
VOICE = "af_heart"
Say = Callable[[str], tuple[np.ndarray, int]]


def load_torch(device: str) -> Say:
    from varsistant.adapters.kokoro_tts import KokoroTTS

    tts = KokoroTTS(ROOT / "models" / "kokoro", device=device, voice=VOICE)

    def say(text: str) -> tuple[np.ndarray, int]:
        audio = tts.synthesize(text)
        return audio.samples, audio.sample_rate

    return say


def load_onnx(device: str, files: Path) -> Say:
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    providers: list = ["CPUExecutionProvider"]
    if device == "cuda":
        ort.preload_dlls()
        cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
        providers.insert(0, cuda)
    session = ort.InferenceSession(str(files / "kokoro-v1.0.onnx"), providers=providers)
    if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime does not use the GPU")
    kokoro = Kokoro.from_session(session, str(files / "voices-v1.0.bin"))
    return lambda text: kokoro.create(text, voice=VOICE, lang="en-us")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["torch", "onnx"])
    parser.add_argument("device", choices=["cuda", "cpu"])
    parser.add_argument("--onnx-files", type=Path, default=ROOT / "models" / "kokoro-onnx")
    parser.add_argument("--out", type=Path, default=RESULTS / "tts_engines.json")
    args = parser.parse_args()
    spike = json.loads((RESULTS / "tts.json").read_text(encoding="utf-8"))
    sentences = [sentence["text"] for sentence in spike["sentences"]]

    used_before = int(gpu("memory.used"))
    if args.engine == "torch":
        say = load_torch(args.device)
    else:
        say = load_onnx(args.device, args.onnx_files)
    say("This is a warm-up sentence.")
    timed = []
    for text in sentences:
        start = time.perf_counter()
        samples, sample_rate = say(text)
        ms = (time.perf_counter() - start) * 1000
        timed.append({"text": text, "time_ms": ms, "audio_s": len(samples) / sample_rate})
    peak = peak_memory_mib(lambda: [say(text) for text in sentences])

    packages = {"torch": ("kokoro", "torch"), "onnx": ("kokoro-onnx", "onnxruntime-gpu")}
    run = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "engine": args.engine,
        "device": args.device,
        "packages": {name: version(name) for name in packages[args.engine]},
        "gpu": gpu("name"),
        "gpu_memory_used_before_mib": used_before,
        "gpu_memory_added_at_peak_mib": peak - used_before,
        "time_ms": summarize([sentence["time_ms"] for sentence in timed]),
        "sentences": timed,
    }
    runs = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else []
    args.out.write_text(json.dumps([*runs, run], indent=2) + "\n", encoding="utf-8")
    print(run["engine"], run["device"], run["time_ms"], run["gpu_memory_added_at_peak_mib"], "MiB")


if __name__ == "__main__":
    main()
