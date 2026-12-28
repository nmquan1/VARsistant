"""Measure the LLM stage alone: time to first token, prefill and decode speed, GPU memory.

Starts its own llama-server on localhost, sends one warm-up request (not recorded), then 20
prompts one at a time through LlamaCppLLM, with the prompt cache off.

Usage: python bench/llm_spike.py --server PATH_TO_LLAMA_SERVER [--out FILE]
"""

import argparse
import asyncio
import json
import platform
import re
import statistics
import subprocess
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.domain import Message

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
OUT = ROOT / "bench" / "results" / "llm.json"
SYSTEM = "You are a voice assistant. Answer in one or two short spoken sentences."
WARM_UP = "Say hello."
PROMPTS = [
    "What is the capital of Australia?",
    "How long should I boil an egg?",
    "Why is the sky blue?",
    "Give me a tip for sleeping better.",
    "What does a graphics card do?",
    "How many minutes are there in a day?",
    "Suggest a quick breakfast.",
    "What is the difference between weather and climate?",
    "How do I remove a coffee stain from a shirt?",
    "Who wrote Romeo and Juliet?",
    "What is a good way to start learning Python?",
    "Why do cats purr?",
    "Explain what an operating system is.",
    "How far away is the Moon?",
    "What should I pack for a rainy weekend trip?",
    "How does a microwave heat food?",
    "Give me one idea for a birthday present.",
    "What is machine learning?",
    "How often should I water a cactus?",
    "Tell me a fun fact about the ocean.",
]


def get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as reply:
        return reply.read().decode()


def counters(root_url: str) -> dict[str, float]:
    """Read llama-server's running totals. Two reads give the numbers for one request."""
    pairs = re.findall(r"^llamacpp:(\w+) (\S+)$", get(f"{root_url}/metrics"), re.MULTILINE)
    return {name: float(value) for name, value in pairs}


def gpu(field: str) -> str:
    command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return subprocess.check_output(command, text=True).strip()


def wait_until_ready(root_url: str, server: subprocess.Popen, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server stopped with exit code {server.returncode}")
        try:
            get(f"{root_url}/health")
            return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError("llama-server was not ready in time")


async def ask(llm: LlamaCppLLM, root_url: str, prompt: str) -> dict:
    before = counters(root_url)
    start = time.perf_counter()
    first = None
    pieces = []
    async for piece in llm.stream([Message("system", SYSTEM), Message("user", prompt)]):
        if first is None:
            first = time.perf_counter()
        pieces.append(piece)
    end = time.perf_counter()
    if first is None:
        raise RuntimeError(f"empty reply to {prompt!r}")

    after = counters(root_url)
    used = {name: after[name] - before[name] for name in after}
    return {
        "prompt": prompt,
        "reply": "".join(pieces),
        "ttft_ms": (first - start) * 1000,
        "total_ms": (end - start) * 1000,
        "prompt_tokens": round(used["prompt_tokens_total"]),
        "reply_tokens": round(used["tokens_predicted_total"]),
        "prefill_tok_s": used["prompt_tokens_total"] / used["prompt_seconds_total"],
        "decode_tok_s": used["tokens_predicted_total"] / used["tokens_predicted_seconds_total"],
    }


async def run(root_url: str) -> list[dict]:
    llm = LlamaCppLLM(f"{root_url}/v1", MODEL.stem, cache_prompt=False)
    await ask(llm, root_url, WARM_UP)
    return [await ask(llm, root_url, prompt) for prompt in PROMPTS]


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "p50": statistics.median(values),
        "p95": statistics.quantiles(values, n=20, method="inclusive")[-1],
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="path to the llama-server program")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()

    root_url = f"http://127.0.0.1:{args.port}"
    flags = ["--host", "127.0.0.1", "--port", str(args.port), "--n-gpu-layers", "99"]
    flags += ["--ctx-size", "4096", "--parallel", "1", "--predict", "128", "--temp", "0"]
    flags += ["--metrics"]
    version = subprocess.run([args.server, "--version"], capture_output=True, text=True)

    other_load = {
        "memory_used_mib": int(gpu("memory.used")),
        "gpu_utilization_percent": int(gpu("utilization.gpu")),
    }
    with tempfile.TemporaryFile() as log:
        command = [args.server, "--model", str(MODEL), *flags]
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(root_url, server)
            requests = asyncio.run(run(root_url))
            memory_after = int(gpu("memory.used"))
        finally:
            server.terminate()
            server.wait(timeout=30)

    result = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "gpu": gpu("name"),
        "driver": gpu("driver_version"),
        "llama_server": (version.stdout + version.stderr).strip().splitlines(),
        "model": MODEL.name,
        "server_flags": flags,
        "prompt_cache": False,
        "warm_up_requests_dropped": 1,
        "gpu_before_server_start": other_load,
        "gpu_memory_added_mib": memory_after - other_load["memory_used_mib"],
        "summary": {
            name: summarize([request[name] for request in requests])
            for name in ("ttft_ms", "total_ms", "prefill_tok_s", "decode_tok_s")
        },
        "requests": requests,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "requests"}, indent=2))


if __name__ == "__main__":
    main()
