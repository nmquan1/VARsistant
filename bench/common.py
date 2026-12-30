"""Helpers shared by the benchmark scripts."""

import statistics
import subprocess
import time
from collections.abc import Callable


def gpu(field: str) -> str:
    """Read one nvidia-smi value, for example memory.used (MiB, all programs together)."""
    command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return subprocess.check_output(command, text=True).strip()


def peak_memory_mib(work: Callable[[], object]) -> int:
    """Highest total GPU memory use seen while `work` runs, sampled by nvidia-smi."""
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    sampler = subprocess.Popen([*command, "-lms", "20"], stdout=subprocess.PIPE, text=True)
    try:
        time.sleep(0.5)
        work()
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
