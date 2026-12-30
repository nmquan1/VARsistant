"""Helpers shared by the benchmark scripts."""

import statistics
import subprocess


def gpu(field: str) -> str:
    """Read one nvidia-smi value, for example memory.used (MiB, all programs together)."""
    command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return subprocess.check_output(command, text=True).strip()


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "p50": statistics.median(values),
        "p95": statistics.quantiles(values, n=20, method="inclusive")[-1],
        "min": min(values),
        "max": max(values),
    }
