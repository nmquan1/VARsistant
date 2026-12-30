"""Start and stop a local llama-server. It listens on this computer only."""

import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPT = Path.home() / "opt"
if sys.platform == "win32":
    SERVER = OPT / "llama.cpp-b13368" / "llama-server.exe"
else:  # where scripts/setup_llama_cpp.sh builds it
    SERVER = OPT / "llama.cpp" / "build" / "bin" / "llama-server"
MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
PORT = 8080


def command(
    server: Path = SERVER,
    model: Path = MODEL,
    *,
    port: int = PORT,
    ctx_size: int = 4096,
    gpu_layers: int = 99,
    extra: Sequence[str] = (),
) -> list[str]:
    for path in (server, model):
        if not path.is_file():
            raise FileNotFoundError(f"file not found: {path}")
    return [
        *(str(server), "--model", str(model)),
        *("--host", "127.0.0.1", "--port", str(port)),
        *("--ctx-size", str(ctx_size), "--n-gpu-layers", str(gpu_layers)),
        *extra,
    ]


def is_ready(port: int = PORT) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
            return True
    except OSError:
        return False


@contextmanager
def running(port: int = PORT, timeout_s: float = 120) -> Iterator[str]:
    """Give the API address of a ready server, and stop the server afterwards.

    A server that already runs on this port is used as it is, and is not stopped.
    """
    url = f"http://127.0.0.1:{port}/v1"
    if is_ready(port):
        yield url
        return

    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(command(port=port), stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout_s
            while not is_ready(port):
                if server.poll() is not None:
                    log.seek(0)
                    tail = log.read().decode(errors="replace")[-1000:]
                    raise RuntimeError(f"llama-server stopped by itself:\n{tail}")
                if time.monotonic() > deadline:
                    raise TimeoutError("llama-server was not ready in time")
                time.sleep(0.2)
            yield url
        finally:
            server.terminate()
            server.wait(timeout=30)
