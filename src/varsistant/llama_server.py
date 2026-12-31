"""Start and stop a local llama-server. It listens on this computer only."""

import socket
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
MODEL = ROOT / "models" / "Qwen3.5-2B-Q4_K_M.gguf"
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
        *("--parallel", "1"),  # one user, so no memory for more conversations
        *("--reasoning", "off"),  # silent thinking would delay the first word
        *extra,
    ]


def is_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
            return True
    except OSError:
        return False


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))  # 0 = let the system choose
        return probe.getsockname()[1]


@contextmanager
def running(
    model: Path = MODEL, *, extra: Sequence[str] = (), timeout_s: float = 120
) -> Iterator[str]:
    """Start a server on a free port, give its API address, and stop it afterwards."""
    port = free_port()
    line = command(model=model, port=port, extra=extra)
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(line, stdout=log, stderr=subprocess.STDOUT)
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
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            server.terminate()
            server.wait(timeout=30)
