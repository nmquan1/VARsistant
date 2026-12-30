"""Start llama-server on localhost, with defaults that work without any option.

Usage: python scripts/run_server.py [--model FILE] [--port N] [--ctx-size N] [--gpu-layers N]
Any other option is passed on to llama-server, for example: --temp 0
Press Ctrl+C to stop.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPT = Path.home() / "opt"
if sys.platform == "win32":
    SERVER = OPT / "llama.cpp-b13368" / "llama-server.exe"
else:  # where scripts/setup_llama_cpp.sh builds it
    SERVER = OPT / "llama.cpp" / "build" / "bin" / "llama-server"
MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", type=Path, default=SERVER, help="path to llama-server")
    parser.add_argument("--model", type=Path, default=MODEL, help="path to a .gguf file")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, default=4096, help="prompt + reply, in tokens")
    parser.add_argument("--gpu-layers", type=int, default=99, help="0 = CPU only")
    args, extra = parser.parse_known_args()

    for path in (args.server, args.model):
        if not path.is_file():
            parser.error(f"file not found: {path}")

    command = [str(args.server), "--model", str(args.model)]
    command += ["--host", "127.0.0.1", "--port", str(args.port)]
    command += ["--ctx-size", str(args.ctx_size), "--n-gpu-layers", str(args.gpu_layers)]
    command += extra
    print(f"Server: http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)

    server = subprocess.Popen(command)
    try:
        return server.wait()
    except KeyboardInterrupt:  # Ctrl+C also reaches llama-server, so let it finish
        return server.wait()


if __name__ == "__main__":
    sys.exit(main())
