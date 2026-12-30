"""Start only llama-server on localhost, with defaults that work without any option.

Usage: python scripts/run_server.py [--model FILE] [--port N] [--ctx-size N] [--gpu-layers N]
Any other option is passed on to llama-server, for example: --temp 0
Press Ctrl+C to stop.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from varsistant.llama_server import MODEL, PORT, SERVER, command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", type=Path, default=SERVER, help="path to llama-server")
    parser.add_argument("--model", type=Path, default=MODEL, help="path to a .gguf file")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--ctx-size", type=int, default=4096, help="prompt + reply, in tokens")
    parser.add_argument("--gpu-layers", type=int, default=99, help="0 = CPU only")
    args, extra = parser.parse_known_args()

    try:
        line = command(
            args.server,
            args.model,
            port=args.port,
            ctx_size=args.ctx_size,
            gpu_layers=args.gpu_layers,
            extra=extra,
        )
    except FileNotFoundError as error:
        parser.error(str(error))

    print(f"Server: http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    server = subprocess.Popen(line)
    try:
        return server.wait()
    except KeyboardInterrupt:  # Ctrl+C also reaches llama-server, so let it finish
        return server.wait()


if __name__ == "__main__":
    sys.exit(main())
