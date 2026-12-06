#!/usr/bin/env bash
# Start llama-server on localhost only (not reachable from the LAN).
#
# Usage: bash scripts/run_llama_server.sh
# Check: curl -s http://127.0.0.1:8080/health
#        ss -ltnp | grep 8080   # must show 127.0.0.1:8080, not 0.0.0.0
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HOME/opt/llama.cpp}"
MODEL="${MODEL:-$ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"

exec "$LLAMA_DIR/build/bin/llama-server" \
  --model "$MODEL" \
  --host localhost \
  --port 8080 \
  --n-gpu-layers 99 \
  --ctx-size 4096
