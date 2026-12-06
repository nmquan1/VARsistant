#!/usr/bin/env bash
# Build llama.cpp natively with CUDA and download a small test model.
#
# Network: github.com (clone; turn the MoMo VPN off first), huggingface.co (model).
# Needs once, with sudo:  sudo apt install cmake build-essential
#                         plus a CUDA toolkit that provides nvcc.
#
# Usage: bash scripts/setup_llama_cpp.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HOME/opt/llama.cpp}"
MODEL_REPO="Qwen/Qwen2.5-0.5B-Instruct-GGUF"
MODEL_FILE="qwen2.5-0.5b-instruct-q4_k_m.gguf"

command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit first"; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found: sudo apt install cmake build-essential"; exit 1; }

if [ ! -d "$LLAMA_DIR" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"

mkdir -p "$ROOT/models"
uvx --from huggingface_hub hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$ROOT/models"

echo "Built: $LLAMA_DIR/build/bin/llama-server"
echo "Model: $ROOT/models/$MODEL_FILE"
