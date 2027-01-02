#!/usr/bin/env bash
# Linux only: build llama.cpp natively with CUDA.
# Get the model with: uv run python bench/download_llm.py
#
# Network: github.com (clone).
# Needs once, with sudo:  sudo apt install cmake build-essential
#                         plus a CUDA toolkit that provides nvcc.
#
# Usage: bash scripts/setup_llama_cpp.sh
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/opt/llama.cpp}"
LLAMA_TAG="${LLAMA_TAG:-b13368}"  # the version behind all results so far

command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit first"; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found: sudo apt install cmake build-essential"; exit 1; }

if [ ! -d "$LLAMA_DIR" ]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"

echo "Built: $LLAMA_DIR/build/bin/llama-server"
