"""Download the language model of the app (about 1.3 GB). Files already there are kept.

With --all, also get the smaller model that llm_spike.py measures (about 0.5 GB).

Usage: python bench/download_llm.py [--all]
"""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
APP_MODEL = {
    "repo_id": "unsloth/Qwen3.5-2B-GGUF",
    "filename": "Qwen3.5-2B-Q4_K_M.gguf",
    "revision": "f6d5376be1edb4d416d56da11e5397a961aca8ae",
}
SMALL_MODEL = {
    "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "revision": "9217f5db79a29953eb74d5343926648285ec7e67",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="also get the 0.5B model")
    args = parser.parse_args()
    for model in [APP_MODEL, SMALL_MODEL] if args.all else [APP_MODEL]:
        print(f"Ready: {hf_hub_download(**model, local_dir=MODEL_DIR)}")
