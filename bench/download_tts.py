"""Download the Kokoro model and one voice (about 330 MB). Files already there are kept.

Usage: python bench/download_tts.py
"""

from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "kokoro"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
FILES = ["config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"]

if __name__ == "__main__":
    snapshot_download(
        "hexgrad/Kokoro-82M", revision=REVISION, local_dir=MODEL_DIR, allow_patterns=FILES
    )
    print(f"Ready: {MODEL_DIR}")
