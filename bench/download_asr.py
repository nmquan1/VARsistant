"""Download what asr_spike.py needs: the Parakeet files and 10 LibriSpeech clips.

Files that are already there are kept. Every clip is checked against bench/clips/asr.json.

Usage: python bench/download_asr.py
"""

import hashlib
import json
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "bench" / "clips"
MODEL_DIR = ROOT / "models" / "parakeet-v2"
MODEL_REPO = "istupakov/parakeet-tdt-0.6b-v2-onnx"
MODEL_REVISION = "13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45"
MODEL_FILES = ["*.fp16.onnx", "nemo128.onnx", "config.json", "vocab.txt"]
ROWS = "https://datasets-server.huggingface.co/rows"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read()


def download_clips() -> None:
    listing = json.loads((CLIPS / "asr.json").read_text(encoding="utf-8"))
    source = f"dataset={listing['dataset']}&config={listing['config']}&split={listing['split']}"
    for clip in listing["clips"]:
        path = CLIPS / f"{clip['id']}.flac"
        if path.exists():
            continue
        page = json.loads(fetch(f"{ROWS}?{source}&offset={clip['row']}&length=1"))
        data = fetch(page["rows"][0]["row"]["audio"][0]["src"])
        if hashlib.sha256(data).hexdigest() != clip["sha256"]:
            raise RuntimeError(f"{clip['id']}: the downloaded clip is not the expected one")
        path.write_bytes(data)


if __name__ == "__main__":
    snapshot_download(
        MODEL_REPO, revision=MODEL_REVISION, local_dir=MODEL_DIR, allow_patterns=MODEL_FILES
    )
    download_clips()
    print(f"Ready: {MODEL_DIR} and {CLIPS}")
