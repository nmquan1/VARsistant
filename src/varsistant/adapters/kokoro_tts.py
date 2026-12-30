"""TTS adapter: runs Kokoro-82M with the official kokoro package and torch."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from kokoro import KModel, KPipeline

from varsistant.domain.types import AudioChunk

REPO = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24_000


class KokoroTTS:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: Literal["cuda", "cpu"] = "cuda",
        voice: str = "af_heart",
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("torch cannot use the GPU here: check the driver, or use the CPU")
        # Local paths for every file, so nothing is downloaded while the app runs.
        folder = Path(model_dir)
        model = KModel(
            repo_id=REPO, config=str(folder / "config.json"), model=str(folder / "kokoro-v1_0.pth")
        )
        # The first letter of a voice is its accent: a = American, b = British.
        self._pipeline = KPipeline(voice[0], repo_id=REPO, model=model.to(device).eval())
        self._voice = str(folder / "voices" / f"{voice}.pt")

    def synthesize(self, text: str) -> AudioChunk:
        """Blocks until all the audio is ready, so call it from a worker thread in async code."""
        if not any(char.isalnum() for char in text):  # "..." has nothing to say
            return AudioChunk(np.zeros(0, dtype=np.float32), SAMPLE_RATE)
        # Long text comes back in several parts.
        parts = [part.audio for part in self._pipeline(text, voice=self._voice)]
        samples = torch.cat([part for part in parts if part is not None])
        return AudioChunk(samples.cpu().numpy().astype(np.float32), SAMPLE_RATE)
