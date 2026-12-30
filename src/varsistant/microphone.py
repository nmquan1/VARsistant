"""Record from the default microphone. Nothing is written to disk."""

import numpy as np

from varsistant.domain import AudioChunk

SAMPLE_RATE = 16_000  # what Parakeet expects


def record_until_enter() -> AudioChunk:
    import sounddevice  # needs an audio system, so load it only when recording

    blocks: list[np.ndarray] = []

    def keep(block: np.ndarray, *_) -> None:
        blocks.append(block[:, 0].copy())

    with sounddevice.InputStream(SAMPLE_RATE, channels=1, dtype="float32", callback=keep):
        input("Listening... press Enter to stop ")
    samples = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
    return AudioChunk(samples, SAMPLE_RATE)
