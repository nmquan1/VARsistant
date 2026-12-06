"""Text-to-speech contract. Kokoro implements it in adapters/."""

from typing import Protocol

from varsistant.domain.types import AudioChunk


class TTS(Protocol):
    def synthesize(self, text: str) -> AudioChunk:
        """Turn one sentence into audio (Kokoro outputs 24 kHz)."""
        ...
