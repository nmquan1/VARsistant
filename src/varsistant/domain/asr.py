"""Speech-to-text contract. Parakeet implements it in adapters/."""

from typing import Protocol

from varsistant.domain.types import AudioChunk


class ASR(Protocol):
    def transcribe(self, audio: AudioChunk) -> str:
        """Return the text spoken in `audio` (16 kHz mono expected)."""
        ...
