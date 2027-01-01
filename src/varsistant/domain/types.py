"""Plain data types shared by every stage of the pipeline."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """One chat turn sent to the LLM."""

    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Mono float32 samples in [-1, 1] plus their sample rate."""

    samples: npt.NDArray[np.float32]
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True, slots=True)
class Timing:
    """How long each stage of one turn took. None means that the stage did not run."""

    asr_ms: float
    llm_first_piece_ms: float | None
    llm_ms: float | None
    tts_ms: float | None
    total_ms: float


@dataclass(frozen=True, slots=True)
class Turn:
    """One question and its reply."""

    heard: str
    reply: str
    voice: AudioChunk | None
    timing: Timing
