"""ASR adapter: runs Parakeet through onnx-asr and ONNX Runtime."""

from pathlib import Path
from typing import Literal

import numpy as np
import onnx_asr
import onnxruntime as ort

from varsistant.domain.types import AudioChunk

MODEL = "nemo-parakeet-tdt-0.6b-v2"
MIN_DURATION_S = 0.3  # shorter than a word: the button was pressed by accident


class ParakeetASR:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: Literal["cuda", "cpu"] = "cuda",
        quantization: str | None = "fp16",
    ) -> None:
        self._model = onnx_asr.load_model(
            MODEL, path=model_dir, quantization=quantization, providers=_providers(device)
        )

    def transcribe(self, audio: AudioChunk) -> str:
        """Blocks until the text is ready, so call it from a worker thread in async code."""
        if audio.duration_s < MIN_DURATION_S:
            return ""
        samples = np.ascontiguousarray(audio.samples, dtype=np.float32)
        return self._model.recognize(samples, sample_rate=audio.sample_rate).strip()


def _providers(device: str) -> list:
    if device == "cpu":
        return ["CPUExecutionProvider"]
    # Without this check a missing GPU package means a silent, slow run on the CPU.
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime has no CUDA support here: install onnxruntime-gpu")
    ort.preload_dlls()  # use the CUDA and cuDNN files that come with torch
    # Grow GPU memory by what is needed, not in powers of two.
    cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
    return [cuda, "CPUExecutionProvider"]
