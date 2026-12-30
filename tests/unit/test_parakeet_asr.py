"""ParakeetASR with a fake model. No GPU and no model files needed."""

import numpy as np
import pytest

from varsistant.adapters import parakeet_asr
from varsistant.adapters.parakeet_asr import ParakeetASR
from varsistant.domain import AudioChunk


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []

    def recognize(self, samples: np.ndarray, *, sample_rate: int) -> str:
        self.calls.append((samples, sample_rate))
        return " Hello there. "


@pytest.fixture
def loaded(monkeypatch):
    model, options = FakeModel(), {}

    def load_model(name, **kwargs):
        options.update(kwargs, name=name)
        return model

    monkeypatch.setattr(parakeet_asr.onnx_asr, "load_model", load_model)
    return model, options


def audio(seconds: float, rate: int = 16_000) -> AudioChunk:
    return AudioChunk(np.zeros(int(seconds * rate), dtype=np.float32), rate)


def test_returns_clean_text_and_passes_the_sample_rate(loaded):
    model, _ = loaded
    assert ParakeetASR("models/x", device="cpu").transcribe(audio(1, 48_000)) == "Hello there."
    samples, rate = model.calls[0]
    assert (samples.dtype, len(samples), rate) == (np.float32, 48_000, 48_000)


def test_accidental_press_does_not_reach_the_model(loaded):
    model, _ = loaded
    assert ParakeetASR("models/x", device="cpu").transcribe(audio(0.1)) == ""
    assert model.calls == []


def test_cpu_is_used_only_when_asked_for(loaded):
    _, options = loaded
    ParakeetASR("models/x", device="cpu")
    assert options["providers"] == ["CPUExecutionProvider"]


def test_missing_cuda_is_an_error_and_not_a_slow_cpu_run(loaded, monkeypatch):
    monkeypatch.setattr(
        parakeet_asr.ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        ParakeetASR("models/x")
