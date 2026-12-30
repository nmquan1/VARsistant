"""KokoroTTS with a fake model. No GPU and no model files needed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from varsistant.adapters import kokoro_tts
from varsistant.adapters.kokoro_tts import KokoroTTS


class FakeModel:
    def __init__(self, **paths: str) -> None:
        self.device = None

    def to(self, device: str) -> "FakeModel":
        self.device = device
        return self

    def eval(self) -> "FakeModel":
        return self


class FakePipeline:
    last: "FakePipeline"

    def __init__(self, lang_code: str, *, repo_id: str, model: FakeModel) -> None:
        self.lang_code, self.model, self.calls = lang_code, model, []
        FakePipeline.last = self

    def __call__(self, text: str, *, voice: str):
        self.calls.append((text, voice))
        yield SimpleNamespace(audio=torch.ones(3))
        yield SimpleNamespace(audio=None)
        yield SimpleNamespace(audio=torch.zeros(2))


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(kokoro_tts, "KModel", FakeModel)
    monkeypatch.setattr(kokoro_tts, "KPipeline", FakePipeline)


def test_parts_are_joined_into_one_24_khz_chunk():
    audio = KokoroTTS("models/x", device="cpu").synthesize("Hello.")
    assert audio.samples.tolist() == [1, 1, 1, 0, 0]
    assert (audio.samples.dtype, audio.sample_rate) == (np.float32, 24_000)


def test_text_without_words_does_not_reach_the_model():
    tts = KokoroTTS("models/x", device="cpu")
    assert len(tts.synthesize(" ... ").samples) == 0
    assert FakePipeline.last.calls == []


def test_voice_comes_from_the_model_folder_and_sets_the_accent():
    KokoroTTS("models/x", device="cpu", voice="bf_emma").synthesize("Hello.")
    assert FakePipeline.last.lang_code == "b"
    assert FakePipeline.last.calls[0][1].endswith("bf_emma.pt")


def test_missing_gpu_is_an_error_and_not_a_slow_cpu_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"):
        KokoroTTS("models/x")
