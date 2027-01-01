"""The talk loop with a fake microphone, speaker and models."""

from collections.abc import AsyncIterator, Sequence

import numpy as np
import pytest

from varsistant.domain import AudioChunk, Message
from varsistant.main import HISTORY, SYSTEM, talk
from varsistant.pipeline.offline import OfflinePipeline


class FakeASR:
    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)

    def transcribe(self, audio: AudioChunk) -> str:
        return self.texts.pop(0)


class FakeLLM:
    def __init__(self) -> None:
        self.requests: list[list[Message]] = []

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        self.requests.append(list(messages))
        for piece in ("Hi", " there"):
            yield piece


class FakeTTS:
    def synthesize(self, text: str) -> AudioChunk:
        return AudioChunk(np.full(len(text), 0.5, dtype=np.float32), 24_000)


def no_sound(audio: AudioChunk) -> None:
    raise AssertionError("nothing should be played")


def record() -> AudioChunk:
    return AudioChunk(np.zeros(16_000, dtype=np.float32), 16_000)


@pytest.fixture
def press(monkeypatch):
    """Press Enter `times` times, then q."""

    def prepare(times: int) -> None:
        keys = iter([""] * times + ["q"])
        monkeypatch.setattr("builtins.input", lambda _="": next(keys))

    return prepare


def test_speech_goes_to_the_llm_and_the_reply_is_remembered(press, capsys):
    press(2)
    llm = FakeLLM()
    talk(OfflinePipeline(FakeASR("Hello", "And now?"), llm, None, system=SYSTEM), record, no_sound)

    assert [m.content for m in llm.requests[1][1:]] == ["Hello", "Hi there", "And now?"]
    printed = capsys.readouterr().out
    assert "You: Hello" in printed
    assert "Bot: Hi there" in printed


def test_the_whole_reply_is_spoken(press):
    press(1)
    played: list[AudioChunk] = []
    talk(
        OfflinePipeline(FakeASR("Hello"), FakeLLM(), FakeTTS(), system=SYSTEM),
        record,
        played.append,
    )
    assert [len(audio.samples) for audio in played] == [len("Hi there")]


def test_silence_is_not_sent_to_the_llm(press):
    press(1)
    llm = FakeLLM()
    talk(OfflinePipeline(FakeASR(""), llm, None, system=SYSTEM), record, no_sound)
    assert llm.requests == []


def test_old_messages_are_dropped(press):
    press(12)
    llm = FakeLLM()
    talk(OfflinePipeline(FakeASR(*["again"] * 12), llm, None, system=SYSTEM), record, no_sound)
    assert len(llm.requests[-1]) == 1 + HISTORY + 1  # system, earlier messages, question
    assert llm.requests[-1][1].role == "user"


def test_asr_only_works_without_an_llm(press, capsys):
    press(1)
    talk(OfflinePipeline(FakeASR("Hello"), None, None, system=SYSTEM), record, no_sound)
    assert "Bot:" not in capsys.readouterr().out
