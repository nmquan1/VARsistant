"""The talk loop with a fake microphone, ASR and LLM."""

from collections.abc import AsyncIterator, Sequence

import numpy as np
import pytest

from varsistant import llama_server
from varsistant.domain import AudioChunk, Message
from varsistant.main import HISTORY, talk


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
    talk(FakeASR("Hello", "And now?"), llm, record)

    assert [m.content for m in llm.requests[1][1:]] == ["Hello", "Hi there", "And now?"]
    printed = capsys.readouterr().out
    assert "You: Hello" in printed
    assert "Bot: Hi there" in printed


def test_silence_is_not_sent_to_the_llm(press):
    press(1)
    llm = FakeLLM()
    talk(FakeASR(""), llm, record)
    assert llm.requests == []


def test_old_messages_are_dropped(press):
    press(12)
    llm = FakeLLM()
    talk(FakeASR(*["again"] * 12), llm, record)
    assert len(llm.requests[-1]) == 1 + HISTORY
    assert llm.requests[-1][1].role == "user"


def test_asr_only_works_without_an_llm(press, capsys):
    press(1)
    talk(FakeASR("Hello"), None, record)
    assert "Bot:" not in capsys.readouterr().out


def test_llama_server_listens_on_this_computer_only(tmp_path):
    file = tmp_path / "x"
    file.touch()
    line = llama_server.command(file, file)
    assert line[line.index("--host") + 1] == "127.0.0.1"
