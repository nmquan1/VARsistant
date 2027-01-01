"""OfflinePipeline with fake models. No GPU and no model files needed."""

import asyncio
import time
from collections.abc import AsyncIterator, Sequence

import numpy as np
import pytest

from varsistant.domain import AudioChunk, Message, Turn
from varsistant.pipeline.offline import OfflinePipeline

QUESTION = AudioChunk(np.zeros(16_000, dtype=np.float32), 16_000)
STAGE_S = 0.05


class FakeModels:
    """Plays all three stages, and writes down when each one starts and ends."""

    def __init__(self, heard: str = "Hello", pieces: Sequence[str] = ("Hi", " there")) -> None:
        self.heard, self.pieces = heard, pieces
        self.events: list[str] = []
        self.messages: list[Message] = []

    def transcribe(self, audio: AudioChunk) -> str:
        self.events.append("asr starts")
        time.sleep(STAGE_S)
        self.events.append("asr ends")
        return self.heard

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        self.events.append("llm starts")
        self.messages = list(messages)
        for piece in self.pieces:
            await asyncio.sleep(STAGE_S / 2)
            yield piece
        self.events.append("llm ends")

    def synthesize(self, text: str) -> AudioChunk:
        self.events.append("tts starts")
        time.sleep(STAGE_S)
        self.events.append("tts ends")
        return AudioChunk(np.zeros(len(text), dtype=np.float32), 24_000)


def ask(models: FakeModels, history: Sequence[Message] = (), **callbacks) -> Turn:
    pipeline = OfflinePipeline(models, models, models, system="Be short.")
    return asyncio.run(pipeline.run(QUESTION, history, **callbacks))


def test_one_call_returns_the_voice_and_the_time_of_each_stage():
    turn = ask(FakeModels())
    assert (turn.heard, turn.reply) == ("Hello", "Hi there")
    assert turn.voice is not None
    assert len(turn.voice.samples) == len("Hi there")

    timing = turn.timing
    assert timing.llm_first_piece_ms is not None
    assert timing.llm_ms is not None
    assert timing.tts_ms is not None
    assert 0 < timing.llm_first_piece_ms < timing.llm_ms
    stages = timing.asr_ms + timing.llm_ms + timing.tts_ms
    assert timing.total_ms == pytest.approx(stages, abs=10)


def test_each_stage_waits_for_the_one_before_it():
    models = FakeModels()
    ask(models)
    assert models.events == [
        *("asr starts", "asr ends"),
        *("llm starts", "llm ends"),
        *("tts starts", "tts ends"),
    ]


def test_the_llm_gets_the_system_prompt_the_history_and_the_question():
    models = FakeModels()
    history = [Message("user", "One?"), Message("assistant", "Two.")]
    ask(models, history)
    assert models.messages == [Message("system", "Be short."), *history, Message("user", "Hello")]


def test_text_is_reported_as_soon_as_it_exists():
    models = FakeModels()
    ask(
        models,
        on_heard=lambda text: models.events.append(f"heard {text}"),
        on_piece=lambda piece: models.events.append(f"piece {piece}"),
    )
    assert models.events.index("heard Hello") < models.events.index("llm starts")
    assert models.events.index("piece Hi") < models.events.index("llm ends")


def test_silence_stops_after_the_asr():
    models = FakeModels(heard="")
    turn = ask(models)
    assert models.events == ["asr starts", "asr ends"]
    assert turn.voice is None
    assert turn.timing.llm_ms is None
    assert turn.timing.tts_ms is None


def test_an_empty_reply_is_not_spoken():
    models = FakeModels(pieces=())
    assert ask(models).voice is None
    assert "tts starts" not in models.events


def test_the_event_loop_keeps_running_during_asr_and_tts():
    models = FakeModels(pieces=("Hi",))

    async def count_ticks() -> None:
        while True:
            models.events.append("tick")
            await asyncio.sleep(0.005)

    async def both() -> None:
        ticks = asyncio.create_task(count_ticks())
        await OfflinePipeline(models, models, models, system="").run(QUESTION)
        ticks.cancel()

    asyncio.run(both())
    for stage in ("asr", "tts"):
        start, end = models.events.index(f"{stage} starts"), models.events.index(f"{stage} ends")
        assert "tick" in models.events[start:end]
