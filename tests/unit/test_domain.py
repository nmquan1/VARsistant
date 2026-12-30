import subprocess
import sys
from collections.abc import AsyncIterator, Sequence

import numpy as np
import pytest

from varsistant.domain import ASR, LLM, TTS, AudioChunk, Message


class FakeASR:
    def transcribe(self, audio: AudioChunk) -> str:
        return "hello"


class FakeLLM:
    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        for piece in ("Hi", " there"):
            yield piece


class FakeTTS:
    def synthesize(self, text: str) -> AudioChunk:
        return AudioChunk(np.zeros(24_000, dtype=np.float32), 24_000)


def test_audio_chunk_duration():
    chunk = AudioChunk(np.zeros(8_000, dtype=np.float32), 16_000)
    assert chunk.duration_s == 0.5


@pytest.mark.asyncio
async def test_fakes_fit_the_contracts():
    asr: ASR = FakeASR()
    llm: LLM = FakeLLM()
    tts: TTS = FakeTTS()

    text = asr.transcribe(AudioChunk(np.zeros(16_000, dtype=np.float32), 16_000))
    reply = "".join([p async for p in llm.stream([Message("user", text)])])
    audio = tts.synthesize(reply)

    assert (text, reply, audio.sample_rate) == ("hello", "Hi there", 24_000)


def test_domain_imports_no_heavy_libraries():
    # Fresh interpreter so modules loaded by other tests do not leak in.
    code = (
        "import sys, varsistant.domain; "
        "heavy = ('torch', 'onnxruntime', 'onnx_asr', 'openai', 'httpx'); "
        "print(','.join(m for m in heavy if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
