"""The offline pipeline: speech to text, text to reply, reply to speech, one after the other.

Offline means that each stage gets its complete input before it starts, unlike streaming.
It is the baseline that the streaming pipeline is compared with.
"""

import asyncio
import time
from collections.abc import Callable, Sequence

from varsistant.domain import ASR, LLM, TTS, AudioChunk, Message, Timing, Turn


def ignore(text: str) -> None:
    pass


class OfflinePipeline:
    """Without an LLM it only writes down the speech. Without a TTS the reply stays text."""

    def __init__(self, asr: ASR, llm: LLM | None, tts: TTS | None, *, system: str) -> None:
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.system = Message("system", system)

    async def run(
        self,
        audio: AudioChunk,
        history: Sequence[Message] = (),
        *,
        on_heard: Callable[[str], None] = ignore,
        on_piece: Callable[[str], None] = ignore,
    ) -> Turn:
        """Answer one question. `history` holds the earlier messages of the conversation.

        `on_heard` gets the text of the question, `on_piece` each piece of the reply, both
        as soon as they exist.
        """
        reply, voice = "", None
        first_piece_ms = llm_ms = tts_ms = None

        # ASR and TTS compute inside this process, so they run in a worker thread. The LLM is
        # another process: waiting for it does not block the event loop.
        start = time.perf_counter()
        heard = await asyncio.to_thread(self.asr.transcribe, audio)
        asr_ms = ms_since(start)
        on_heard(heard)

        if heard and self.llm is not None:
            llm_start = time.perf_counter()
            async for piece in self.llm.stream([self.system, *history, Message("user", heard)]):
                if first_piece_ms is None:
                    first_piece_ms = ms_since(llm_start)
                reply += piece
                on_piece(piece)
            llm_ms = ms_since(llm_start)

        if reply.strip() and self.tts is not None:
            tts_start = time.perf_counter()
            voice = await asyncio.to_thread(self.tts.synthesize, reply)
            tts_ms = ms_since(tts_start)

        timing = Timing(asr_ms, first_piece_ms, llm_ms, tts_ms, total_ms=ms_since(start))
        return Turn(heard, reply, voice, timing)


def ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000
