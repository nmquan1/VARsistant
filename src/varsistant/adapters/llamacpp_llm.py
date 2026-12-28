"""LLM adapter: streams replies from a local llama-server through the OpenAI SDK."""

from collections.abc import AsyncIterator, Sequence

from openai import AsyncOpenAI

from varsistant.domain.types import Message


class LlamaCppLLM:
    def __init__(
        self, base_url: str, model: str, *, api_key: str = "local", cache_prompt: bool = True
    ) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self._model = model
        self._cache_prompt = cache_prompt

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            stream=True,
            extra_body={"cache_prompt": self._cache_prompt},
        )
        try:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            await stream.close()
