"""Chat contract. llama-server implements it in adapters/."""

from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from varsistant.domain.types import Message


class LLM(Protocol):
    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        """Yield the reply piece by piece, as soon as each token is generated."""
        ...
