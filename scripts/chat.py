"""Chat with the local LLM in the terminal, through the same adapter the pipeline uses.

Start llama-server first, then: python scripts/chat.py [--url URL]
Type "exit" to stop.
"""

import argparse
import asyncio

from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.domain import Message

SYSTEM = "You are a friendly assistant. Keep answers short."


async def chat(url: str) -> None:
    llm = LlamaCppLLM(url, "local")
    # The model remembers nothing between calls, so every turn sends the whole conversation.
    history = [Message("system", SYSTEM)]
    while (text := input("\nYou: ").strip()) != "exit":
        if not text:
            continue
        history.append(Message("user", text))
        print("Bot: ", end="", flush=True)
        reply = ""
        async for piece in llm.stream(history):
            print(piece, end="", flush=True)
            reply += piece
        history.append(Message("assistant", reply))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    asyncio.run(chat(parser.parse_args().url))
