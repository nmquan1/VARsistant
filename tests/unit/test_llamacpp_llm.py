"""LlamaCppLLM against a fake llama-server. No GPU and no internet needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest

from varsistant.adapters.llamacpp_llm import LlamaCppLLM
from varsistant.domain import Message

HELLO = [Message("system", "Be brief."), Message("user", "Hello")]


def chunk(content: str | None = None, *, choices: bool = True) -> bytes:
    delta = {"role": "assistant"} if content is None else {"content": content}
    body = {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}] if choices else [],
    }
    return f"data: {json.dumps(body)}\n\n".encode()


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.mode = "normal"
        self.requests: list[tuple[str, dict]] = []
        self.release = threading.Event()  # lets the "paused" reply continue
        self.disconnected = threading.Event()  # set when the client hangs up

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def log_message(self, *args) -> None:
        pass

    def send(self, data: bytes) -> None:
        self.wfile.write(data)
        self.wfile.flush()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))

        if self.server.mode == "error":
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        if self.server.mode == "endless":
            try:
                while not self.server.release.wait(0.01):
                    self.send(chunk("more "))
            except OSError:
                self.server.disconnected.set()
            return

        self.send(chunk(None))  # role only, no text
        self.send(chunk(""))
        self.send(chunk("Hi"))
        if self.server.mode == "paused":
            self.server.release.wait(10)
        self.send(chunk(" there"))
        self.send(chunk(choices=False))  # usage or timings chunk: choices is empty
        self.send(b"data: [DONE]\n\n")


@pytest.fixture
def server():
    fake = FakeServer()
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    yield fake
    fake.release.set()
    fake.shutdown()
    fake.server_close()


@pytest.mark.asyncio
async def test_yields_only_non_empty_text_in_order(server):
    llm = LlamaCppLLM(server.base_url, "fake")
    assert [piece async for piece in llm.stream(HELLO)] == ["Hi", " there"]


@pytest.mark.asyncio
async def test_sends_the_chat_to_our_server(server):
    llm = LlamaCppLLM(server.base_url, "fake", cache_prompt=False)
    _ = [piece async for piece in llm.stream(HELLO)]

    path, body = server.requests[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "fake"
    assert body["stream"] is True
    assert body["cache_prompt"] is False
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
    ]


@pytest.mark.asyncio
async def test_first_piece_arrives_before_the_reply_is_finished(server):
    server.mode = "paused"
    pieces = LlamaCppLLM(server.base_url, "fake").stream(HELLO)

    assert await anext(pieces) == "Hi"
    assert not server.release.is_set()  # the server is still in the middle of its reply

    server.release.set()
    assert [piece async for piece in pieces] == [" there"]


@pytest.mark.asyncio
async def test_stopping_early_closes_the_connection(server):
    server.mode = "endless"
    pieces = LlamaCppLLM(server.base_url, "fake").stream(HELLO)

    await anext(pieces)
    await pieces.aclose()

    assert server.disconnected.wait(3), "the server is still generating"


@pytest.mark.asyncio
async def test_errors_are_raised_without_retrying(server):
    server.mode = "error"
    llm = LlamaCppLLM(server.base_url, "fake")

    with pytest.raises(openai.InternalServerError):
        _ = [piece async for piece in llm.stream(HELLO)]
    assert len(server.requests) == 1
