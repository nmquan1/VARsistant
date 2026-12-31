"""The llama-server command. No server and no model files needed."""

import socket
from pathlib import Path

import pytest

from varsistant import llama_server


def test_command_listens_on_this_computer_only(tmp_path: Path) -> None:
    server, model = tmp_path / "llama-server", tmp_path / "model.gguf"
    server.touch()
    model.touch()
    line = llama_server.command(server, model, port=1234, extra=["--temp", "0"])
    assert line[:3] == [str(server), "--model", str(model)]
    assert line[line.index("--host") + 1] == "127.0.0.1"
    assert line[line.index("--port") + 1] == "1234"
    assert line[-2:] == ["--temp", "0"]


def test_command_names_the_missing_file(tmp_path: Path) -> None:
    server = tmp_path / "llama-server"
    server.touch()
    with pytest.raises(FileNotFoundError, match=r"missing\.gguf"):
        llama_server.command(server, tmp_path / "missing.gguf")


def test_free_port_skips_a_used_port() -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = llama_server.free_port()
        assert port != other.getsockname()[1]
        with socket.socket() as server:
            server.bind(("127.0.0.1", port))
