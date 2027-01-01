# VARsistant

An offline, push-to-talk voice assistant that runs fully on a laptop GPU, built to
**measure and budget latency** across every stage of a speech → LLM → speech pipeline.

> Status: early development. You can speak and hear the reply. The reply is spoken only after
> it is complete; the streaming pipeline is not built yet — see [Roadmap](#roadmap).

## How it works

Hold the button, speak, release. The audio is transcribed, answered by a local LLM,
and spoken back sentence by sentence, so the first audio starts before the LLM has
finished writing.

```
mic ─► ASR ─► LLM (token stream) ─► sentence splitter ─► TTS (per sentence) ─► speaker
```

- **Push-to-talk**: releasing the button marks the end of speech, so no VAD is needed.
- **Barge-in**: pressing the button while the assistant is talking cancels the LLM
  stream, drops queued TTS and flushes the player.
- **Every stage is timed**, and the UI shows a per-stage latency waterfall.

![VARsistant architecture](diagram/techstack.png)

Diagrams (open with [Excalidraw](https://excalidraw.com) or the VS Code Excalidraw extension):

- [`diagram/techstack.excalidraw`](diagram/techstack.excalidraw) — components and tech stack
- [`diagram/dataflow.excalidraw`](diagram/dataflow.excalidraw) — how the data changes from voice in to voice out

## Run it

Press Enter, speak English, press Enter again, and listen to the reply.

```bash
uv run varsistant               # speak and hear the reply
uv run varsistant --no-voice    # only read the reply
uv run varsistant --asr-only    # only see your words
```

It starts and stops llama-server by itself. It needs the llama.cpp server (on Linux,
`scripts/setup_llama_cpp.sh` builds it) and three models:

```bash
uv run python bench/download_asr.py    # Parakeet
uv run python bench/download_llm.py    # Qwen3.5-2B
uv run python bench/download_tts.py    # Kokoro
```

The paths of the server and the LLM are at the top of `src/varsistant/llama_server.py`. Use
`--llm-model FILE` to try another LLM.

## Decisions

| Area | Choice | Why |
|---|---|---|
| Language | English only | Best model coverage for small local models |
| Input mode | Push-to-talk | Explicit end of speech, no echo cancellation needed |
| ASR | [`nvidia/parakeet-tdt-0.6b-v2`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | English, punctuation + capitalization + word timestamps, 16 kHz mono input |
| LLM | Qwen3.5-2B, Q4 GGUF, served by [llama.cpp](https://github.com/ggml-org/llama.cpp) (native, no Docker) | Streams tokens over an OpenAI-compatible API |
| TTS | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) | 82M params, 24 kHz output. Runs on the GPU: on this CPU, medium and long sentences took over a second (`tts_cpu.json`). `--tts-device cpu` frees the GPU |
| Barge-in | Button press = interrupt | Simplest; mic is only open while the button is held |
| Backend | Python, FastAPI WebSocket, asyncio | One process hosts ASR, TTS and the pipeline |
| Frontend | Plain HTML first, React + Vite + TypeScript later | Browser is needed for the mic and the waterfall |
| Observability | Per-request timing JSON | OpenTelemetry / Jaeger deferred until after the MVP |

The alternatives and the reasons are in [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md).

## Latency budget

Target: **time to first audio < 1.5 s**, measured from button release to the first
sample played. The limit of each stage, and the measurements behind it, are in
[bench/README.md](bench/README.md#spike-results-and-latency-budget).

## Hardware

Developed on a laptop with an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM).
ASR, LLM and TTS have to fit together in that budget.

## Results

Every number here comes from a file in `bench/results/`. The full pipelines do not exist yet,
so this table is empty. Single-stage results are already there: `llm.json` (LLM), `asr.json`
and `asr_cpu.json` (speech recognition), `tts.json` and `tts_cpu.json` (text-to-speech).
All three models together, with five different LLMs: [report](experiments/llm-choice/README.md).

| Metric | Simple pipeline | Streaming pipeline | Result file |
|---|---|---|---|
| Time to first audio, p50 / p95 | | | |
| Peak GPU memory | | | |
| Word error rate, 50 clips | | | |
| Stop time after an interruption, p50 / p95 | n/a | | |

## Roadmap

Each milestone links to its issues on GitHub; every issue has its own deadline and
acceptance test.

| Milestone | Due | Done when |
|---|---|---|
| M0 README and decisions | done | README and diagrams are on `main` |
| M1 Environment | done | `uv` project, CUDA-enabled torch, native llama.cpp build |
| [M2 Model spikes](https://github.com/nmquan1/VARsistant/milestone/1) | 2 Jan 2027 | Each model runs alone, then all three fit in 6 GB; numbers saved in `bench/results/` |
| [M3 Simple pipeline](https://github.com/nmquan1/VARsistant/milestone/2) | 5 Jan 2027 | One command: wav in → wav out, with a timing per step, also with Wi-Fi off |
| [M4 Streaming](https://github.com/nmquan1/VARsistant/milestone/3) | 9 Jan 2027 | The first audio always starts before the LLM finishes |
| [M5 Benchmark](https://github.com/nmquan1/VARsistant/milestone/4) | 13 Jan 2027 | One command measures both pipelines on 50 clips |
| [M6 Web demo and interruption](https://github.com/nmquan1/VARsistant/milestone/5) | 16 Jan 2027 | Hold-to-talk works in the browser; interrupting leaves nothing stuck |
| [M7 Proof](https://github.com/nmquan1/VARsistant/milestone/6) | 19 Jan 2027 | Results table filled in, fresh clone works, tag `v0.1-proof` |
| [M8 Two machines](https://github.com/nmquan1/VARsistant/milestone/7) | 22 Feb 2027 | LLM on a second machine compared with everything on the laptop |
| [M9 Paper experiments](https://github.com/nmquan1/VARsistant/milestone/8) | 1 Mar 2027 | Single-machine settings compared; results frozen in tag `v0.2-paper` |
| [M10 Paper](https://github.com/nmquan1/VARsistant/milestone/9) | 1 Apr 2027 | 4-page paper submitted to ISCA SSW 2027 |
| [M11 Vietnamese](https://github.com/nmquan1/VARsistant/milestone/10) | 31 May 2027 | One full Vietnamese conversation on the 6 GB GPU |

## Layout

Folders marked "later" do not exist yet.

```
src/varsistant/main.py     starts the app: `uv run varsistant`
src/varsistant/domain/     interfaces and data types (no model libraries)
src/varsistant/adapters/   Parakeet, llama.cpp and Kokoro adapters
src/varsistant/pipeline/   simple and streaming pipelines
src/varsistant/web/        FastAPI WebSocket app (later)
web/                       the HTML page (later)
bench/                     scripts, clip list, results/*.json, hardware.md
experiments/               reports that compare options, one folder per question
scripts/                   setup and server scripts
tests/unit                 tests without a GPU
tests/gpu                  tests with a GPU (later)
diagram/                   diagrams
models/                    downloaded model files (not in git)
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Model licenses

- Parakeet TDT 0.6B v2: CC-BY-4.0 (attribution required).
- Qwen3.5-2B: Apache-2.0.
- Kokoro-82M: Apache-2.0. Its package uses phonemizer and espeak-ng, which are GPL-3.0.

The project's own license is not chosen yet.
