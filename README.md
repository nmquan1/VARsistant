# VARsistant

An offline, push-to-talk voice assistant that runs fully on a laptop GPU, built to
**measure and budget latency** across every stage of a speech → LLM → speech pipeline.

> Status: planning. Nothing runs yet — see [Roadmap](#roadmap).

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

- [`diagram/[M1]: Techstack.excalidraw`](<diagram/[M1]: Techstack.excalidraw>) — components and tech stack
- [`diagram/[M1]: TTS Dataflow.excalidraw`](<diagram/[M1]: TTS Dataflow.excalidraw>) — how the data changes from voice in to voice out

## Decisions

| Area | Choice | Why |
|---|---|---|
| Language | English only | Best model coverage for small local models |
| Input mode | Push-to-talk | Explicit end of speech, no echo cancellation needed |
| ASR | [`nvidia/parakeet-tdt-0.6b-v2`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | English, punctuation + capitalization + word timestamps, 16 kHz mono input |
| LLM | Small instruct model, Q4 GGUF, served by [llama.cpp](https://github.com/ggml-org/llama.cpp) (native, no Docker) | Streams tokens over an OpenAI-compatible API |
| TTS | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) | 82M params, 24 kHz output, can run on CPU to free the GPU |
| Barge-in | Button press = interrupt | Simplest; mic is only open while the button is held |
| Backend | Python, FastAPI WebSocket, asyncio | One process hosts ASR, TTS and the pipeline |
| Frontend | Plain HTML first, React + Vite + TypeScript later | Browser is needed for the mic and the waterfall |
| Observability | Per-request timing JSON | OpenTelemetry / Jaeger deferred until after the MVP |

## Latency budget (proposed)

Target: **time to first audio < 1.5 s**, measured from button release to the first
sample played. Per-stage budgets will be set from the numbers measured in milestone 2.

## Hardware

Developed on a laptop with an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM).
ASR, LLM and TTS have to fit together in that budget.

## Roadmap

| # | Milestone | Done when |
|---|---|---|
| 0 | README and decisions | This file |
| 1 | Environment | `uv` project, CUDA-enabled torch, GPU visible |
| 2 | Model spikes | Each model runs alone from a CLI script; RTF / TTFT / VRAM recorded in `bench/` |
| 3 | Offline pipeline | One command: wav in → wav out, with per-stage timings |
| 4 | Streaming | First audio plays before the LLM finishes |
| 5 | Minimal web | FastAPI WebSocket + one HTML page with push-to-talk |
| 6 | Barge-in | Interrupting mid-sentence leaves nothing stuck |
| 7 | Polish | React UI with latency waterfall, WER eval set |

## Planned layout

```
backend/    FastAPI app, pipeline, ASR/LLM/TTS adapters, tests
frontend/   push-to-talk UI and latency waterfall
bench/      latency, RTF and WER scripts plus recorded clips
scripts/    model download helpers
diagram/    diagrams
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Model licenses

- Parakeet TDT 0.6B v2: CC-BY-4.0 (attribution required).
- Kokoro-82M: Apache-2.0.

The project's own license is not chosen yet.
