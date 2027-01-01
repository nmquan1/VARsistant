# Technical decisions

What was chosen, what else was possible, and why. The newest decision is last. When a decision changes, keep
the old entry, mark it "replaced by", and add a new one.

Numbers come from the linked result files. Times are p50 / p95 on the laptop in
[hardware.md](bench/hardware.md): half of the requests are faster than p50, and 95% are faster
than p95. "Not tested" means that the choice rests on documentation or judgement only.

## Experiments

| Question | Compared | Answer | Used in |
|---|---|---|---|
| GPU or CPU for the ASR? | Parakeet on both | The GPU is 3.8 times faster at p50 | [5](#5-parakeet-through-onnx-asr-on-the-gpu) |
| GPU or CPU for the TTS? | Kokoro on both | The GPU is 9.3 times faster at p50 | [6](#6-kokoro-through-its-official-package-on-the-gpu) |
| Which engine for Kokoro? | torch and ONNX Runtime | torch is faster on the GPU | [6](#6-kokoro-through-its-official-package-on-the-gpu) |
| Do all three models fit in 6 GB? | 20 requests in a row | Yes, with little room left | [8](#8-qwen35-2b-as-the-default-llm) |
| Which LLM? | Five models | Qwen3.5-2B | [8](#8-qwen35-2b-as-the-default-llm) |
| Do rests between questions matter? | No rest and 5 s | Yes, replies are slower after a rest | [10](#10-how-speed-is-measured) |
| Does the separate pipeline cost time? | Before and after | No difference seen | [11](#11-an-offline-pipeline-before-the-streaming-one) |

## Overview

| # | Date | Decision | Status |
|---|---|---|---|
| [1](#1-english-only-and-push-to-talk) | Nov 2026 | English only, push-to-talk | active |
| [2](#2-one-adapter-per-model-behind-an-interface) | 6 Dec 2026 | One adapter per model, behind an interface | active |
| [3](#3-llamacpp-as-a-separate-server) | 6 Dec 2026 | llama.cpp as a separate native server | active |
| [4](#4-openai-sdk-to-talk-to-the-server) | 27 Dec 2026 | OpenAI SDK, retries off | active |
| [5](#5-parakeet-through-onnx-asr-on-the-gpu) | 30 Dec 2026 | Parakeet through onnx-asr, on the GPU | active |
| [6](#6-kokoro-through-its-official-package-on-the-gpu) | 30 Dec 2026 | Official Kokoro package, on the GPU | active |
| [7](#7-one-command-starts-everything) | 30 Dec 2026 | One command starts everything | active |
| [8](#8-qwen35-2b-as-the-default-llm) | 31 Dec 2026 | Qwen3.5-2B instead of Qwen2.5-0.5B | active, check again after [#15](https://github.com/nmquan1/VARsistant/issues/15) |
| [9](#9-llama-server-settings) | 31 Dec 2026 | Free port, one slot, thinking off | active |
| [10](#10-how-speed-is-measured) | 31 Dec 2026 | Budget from p95 with rests between questions | active |
| [11](#11-an-offline-pipeline-before-the-streaming-one) | 1 Jan 2027 | Offline pipeline first, ASR and TTS in a worker thread | active |

## 1. English only and push-to-talk

| Option | Good | Bad |
|---|---|---|
| **English, push-to-talk** | Small models cover English best; releasing the button marks the end of speech | The user has to press a key |
| Open microphone with speech detection | Hands-free | Has to guess when speech ends, and can hear its own voice |
| Several languages | More users | Fewer small models to choose from |

**Experiment:** none. Vietnamese comes later (M11).

## 2. One adapter per model, behind an interface

`domain/` describes what the app needs: `ASR.transcribe`, `LLM.stream` and `TTS.synthesize`. Each
file in `adapters/` connects one real model to one of them.

| Option | Good | Bad |
|---|---|---|
| **One adapter per model** | A model can change without changes to the pipeline; tests use fake models without a GPU | A few more files |
| Call the model libraries directly | Least code | Every model change touches the pipeline |
| One adapter for all three | One file | Three different inputs and outputs behind one name |

**Experiment:** none, but it paid off: five LLMs were compared without changing the adapter.

## 3. llama.cpp as a separate server

| Option | Good | Bad |
|---|---|---|
| **llama.cpp server, native** | Runs quantised (Q4 GGUF) models on a small GPU; streams over HTTP; can move to a second machine (M8) by changing one address | A second program to start and stop |
| llama.cpp in Docker | Same setup everywhere | One more layer between the app and the GPU |
| Load the LLM inside Python | No server | A crash stops the whole app; harder to move to another machine |

**Experiment:** speed of the server with Qwen2.5-0.5B: first token after 14 / 18 ms
([`llm.json`](bench/results/llm.json)). Other engines were not tested.

## 4. OpenAI SDK to talk to the server

llama-server speaks the same protocol as the OpenAI API. Nothing is sent to OpenAI.

| Option | Good | Bad |
|---|---|---|
| **OpenAI SDK** | Less code; handles the stream | One dependency; retries by default |
| Send HTTP requests by hand | No dependency | The stream has to be parsed in this repo |

- **Retries are off** (`max_retries=0`), because a hidden retry would be counted as model time.
- **The stream is always closed**, also when the caller stops early. Interruption ([#19](https://github.com/nmquan1/VARsistant/issues/19)) needs this.

**Experiment:** none. Tests with a fake server check both points.

## 5. Parakeet through onnx-asr, on the GPU

| Option | Good | Bad |
|---|---|---|
| **onnx-asr on the GPU** | Few packages; works on Windows; uses the CUDA files of torch | Needs 1979 MiB of GPU memory |
| onnx-asr on the CPU | Almost no GPU memory | 3.8 times slower at p50 |
| NVIDIA NeMo | The original; can also train | Model card lists only Linux; many more packages |

**Experiment:** the same 10 LibriSpeech clips on both devices.

| Device | Time per clip | GPU memory added | Result file |
|---|---|---|---|
| **GPU** | 129 / 147 ms | 1979 MiB | [`asr.json`](bench/results/asr.json) |
| CPU | 489 / 693 ms | 30 MiB | [`asr_cpu.json`](bench/results/asr_cpu.json) |

NeMo was not tested. The app stops with an error when ONNX Runtime cannot use the GPU, so it never
runs slowly on the CPU without a warning. `--asr-device cpu` frees the GPU memory.

## 6. Kokoro through its official package, on the GPU

| Option | Good | Bad |
|---|---|---|
| **Official package (torch), GPU** | Fastest | 948 MiB of GPU memory; needs torch |
| `kokoro-onnx` (ONNX Runtime), GPU | Same engine as the ASR | Slower, and uses more GPU memory |
| Either one on the CPU, the first plan ([#6](https://github.com/nmquan1/VARsistant/issues/6), [#9](https://github.com/nmquan1/VARsistant/issues/9)) | Almost no GPU memory | One long sentence can use the whole 1.5 s |

**Experiment 1:** the same 10 sentences on both devices, with the official package.

| Device | Time per sentence | Result file |
|---|---|---|
| **GPU** | 143 / 241 ms | [`tts.json`](bench/results/tts.json) |
| CPU | 1331 / 2360 ms | [`tts_cpu.json`](bench/results/tts_cpu.json) |

**Experiment 2:** the same sentences with both engines, three alternating runs each
([`tts_engines.json`](bench/results/tts_engines.json), made on 1 January 2027 after the choice).

| Engine | GPU | CPU | GPU memory added |
|---|---|---|---|
| **torch** | 167 / 259 ms | 1376 / 2540 ms | 847 to 1084 MiB |
| ONNX Runtime | 370 / 849 ms | 1207 / 2541 ms | 1281 to 1309 MiB |

On the GPU torch was faster for all 10 sentences, and the gap grows with their length. On the CPU
the engines are close. This holds for Kokoro on this laptop, not for the engines in general.

## 7. One command starts everything

| Option | Good | Bad |
|---|---|---|
| **`uv run varsistant`** | One way to start; the server always stops with the app | Models load at every start |
| A script for the server and one per stage | Each part can run alone | Several terminals; easy to leave the server running |

**Experiment:** none.

## 8. Qwen3.5-2B as the default LLM

**Experiment:** each LLM together with Parakeet and Kokoro on 20 spoken questions, without rests.
The time is for the complete reply.

| LLM | Parakeet on | Time | Peak of 6141 MiB | Why or why not |
|---|---|---|---|---|
| Qwen2.5-0.5B, the first default | GPU | 494 / 697 ms | 4908 | Fastest, but often wrong |
| **Qwen3.5-2B** | GPU | 605 / 1054 ms | 5406 | Slightly better answers, and everything fits on the GPU |
| LFM3-1.7B | GPU | 911 / 2138 ms | 5728 | Good answers, but writes `</think>` into some replies |
| Granite 4.2 3B | CPU | 871 / 1523 ms | 4749 | Good answers, but needs Parakeet on the CPU |
| Qwen3.5-4B | CPU | 1143 / 1478 ms | 5205 | Good answers, but too slow: with rests 9 of 20 replies took over 1.5 s |

- **Cost:** it still fails simple logic questions, and little GPU memory stays free. In one later
  run other programs held 1741 MiB, and 11 of 20 replies took longer than 1.5 s
  ([`vram_qwen3.5_2b_slow_run.json`](bench/results/vram_qwen3.5_2b_slow_run.json)).
- **Details and result files:** [LLM comparison](experiments/llm-choice/README.md).

## 9. llama-server settings

| Setting | Instead of | Why |
|---|---|---|
| A free port for each start | Always port 8080 | Another program can hold 8080, and then the app did not start |
| `--parallel 1` | More slots | One user, so no memory for more conversations |
| `--reasoning off` | Thinking first | Silent thinking would delay the first word |
| `--host 127.0.0.1` | Open to the network | Only this computer can reach the server |

**Experiment:** none. The port was changed after a real failure.

## 10. How speed is measured

| Choice | Instead of | Why |
|---|---|---|
| Each model alone, then all three together | Only one of them | Alone shows what a stage can do; together shows what the user waits for |
| Drop the first request | Count it | It includes one-time start-up work |
| p95 for the budget | The average | An average hides the slow replies |
| 5 s of rest before each question | No rest | The GPU lowers its clock when it rests, as in real use |

**Experiment:** the same 20 questions with and without rests.

| LLM | No rest | 5 s of rest |
|---|---|---|
| Qwen2.5-0.5B | 494 / 697 ms | 574 / 757 ms |
| Qwen3.5-2B | 605 / 1054 ms | 785 / 1151 ms |
| Qwen3.5-4B | 1143 / 1478 ms | 1418 / 1811 ms |

The time limit of each stage and its measurements are in
[bench/README.md](bench/README.md#spike-results-and-latency-budget).

## 11. An offline pipeline before the streaming one

Offline means that each stage gets its complete input before it starts.

| Option | Good | Bad |
|---|---|---|
| **Offline pipeline in its own module** | Baseline for streaming; the app, the benchmark and [#11](https://github.com/nmquan1/VARsistant/issues/11) share it, so they measure time in the same way | The voice starts only after the complete reply |
| Streaming directly | Can speak earlier | Nothing to compare it with |
| Keep the code in `main.py` | No change | Every other program copies it |

**ASR and TTS run in a worker thread** (`asyncio.to_thread`), because they compute inside the
Python process and would block everything else. This does not make them faster. The LLM runs in
another process, so waiting for it blocks nothing. A test checks that nothing is blocked.

**Experiment:** 20 questions with rests, before and after the change.

| Code | Time | Result file |
|---|---|---|
| Inside `main.py` | 747 / 1188 ms | [`offline_before.json`](bench/results/offline_before.json) |
| **Offline pipeline** | 752 / 1191 ms | [`offline.json`](bench/results/offline.json) |

## Not decided yet

| Question | Needed for |
|---|---|
| Split the reply at sentences or in smaller parts? 14 of 20 measured replies are one sentence, and those gain nothing from sentences | [#15](https://github.com/nmquan1/VARsistant/issues/15) |
| Is Qwen3.5-4B fast enough with streaming? | after [#15](https://github.com/nmquan1/VARsistant/issues/15) |
| What to do when other programs leave too little GPU memory? | before the demo |
| License of this repo | before the first release |
