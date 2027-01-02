# Ubuntu handoff

State on 2 January 2027, for continuing this project on Ubuntu. Everything so far was built and
measured on Windows 11. **Nothing in this file was run on Ubuntu yet**, so each step has a check.

## Where the project is

| Item | State |
|---|---|
| M0, M1, M2 | done: environment, and every model measured alone and together |
| M3 | [#10](https://github.com/nmquan1/VARsistant/issues/10) offline pipeline is in [PR #41](https://github.com/nmquan1/VARsistant/pull/41), open |
| This branch | `docs/ubuntu-handoff`, on top of PR #41, so it contains all code so far |

`uv run varsistant` works on Windows: press Enter, speak, press Enter, hear the reply.
Baseline: 752 / 1191 ms (p50 / p95) to a complete spoken reply, peak 5616 of 6141 MiB
([`offline.json`](../bench/results/offline.json)).

**Next, in this order:**

1. Review and merge PR #41. Then point this PR at `main`.
2. Set up Ubuntu with the steps below.
3. [#11](https://github.com/nmquan1/VARsistant/issues/11): `uv run varsistant run in.wav out.wav`, with a timing JSON and a table.
4. [#8](https://github.com/nmquan1/VARsistant/issues/8): settings from `.env`. It removes the fixed server path below.
5. [#14](https://github.com/nmquan1/VARsistant/issues/14): the same run with Wi-Fi off.
6. M4: [#15](https://github.com/nmquan1/VARsistant/issues/15) streaming and [#12](https://github.com/nmquan1/VARsistant/issues/12) tests.

## Set up Ubuntu

### 1. NVIDIA driver

```bash
sudo ubuntu-drivers install
sudo reboot
nvidia-smi        # check: shows the GPU and a CUDA version of 13.0 or newer
```

The torch build in `uv.lock` uses CUDA 13.0. An older driver gives `torch.cuda.is_available() = False`.

### 2. Packages and uv

```bash
sudo apt install git curl libportaudio2
curl -LsSf https://astral.sh/uv/install.sh | sh
```

`libportaudio2` is for the microphone and speaker. On Windows it comes with the `sounddevice`
package; on Linux it does not, and recording fails without it.

### 3. The code

```bash
git clone https://github.com/nmquan1/VARsistant.git
cd VARsistant
git switch docs/ubuntu-handoff
uv sync
uv run python scripts/check_gpu.py    # check: torch.cuda.is_available() = True
uv run pytest                         # check: 32 passed
```

### 4. llama-server

All results used llama.cpp `b13368`. Use the same version, or the numbers cannot be compared.

**Prebuilt (no compiler needed).** The
[b13368 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) has a CUDA 13.5 build
for Ubuntu x64. The app looks for the server in `~/opt/llama.cpp/build/bin/`:

```bash
mkdir -p ~/opt/llama.cpp-b13368 ~/opt/llama.cpp/build/bin && cd ~/opt/llama.cpp-b13368
B=https://github.com/ggml-org/llama.cpp/releases/download/b13368
curl -fL $B/llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz | tar xz
curl -fL $B/cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz | tar xz
find . -name llama-server -o -name "libcudart*"    # where the files are
ln -s "$(realpath "$(find . -name llama-server | head -1)")" ~/opt/llama.cpp/build/bin/llama-server
~/opt/llama.cpp/build/bin/llama-server --list-devices    # check: shows CUDA0
```

If `CUDA0` is missing, the CUDA files are probably in another folder than `llama-server`. Move them
next to it, or set `LD_LIBRARY_PATH` to their folder.

**Or build it:** `bash scripts/setup_llama_cpp.sh`. It needs cmake, build-essential and the CUDA
toolkit (`nvcc`). This branch pins the script to `b13368`; before, it took the newest version.

### 5. Models

They are not in git. Download them (about 3 GB), or copy the `models/` folder from the old machine.

```bash
uv run python bench/download_asr.py    # Parakeet and 10 test clips
uv run python bench/download_llm.py    # Qwen3.5-2B; add --all for the 0.5B model
uv run python bench/download_tts.py    # Kokoro and one voice
```

### 6. Run

```bash
uv run varsistant --asr-only    # microphone and Parakeet only
uv run varsistant               # everything
```

If something fails, test one part at a time:

| Problem | Look at |
|---|---|
| `PortAudio library not found` | `libportaudio2` is missing |
| "I heard no words" | The wrong microphone: `uv run python -m sounddevice` lists the devices |
| `ONNX Runtime has no CUDA support here` | `uv pip list` must show `onnxruntime-gpu` and not `onnxruntime` |
| A CUDA library is not found by ONNX Runtime | It should use the CUDA files that come with torch, loaded by `ort.preload_dlls()` in `parakeet_asr.py` |
| `llama-server stopped by itself` | The message contains the end of its log |
| Replies suddenly take over 1.5 s | Too little free GPU memory: check `nvidia-smi` for other programs |

## Before measuring on Ubuntu

- Add a Linux row to [`bench/hardware.md`](../bench/hardware.md).
- Write to new files, for example `offline_linux.json`. Keep the Windows results.
- Do not mix Windows and Linux numbers in one before / after table. Measure the baseline again first:

```bash
uv run python bench/vram_spike.py --gap 5 --out bench/results/offline_linux.json
```

## What was learned on the way

The choices and alternatives are in [TECHNICAL_DECISIONS.md](../TECHNICAL_DECISIONS.md). These points cost time:

- **Rest between questions.** The GPU lowers its clock when idle. Without rests Qwen3.5-2B looks
  faster (605 ms) than in real use (785 ms).
- **One run proves little.** The new pipeline first looked 35 to 50 ms slower. Six alternating pairs
  gave 587 to 639 ms for the old code and 596 to 650 ms for the new: no difference shown.
- **Do not install `onnxruntime` next to `onnxruntime-gpu`.** The CPU version replaces the GPU files.
  `kokoro-onnx` pulls it in, so it has its own environment.
- **Worker threads do not make a model faster.** They keep the event loop free. In one measurement
  during development, the longest pause fell from 228 to 17 ms.
- **Streaming by sentence does not help one-sentence replies**, and 14 of 20 measured replies have
  one sentence. This is the open question for #15.

## The course

[`docs/course/`](course/) explains every concept behind the project, with the maths: 15 topics, a
roadmap and a list of 186 terms. To open it:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs/course
# then open http://127.0.0.1:8765
```

- **Real values** come from the project's models and result files. Some speed values (prefill, decode,
  matrix multiplication) were measured only for the course. They are not benchmark results, so do not
  put them in the README.
- **The attention and layer pages use Qwen2.5-0.5B**, because it is a plain transformer. The app uses Qwen3.5-2B.
- The link "How VARsistant hears" opens a private page, so it works only for its owner.

| File | Content |
|---|---|
| `pages-llm.js`, `pages-speed.js`, `pages-voice.js` | The text and the interactive parts |
| `glossary.js` | The terms; they are linked in the text automatically |
| `core.js`, `main.js`, `style.css` | Helpers, navigation, look |
| `data.js`, `canberra.wav` | The real values, and Kokoro saying one sentence |
| `tools/web_*.py` | How the values were read from the models |
| `tools/test.html` | Opens every page and moves every slider. Open `tools/test.html?w=380` for phone width |

The tools are one-off scripts, kept almost as they were run. Call them from the repo root, for example
`uv run python docs/course/tools/web_data.py docs/course/tools`. `web_llm.py` is also a complete
forward pass of Qwen2.5-0.5B in numpy, including reading the GGUF file.

[`diagram/parakeet.drawio`](../diagram/parakeet.drawio) shows which parts of Parakeet run on the CPU and on the GPU.

## Small things left open

- Library warnings at start-up are not hidden.
- The text of [#24](https://github.com/nmquan1/VARsistant/issues/24) names `run_llama_server.sh`, which is now `scripts/run_server.py`.
- The repo has no license and no CI.
- Milestone M2 is finished but still open on GitHub.
