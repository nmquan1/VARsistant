# Benchmarks

Scripts that measure VARsistant, and the results they produce.

The table lists the finished and the planned scripts. The issue that adds a script also adds
the exact command to run it here.

| Script | Measures | Result file | Issue |
|---|---|---|---|
| `llm_spike.py` | Time to first token and tokens/s on 20 prompts | `results/llm.json` | [#4](https://github.com/nmquan1/VARsistant/issues/4) |
| `asr_spike.py` | Load time, real-time factor and peak GPU memory on 10 clips | `results/asr.json`, `results/asr_cpu.json` | [#5](https://github.com/nmquan1/VARsistant/issues/5) |
| `tts_spike.py` | Load time, time to first audio, real-time factor and peak GPU memory on 10 sentences | `results/tts.json`, `results/tts_cpu.json` | [#6](https://github.com/nmquan1/VARsistant/issues/6) |
| `tts_engines.py` | Kokoro with torch and with ONNX Runtime, on GPU and CPU | `results/tts_engines.json` | [#6](https://github.com/nmquan1/VARsistant/issues/6) |
| `vram_spike.py` | Peak GPU memory and time per stage with all three models loaded, 20 requests in a row | `results/vram*.json` | [#9](https://github.com/nmquan1/VARsistant/issues/9) |
| to be named | Both pipelines on 50 clips: p50/p95 per stage, time to first audio, peak GPU memory, WER | to be named | [#17](https://github.com/nmquan1/VARsistant/issues/17) |

## Spike results and latency budget

**Each model alone**, with no rest between requests:

| Stage | Model | Time, p50 / p95 | GPU memory added | Result file |
|---|---|---|---|---|
| ASR, complete clip | Parakeet TDT 0.6B v2, GPU | 129 / 147 ms | 1979 MiB | [`asr.json`](results/asr.json) |
| LLM, first token | Qwen2.5-0.5B, GPU | 14 / 18 ms | 549 MiB | [`llm.json`](results/llm.json) |
| TTS, first audio | Kokoro-82M, GPU | 143 / 241 ms | 948 MiB | [`tts.json`](results/tts.json) |

The LLM was measured alone only with the first default, Qwen2.5-0.5B.

**All three together** with the current default, Qwen3.5-2B, and 5 s of rest before each of 20
short questions. This is closest to real use, so the budget is based on it. There are two runs:

| Stage | Run 1, p50 / p95 | Run 2, p50 / p95 |
|---|---|---|
| ASR | 183 / 272 ms | 150 / 242 ms |
| LLM, complete reply | 355 / 623 ms | 379 / 712 ms |
| TTS, complete reply | 217 / 423 ms | 229 / 452 ms |
| Total | 785 / 1151 ms | 786 / 1288 ms |
| Peak GPU memory, of 6141 MiB | 5473 MiB | 5722 MiB |

Result files: [run 1](results/vram_qwen3.5_2b_gap.json),
[run 2](results/vram_qwen3.5_2b_gap_2.json).

**Budget**, from button release to the first sample played. The limits are for p95:

| Stage | Limit | Highest measured p95 |
|---|---|---|
| ASR | 300 ms | 272 ms |
| LLM, first sentence | 500 ms | 468 ms, one-sentence replies |
| TTS, first sentence | 300 ms | 258 ms, one-sentence replies |
| Start of playback | 100 ms | not measured |
| Reserve | 300 ms | |
| **Total** | **1500 ms** | |

- The limits are choices, not results. [#17](https://github.com/nmquan1/VARsistant/issues/17) checks them on the complete pipelines.
- The first sentence is not timed separately yet. The values come from the 14 of 20 replies
  that are one sentence long, for which the first sentence is the complete reply.
- Complete replies break the LLM and TTS limits (712 and 452 ms). Streaming per sentence ([#15](https://github.com/nmquan1/VARsistant/issues/15))
  helps the 6 of 20 replies with more than one sentence. For the others it changes nothing.
- The budget needs enough free GPU memory. In [one run](results/vram_qwen3.5_2b_slow_run.json) other
  programs held 1741 MiB, and 11 of 20 requests took longer than 1.5 s.
- The questions last 1.8 to 2.9 s. Longer speech takes the ASR longer.
- The GPU lowers its clock when it rests, so a benchmark without rests looks faster than real
  use: the total of Qwen3.5-2B is [605 / 1054 ms](results/vram_qwen3.5_2b.json) without them.

## Speech recognition

```bash
uv run python bench/download_asr.py    # once: about 1.4 GB, model and clips
uv run python bench/asr_spike.py
uv run python bench/asr_spike.py --device cpu --out bench/results/asr_cpu.json
```

The clips are 10 recordings from [LibriSpeech](https://www.openslr.org/12) test-clean (CC BY
4.0), one per speaker, listed in `clips/asr.json`. They are read from books in a quiet room,
so they say little about a laptop microphone.

## Text-to-speech

```bash
uv run python bench/download_tts.py    # once: about 330 MB
uv run python bench/tts_spike.py
uv run python bench/tts_spike.py --device cpu --out bench/results/tts_cpu.json
```

Add `--save-audio FOLDER` to listen to the sentences.

`tts_engines.py` compares two engines for the same model. `kokoro-onnx` installs the CPU version
of ONNX Runtime, which breaks the GPU version, so it needs its own environment without it:

```bash
uv venv --python 3.12 .venv-onnx
echo "onnxruntime ; sys_platform == 'never'" > no-cpu-runtime.txt
uv pip install --python .venv-onnx kokoro-onnx onnxruntime-gpu --overrides no-cpu-runtime.txt
uv pip install --python .venv-onnx torch --index-url https://download.pytorch.org/whl/cu130
```

Put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the
[kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases) in
`models/kokoro-onnx/`. Then alternate the engines, and repeat with `cpu`:

```bash
uv run python bench/tts_engines.py torch cuda
.venv-onnx/Scripts/python bench/tts_engines.py onnx cuda    # Linux: .venv-onnx/bin/python
```

## All three models together

```bash
uv run python bench/download_llm.py --all    # once: about 1.8 GB
uv run python bench/vram_spike.py --out bench/results/vram_qwen3.5_2b.json
uv run python bench/vram_spike.py --gap 5 --out bench/results/vram_qwen3.5_2b_gap.json
```

`--gap 5` rests 5 s before each question. `vram.json` and `vram_gap.json` were measured with
Qwen2.5-0.5B, the first default. For the other files, see the
[report](../experiments/llm-choice/README.md).

## Offline pipeline

`vram_spike.py` runs `src/varsistant/pipeline/offline.py`, the same code as the app:

```bash
uv run python bench/vram_spike.py --gap 5 --out bench/results/offline.json
```

[`offline.json`](results/offline.json) is the baseline for the streaming pipeline.
[`offline_before.json`](results/offline_before.json) is the same test just before the pipeline
got its own module.

## Rules

- Report what was measured, even when it misses a target.
- Commit the result file together with the script that produced it.
- Name the hardware ([hardware.md](hardware.md)) and the model versions in every result.
- Do not commit audio that cannot be shared; commit a download script instead.
