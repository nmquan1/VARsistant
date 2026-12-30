# Benchmarks

Scripts that measure VARsistant, and the results they produce.

The table lists the finished and the planned scripts. The issue that adds a script also adds
the exact command to run it here.

| Script | Measures | Result file | Issue |
|---|---|---|---|
| `llm_spike.py` | Time to first token and tokens/s on 20 prompts | `results/llm.json` | [#4](https://github.com/nmquan1/VARsistant/issues/4) |
| `asr_spike.py` | Load time, real-time factor and peak GPU memory on 10 clips | `results/asr.json`, `results/asr_cpu.json` | [#5](https://github.com/nmquan1/VARsistant/issues/5) |
| `tts_spike.py` | Time to first audio on 10 sentences, on CPU | `results/tts.json` | [#6](https://github.com/nmquan1/VARsistant/issues/6) |
| to be named | Peak GPU memory with all three models loaded, 20 requests in a row | `results/vram.json` | [#9](https://github.com/nmquan1/VARsistant/issues/9) |
| to be named | Both pipelines on 50 clips: p50/p95 per stage, time to first audio, peak GPU memory, WER | to be named | [#17](https://github.com/nmquan1/VARsistant/issues/17) |

## Speech recognition

```bash
uv run python bench/download_asr.py    # once: about 1.4 GB, model and clips
uv run python bench/asr_spike.py
uv run python bench/asr_spike.py --device cpu --out bench/results/asr_cpu.json
```

The clips are 10 recordings from [LibriSpeech](https://www.openslr.org/12) test-clean (CC BY
4.0), one per speaker, listed in `clips/asr.json`. They are read from books in a quiet room,
so they say little about a laptop microphone.

## Rules

- Report what was measured, even when it misses a target.
- Commit the result file together with the script that produced it.
- Name the hardware ([hardware.md](hardware.md)) and the model versions in every result.
- Do not commit audio that cannot be shared; commit a download script instead.
