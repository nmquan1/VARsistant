# Benchmarks

Scripts that measure VARsistant, and the results they produce.

No script exists yet. The table lists the planned ones; the issue that adds a script also
adds the exact command to run it here.

| Script | Measures | Result file | Issue |
|---|---|---|---|
| `llm_spike.py` | Time to first token and tokens/s on 20 prompts | `results/llm.json` | [#4](https://github.com/nmquan1/VARsistant/issues/4) |
| `asr_spike.py` | Real-time factor and peak GPU memory on 10 clips | `results/asr.json` | [#5](https://github.com/nmquan1/VARsistant/issues/5) |
| `tts_spike.py` | Time to first audio on 10 sentences, on CPU | `results/tts.json` | [#6](https://github.com/nmquan1/VARsistant/issues/6) |
| to be named | Peak GPU memory with all three models loaded, 20 requests in a row | `results/vram.json` | [#9](https://github.com/nmquan1/VARsistant/issues/9) |
| to be named | Both pipelines on 50 clips: p50/p95 per stage, time to first audio, peak GPU memory, WER | to be named | [#17](https://github.com/nmquan1/VARsistant/issues/17) |

## Rules

- Report what was measured, even when it misses a target.
- Commit the result file together with the script that produced it.
- Name the hardware ([hardware.md](hardware.md)) and the model versions in every result.
- Do not commit audio that cannot be shared; commit a download script instead.
