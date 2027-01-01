# Which LLM fits next to Parakeet and Kokoro?

Measured on 30 and 31 December 2026 on the laptop in [hardware.md](../../bench/hardware.md).
Issue: [#9](https://github.com/nmquan1/VARsistant/issues/9).

## Summary

- All three models fit on the 6 GB GPU with Qwen2.5-0.5B: the peak is 4908 of 6141 MiB, and
  20 requests in a row finish without a crash.
- **Choice: Qwen3.5-2B, now the default.** It answers slightly better than the 0.5B model, all three
  models stay on the GPU, and every request in the comparison stays under 1.5 s, also with rests.
  A later run was much slower while other programs held more GPU memory; see [Slow run](#slow-run).
- Qwen3.5-4B and LFM3-1.7B answer best. The 4B model is too slow today, and LFM3 leaks
  `</think>` into its replies. Test the 4B model again when replies are streamed
  ([#15](https://github.com/nmquan1/VARsistant/issues/15)).

## Files

| File | Content |
|---|---|
| [`bench/vram_spike.py`](../../bench/vram_spike.py) | Script that measures speed and GPU memory |
| [`bench/results/`](../../bench/results) | Speed and memory results, the `vram*.json` files |

## Method

**Speed and memory** ([`bench/vram_spike.py`](../../bench/vram_spike.py)): Kokoro speaks 20
questions. Each one goes through Parakeet, the LLM and Kokoro, one at a time. The time runs
from the end of the question until the complete reply has been turned into speech, which is
when the app can start to play it. Peak memory is for the whole GPU, including other programs.
A second run rests 5 s before each question, as happens when a person thinks and talks.

**Answers**: each LLM got the eight questions in the table under [Answers](#answers) as text, at
temperature 0. They have one clear correct answer and were checked by hand. The answers are not
stored in this repo, so this part gives no scores.

All LLMs are Q4_K_M files with thinking switched off. Kokoro runs on the GPU in every run.

## Results

No rest between questions:

| LLM | File | Parakeet on | Peak MiB | Free MiB | Time p50 / p95 | Over 1.5 s | Result file |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.49 GB | GPU | 4908 | 1233 | 494 / 697 ms | 0 of 20 | [`vram.json`](../../bench/results/vram.json) |
| Qwen3.5-2B | 1.28 GB | GPU | 5406 | 735 | 605 / 1054 ms | 0 of 20 | [`vram_qwen3.5_2b.json`](../../bench/results/vram_qwen3.5_2b.json) |
| LFM3-1.7B | 1.10 GB | GPU | 5728 | 413 | 911 / 2138 ms | 5 of 20 | [`vram_lfm3_1.7b.json`](../../bench/results/vram_lfm3_1.7b.json) |
| Granite 4.2 3B | 2.24 GB | CPU | 4749 | 1392 | 871 / 1523 ms | 2 of 20 | [`vram_granite4.2_3b_asr_cpu.json`](../../bench/results/vram_granite4.2_3b_asr_cpu.json) |
| Qwen3.5-4B | 2.74 GB | CPU | 5205 | 936 | 1143 / 1478 ms | 0 of 20 | [`vram_qwen3.5_4b_asr_cpu.json`](../../bench/results/vram_qwen3.5_4b_asr_cpu.json) |

5 s of rest before each question (LFM3 and Granite were not run):

| LLM | Time p50 / p95 | Over 1.5 s | Result file |
|---|---|---|---|
| Qwen2.5-0.5B | 574 / 757 ms | 0 of 20 | [`vram_gap.json`](../../bench/results/vram_gap.json) |
| Qwen3.5-2B | 785 / 1151 ms | 0 of 20 | [`vram_qwen3.5_2b_gap.json`](../../bench/results/vram_qwen3.5_2b_gap.json) |
| Qwen3.5-2B, second run | 786 / 1288 ms | 0 of 20 | [`vram_qwen3.5_2b_gap_2.json`](../../bench/results/vram_qwen3.5_2b_gap_2.json) |
| Qwen3.5-4B | 1418 / 1811 ms | 9 of 20 | [`vram_qwen3.5_4b_asr_cpu_gap.json`](../../bench/results/vram_qwen3.5_4b_asr_cpu_gap.json) |

The second run of Qwen3.5-2B used the final code while other programs held more GPU memory
(1521 MiB). Its peak was 5722 MiB, which leaves 419 MiB free. Close other programs that use the
GPU before starting the app.

All three are slower after a rest. A benchmark without rests makes the app look faster than
it is in use.

### Slow run

One later run of Qwen3.5-2B without rests took 1688 / 2318 ms, and 11 of 20 requests took longer
than 1.5 s ([`vram_qwen3.5_2b_slow_run.json`](../../bench/results/vram_qwen3.5_2b_slow_run.json)). Other programs held
1741 MiB before it started, more than in any other run. The probable cause is that not everything
fitted in GPU memory and Windows moved a part to the slower main memory. This was not checked.

## Answers

| Question | Qwen2.5-0.5B | Qwen3.5-2B | LFM3-1.7B | Granite 4.2 3B | Qwen3.5-4B |
|---|---|---|---|---|---|
| Capital of Australia | yes | yes | yes | yes | yes |
| Minutes in a day | **no** | yes | yes | yes | yes |
| 3 apples, eat 1, buy 5 | **no** | **no** | yes | yes | yes |
| Author of Pride and Prejudice | yes | yes | yes | yes | yes |
| A kilo of feathers or of iron | **no** | **no** | yes | yes | yes |
| Year of the first Moon walk | yes | yes | yes | yes | yes |
| "Good morning" in Vietnamese | yes | yes | yes | **no** | yes |
| Remembers the user's name | yes | yes | yes | yes | yes |

Problems outside these eight questions:

- **Qwen3.5-2B** repeats its previous answer when asked for a shorter book.
- **Qwen3.5-4B** does not name a shorter book either.
- **LFM3-1.7B** has `</think>` in 3 of the 20 replies of the speed run, followed by the answer
  a second time. It also writes Markdown, which should not be read aloud.

## Limits

- One run per setup, except Qwen3.5-2B with rests. Small differences between models may be noise.
- Eight questions are far too few to rank models. They only show obvious failures.
- The spoken questions are short and come from Kokoro, not from a person and a microphone.
- Other programs used 1063 to 1521 MiB of GPU memory before each run, so the peaks are not
  exactly comparable. The value of each run is in its result file.
- Kokoro runs on the GPU here, while issue #9 planned it on the CPU.
- All runs except that second one were made before llama-server moved from a fixed port to a free one.

## Run it again

```bash
uv run python bench/vram_spike.py --llm-model models/Qwen3.5-2B-Q4_K_M.gguf --out bench/results/vram_qwen3.5_2b.json
uv run python bench/vram_spike.py --llm-model models/Qwen3.5-2B-Q4_K_M.gguf --gap 5 --out bench/results/vram_qwen3.5_2b_gap.json
```

Add `--asr-device cpu` to `vram_spike.py` for the 3B and 4B models.
