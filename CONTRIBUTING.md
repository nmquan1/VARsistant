# Contributing to VARsistant

## Workflow

1. Branch from `main`, one branch per issue:
   `feat/<topic>`, `fix/<topic>`, `docs/<topic>`, `bench/<topic>`, `chore/<topic>`.
2. Commit in small steps using [Conventional Commits](https://www.conventionalcommits.org):
   `feat(asr): add parakeet spike script`, `docs: add latency budget`.
3. Open a pull request into `main`. Never push directly to `main`.
4. Merge only when checks pass and the PR description says what was measured.

## Development setup

- Python 3.12 with [`uv`](https://docs.astral.sh/uv/) for environments and dependencies.
- `ruff` for lint and format, `pytest` for tests.
- llama.cpp with CUDA: a prebuilt release on Windows, `scripts/setup_llama_cpp.sh` on Linux.
- Frontend (later): `pnpm`, Vite, TypeScript, ESLint.

Before opening a PR:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Performance changes

This project is about latency, so any change that can affect speed needs numbers:

- Run the relevant script in `bench/` before and after the change.
- Put both results in the PR description: stage, metric (TTFT, RTF, time to first audio, VRAM), before, after.
- Name the hardware and model versions used.

## What not to commit

- Model weights (`*.gguf`, `*.nemo`, `*.onnx`, `*.safetensors`, `models/`).
- Audio recordings, except short test clips in `bench/` that you have the right to share.
- `.env` files or any secret. Commit `.env.example` instead.

## Code style

- Keep each model behind an adapter (`asr`, `llm`, `tts`) so it can be swapped.
- Async code must not block the event loop; run model inference in a worker thread or process.
- Log one timing record per stage per request.
