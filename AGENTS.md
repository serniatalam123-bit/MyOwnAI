# AGENTS.md

Instructions for coding assistants working in this repository.

## Read first

- `README.md` documents the supported commands and the project's limitations.
- This project trains a language model **from scratch**. Never add pretrained model
  weights, pretrained tokenizers, hosted inference APIs, or `from_pretrained` calls.

## Ground rules

1. Inspect the repository before changing files.
2. Run `python -m pytest -q` before and after changes, and report real output.
3. Never start a long training run without asking. A smoke run is 20 steps.
4. Never delete or overwrite user data or `data/raw/` content without approval.
5. Keep `src/` importable as a package (`python -m src.train`); do not rely on
   `sys.path` hacks outside `scripts/`.
6. Keep the character tokenizer free of third-party dependencies; BPE is optional.
7. The server binds to `127.0.0.1` only. Do not add public binding or telemetry.
8. Update `README.md` when a CLI flag or behavior changes.

## Layout

- `src/`: config, data, tokenizer, model, training, generation, evaluation, checkpoints
- `app/`: FastAPI app, static UI, PyWebView launcher
- `tests/`: pytest suite (CPU only, no network)
- `scripts/`: environment check, data check, checkpoint export
- `notebooks/`: Kaggle workflow (must reuse `src/`, never fork it)

## Verification commands

```powershell
python -m pytest -q
python scripts/check_data.py
python -m src.train --smoke
python -m src.generate --checkpoint artifacts/model.pt --prompt "Hello"
```
