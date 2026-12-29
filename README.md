# MyOwnAI

A small decoder-only Transformer language model that is **trained from scratch** on
your own text, then served through a local web UI and a Windows desktop window.

- All weights start random. No pretrained model, tokenizer, or inference API is used.
- Training runs locally on CPU, or on a free cloud notebook GPU when one is available.
- The finished app works fully offline on `127.0.0.1`.
- Code: <https://github.com/serniatalam123-bit/MyOwnAI>

> **Honest expectations:** this is an educational prototype. A tiny model trained on a
> small corpus learns local statistical patterns and will produce repetitive, incorrect,
> or incoherent text. It is not ChatGPT and has no broad knowledge or instruction-following.

---

## Requirements

- Windows (tested), macOS, or Linux
- Python 3.12 recommended (3.10+ works)
- 16 GB RAM is comfortable; CPU-only smoke tests run in seconds
- No GPU required. CUDA is used automatically when available

## Quick start (Windows PowerShell)

```powershell
cd "E:\ex tra\ex tra\MyOwnAI"
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m src.train --smoke
python -m app.api
```

Then open <http://127.0.0.1:8000>. After training, the app automatically uses
`artifacts/model.pt`; `--checkpoint PATH` and `MYOWNAI_CHECKPOINT` override it.

### One-command launcher (no activation needed)

```powershell
.\run.ps1 web        # start the web app
.\run.ps1 desktop    # start the desktop window
.\run.ps1 smoke      # 20-step CPU smoke test
.\run.ps1 test       # run the test suite
```

`run.bat` calls the same script, so `run.bat web` also works from Explorer or cmd.
The launcher uses `.venv\Scripts\python.exe` directly and changes into the project
folder, which avoids PATH and working-directory problems.

### First-time setup from scratch

```powershell
mkdir MyOwnAI
cd MyOwnAI
git init
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current process only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

On a CPU-only machine, install the smaller CPU build of PyTorch first:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Verify the environment:

```powershell
python scripts/check_environment.py
```

## Project layout

```text
MyOwnAI/
  data/raw/training.example.txt   # synthetic smoke-test text (replace it)
  src/                            # model, data, tokenizer, training, generation
  app/                            # FastAPI backend, static UI, desktop launcher
  tests/                          # pytest suite
  scripts/                        # environment, data check, export helpers
  notebooks/kaggle_train.ipynb    # cloud GPU workflow
  artifacts/                      # checkpoints, tokenizer, metrics (git-ignored)
```

## Commands

| Task | Command |
|------|---------|
| Check environment | `python scripts/check_environment.py` |
| Validate a corpus | `python scripts/check_data.py --data data/raw/training.example.txt` |
| CPU smoke test | `python -m src.train --smoke` |
| Longer local run | `python -m src.train --max-steps 500 --checkpoint-interval 100` |
| Resume training | `python -m src.train --resume artifacts/model.pt --max-steps 800` |
| Generate text | `python -m src.generate --checkpoint artifacts/model.pt --prompt "The bay"` |
| Evaluate loss | `python -m src.evaluate --checkpoint artifacts/model.pt --data data/raw/training.example.txt` |
| Web app | `python -m app.api` (uses `artifacts/model.pt` by default) |
| Desktop app | `python -m app.desktop` |
| Tests | `python -m pytest -q` |
| Export for another PC | `python scripts/export_checkpoint.py --checkpoint artifacts/model.pt` |

### Current local checkpoint (GPU-trained)

`artifacts/model.pt` is the model produced by `notebooks/kaggle_train.ipynb` on a
Kaggle **Tesla T4** from three public-domain Project Gutenberg books (Pride and
Prejudice, Alice's Adventures in Wonderland, The Adventures of Sherlock Holmes;
~1.49M characters):

| Property | Value |
|---|---|
| Architecture | 4 layers · 4 heads · 128-dim · context 128 |
| Parameters | 817,408 |
| Tokenizer | character-level, vocab 105 |
| Steps | 3000 (batch 32), 49.3 s on GPU |
| Validation loss / perplexity | 1.3174 / 3.73 on Kaggle (1.3127 / 3.72 re-evaluated locally) |
| Export | `exports/MyOwnAI_export.zip` (9.1 MB) |

Sample output: *"It is a truth universally acknowledged, while the particulars of
the carriage in which was quite contained..."* — plausible English-like prose, but
still a tiny character model, not an instruction-following assistant. The earlier
200-step demo checkpoint (trained on the 6 KB example text) is archived in
`artifacts/demo_200/`.

## Train

Start with the bundled demo text, then replace it with your own UTF-8 `.txt` files:

```powershell
python scripts/check_data.py --data data/raw/mydata.txt
python -m src.train --smoke --data data/raw/mydata.txt
python -m src.train --data data/raw/mydata.txt --max-steps 500
```

What `--smoke` does: 20 steps, evaluation every 5 steps, a checkpoint every 10 steps.
It proves the pipeline works; it does **not** produce a useful model. Smoke output
goes to `artifacts/smoke/` so it never overwrites the trained `artifacts/model.pt`;
pass `--out-dir PATH` to choose another folder.

Outputs in `artifacts/` for a normal training run:

| File | Meaning |
|------|---------|
| `model.pt` | Latest resumable checkpoint (weights, optimizer, step, config, tokenizer) |
| `checkpoints/step_XXXXXX.pt` | Periodic snapshots |
| `tokenizer.json` | Tokenizer trained only on the training split |
| `config.json` | Model and training configuration |
| `metrics.json` | Loss history, perplexity, timings |
| `train.log` | Human-readable training log |

Training stops safely on `Ctrl+C` and saves the current checkpoint. Resume with the
printed command. The loop refuses to continue on non-finite loss and saves a
`nonfinite_*.pt` checkpoint for inspection.

### Configuration

Default architecture: 2 layers, 2 heads, 64-dim embeddings, context 128, batch 8.
It is intentionally tiny so it trains on a CPU. Override on the command line:

```powershell
python -m src.train --n-layer 4 --n-head 4 --n-embd 128 --block-size 256 --batch-size 16
```

Rules enforced by the code: `n_embd` must be divisible by `n_head`, and the corpus
must contain at least `block_size + 1` training tokens.

### Tokenizer options

The default is a character tokenizer with no extra dependency. To train byte-level BPE
instead (requires the optional `tokenizers` package):

```powershell
python -m pip install -r requirements-bpe.txt
python -m src.train --tokenizer bpe --bpe-vocab-size 512 --smoke
```

BPE checkpoints embed the tokenizer JSON, but loading one still requires `tokenizers`
to be installed in the environment that runs inference.

## Generate

```powershell
python -m src.generate --checkpoint artifacts/model.pt --prompt "The town of Marrow Bay" --max-new-tokens 120 --temperature 0.8 --top-k 40
```

- `--temperature 0` gives greedy decoding.
- `--top-k 0` disables top-k filtering.
- `--seed 42` makes sampling reproducible.
- The prompt is cropped to the most recent `block_size` tokens.

## Evaluate

```powershell
python -m src.evaluate --checkpoint artifacts/model.pt --data data/raw/mydata.txt --json
```

Reports cross-entropy loss and perplexity on held-out text. Compare checkpoints with
the same file and block size; lower loss is better, but a low loss on a tiny corpus
does not mean the model is generally capable.

## Web app

```powershell
python -m app.api --port 8000
```

Open <http://127.0.0.1:8000>. If `artifacts/model.pt` exists it is loaded
automatically; otherwise pass `--checkpoint PATH`. The server binds to localhost by
default, needs no API keys, and never executes model output. Endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Process status |
| `GET` | `/api/model/status` | Loaded checkpoint, device, config |
| `POST` | `/api/generate` | Prompt + bounded settings → text |

Without a checkpoint the UI still loads and clearly reports that no model is available.

## Desktop app

```powershell
python -m app.desktop
```

PyWebView opens the same local UI in a native window (checkpoint auto-detected). The launcher picks a free port,
waits for the server, and shuts the server down when the window closes.

If the window fails to open, install the **Microsoft Edge WebView2 Runtime** and retry,
or use the web app. On Linux, install the GTK/WebKit packages required by PyWebView.

## Tests

```powershell
python -m pytest -q
```

The suite covers data validation and splitting, tokenizer round-trips, causal masking,
random initialization, forward/backward passes, checkpoint fidelity, generation limits,
API validation and error handling, and desktop server helpers. It runs on CPU in
under a minute.

## Export a checkpoint

```powershell
python scripts/export_checkpoint.py --checkpoint artifacts/model.pt --out exports/MyOwnAI_export.zip
```

The zip contains `model.pt`, `tokenizer.json`, `config.json`, and usage instructions.

## Cloud GPU (Kaggle)

Free GPU quotas, hardware, and session lengths change without notice. Nothing here is
guaranteed. A public run is at
<https://www.kaggle.com/code/serniatalamthasin/myownai-training>.

`notebooks/kaggle_train.ipynb` is self-contained and reuses this repository's `src/`
code; it does not fork a second implementation. Run it on Kaggle (GPU accelerator on,
Internet on) and it will:

1. Check PyTorch and the GPU.
2. Clone `https://github.com/serniatalam123-bit/MyOwnAI` (or download the repo zip).
3. Download three public-domain books from Project Gutenberg (~1.5 MB) as the corpus.
4. Validate the corpus, train a 4-layer / 4-head / 128-dim char model for 3000 steps
   on the GPU (evaluation every 100 steps, checkpoint every 250 steps).
5. Generate sample text and export `MyOwnAI_export.zip` from the Kaggle **Output** panel.

Download `MyOwnAI_export.zip` before the session ends, extract `model.pt`, then run
locally with `python -m app.api --checkpoint model.pt`.

Push a notebook update from the command line (requires `pip install kaggle` and
`kaggle auth login`):

```powershell
kaggle kernels push -p <folder with kernel-metadata.json and the notebook> --accelerator NvidiaTeslaT4
kaggle kernels status serniatalamthasin/myownai-training
kaggle kernels output serniatalamthasin/myownai-training -p downloads
```

If the Kaggle account cannot enable Internet, upload the repository as a Kaggle
dataset and attach it instead of cloning.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `python` opens the Microsoft Store | Use `.\run.ps1` / `run.bat`, or open a **new** PowerShell window (PATH was updated), or reinstall Python 3.12 |
| `Activate.ps1` or `run.ps1` cannot be loaded | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, or use `run.bat` (it bypasses the policy for that call) |
| `torch` install is slow or huge | Use the CPU index URL shown above |
| `CUDA requested but not available` | Use `--device cpu` or `--device auto` |
| `training split is too small` | Add more text or lower `--block-size` |
| Validation loss is `not computed` | The validation split is shorter than one context window; add text |
| `No checkpoint configured` | Train a model (`python -m src.train --max-steps 500` writes `artifacts/model.pt`), or pass `--checkpoint PATH` (a smoke run writes `artifacts/smoke/model.pt`) |
| Desktop window is blank | Install the WebView2 Runtime (Windows) |
| Port already in use | Pass `--port 8010` (web) or let the desktop launcher choose a free port |

## Security and privacy

- The server binds to `127.0.0.1` and refuses non-local hosts in the desktop launcher.
- No API keys, telemetry, or external inference calls.
- Generated text is displayed only; it is never executed.
- Checkpoints are loaded with `torch.load(..., weights_only=True)` where supported, and
  only checkpoints created by this project are accepted. Treat downloaded checkpoints
  as untrusted files.
- Do not put secrets or personal records in `data/raw/`. Everything in `artifacts/`
  and `data/raw/` is git-ignored except the synthetic demo.

## Tested versions

Python 3.12.10 · torch 2.16.0+cpu · numpy 2.6.0 · fastapi 0.170.2 · uvicorn 0.58.0 ·
pywebview 6.2.1 · pytest 9.2.0 · httpx 0.29.0 · tokenizers 1.0.1 (optional BPE) ·
kaggle 2.2.6 (CLI, cloud only) — Windows 10 21H2 (build 19044), CPU-only.

## License

No license is included yet. Add one before distributing the code, and make sure you
have rights to every text file you train on.
