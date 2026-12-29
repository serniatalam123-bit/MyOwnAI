"""Package a checkpoint, tokenizer, and config into a portable zip for local use."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

# Allow running this file directly: python scripts/export_checkpoint.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.checkpoint import load_checkpoint, tokenizer_from_checkpoint
from src.tokenizer import save_tokenizer

README = """MyOwnAI export
==============

Contents
--------
model.pt        - checkpoint (model weights, optimizer state, config, tokenizer state)
tokenizer.json  - tokenizer trained on the same corpus
config.json     - model and training configuration
README.txt      - this file

Use locally
-----------
1. Extract this zip somewhere outside Git.
2. Generate text:
   python -m src.generate --checkpoint model.pt --prompt "Hello"
3. Start the web app:
   python -m app.api --checkpoint model.pt
4. Start the desktop app:
   python -m app.desktop --checkpoint model.pt

This is an experimental model trained from scratch. Its output may be
repetitive, incorrect, or incoherent. Do not treat it as an authority.
"""


def export_checkpoint(
    checkpoint: str | Path, output: str | Path, tokenizer_path: str | Path | None = None
) -> Path:
    checkpoint = Path(checkpoint)
    output = Path(output)
    payload = load_checkpoint(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if tokenizer_path is not None and Path(tokenizer_path).exists():
            tokenizer_file = Path(tokenizer_path)
        else:
            tokenizer_file = save_tokenizer(
                tokenizer_from_checkpoint(payload), tmp_dir / "tokenizer.json"
            )
        config_file = tmp_dir / "config.json"
        config_file.write_text(
            json.dumps(payload.get("model_config", {}), indent=2), encoding="utf-8"
        )
        readme_file = tmp_dir / "README.txt"
        readme_file.write_text(README, encoding="utf-8")

        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(checkpoint, "model.pt")
            archive.write(tokenizer_file, "tokenizer.json")
            archive.write(config_file, "config.json")
            archive.write(readme_file, "README.txt")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a MyOwnAI checkpoint as a zip.")
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--out", default="exports/MyOwnAI_export.zip")
    args = parser.parse_args(argv)

    try:
        path = export_checkpoint(args.checkpoint, args.out, args.tokenizer)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    size_mb = path.stat().st_size / 1e6
    print(f"Exported {path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
