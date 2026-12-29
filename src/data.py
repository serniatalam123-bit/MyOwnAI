"""Data loading, validation, splitting, and batching."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch


class DataError(ValueError):
    """Raised when the training corpus is missing, empty, or unusable."""


def normalize_text(text: str) -> str:
    """Normalize line endings so the same file always produces the same tokens."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text_file(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise DataError(f"Data file not found: {path}")
    if not path.is_file():
        raise DataError(f"Data path is not a file: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DataError(f"Could not read data file {path}: {exc}") from exc
    if not raw.strip():
        raise DataError(f"Data file is empty: {path}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataError(f"Data file is not valid UTF-8: {path} ({exc})") from exc
    text = normalize_text(text)
    if not text.strip():
        raise DataError(f"Data file contains only whitespace: {path}")
    return text


def load_corpus(paths: Iterable[str | Path]) -> tuple[str, list[dict]]:
    """Load and concatenate UTF-8 text files, returning the text and per-file stats."""
    paths = list(paths)
    if not paths:
        raise DataError("No data files were provided")
    parts: list[str] = []
    stats: list[dict] = []
    for path in paths:
        text = read_text_file(path)
        parts.append(text)
        stats.append(
            {
                "path": str(path),
                "chars": len(text),
                "bytes": len(text.encode("utf-8")),
                "lines": text.count("\n") + 1,
            }
        )
    return "\n\n".join(parts), stats


def corpus_stats(text: str) -> dict:
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    return {
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
        "lines": text.count("\n") + 1,
        "words": len(text.split()),
        "paragraphs": len(paragraphs),
    }


def split_train_val(
    text: str, val_fraction: float = 0.1, seed: int = 0
) -> tuple[str, str]:
    """Split at a paragraph boundary so train and validation text never overlap.

    The boundary closest to the target position is used. ``seed`` is accepted for
    API symmetry with the rest of the pipeline; the split is already deterministic.
    """
    del seed  # reserved for future randomized-boundary variants
    if not text.strip():
        raise DataError("Cannot split empty text")
    if val_fraction <= 0:
        return text, ""
    if val_fraction >= 0.9:
        raise DataError("val_fraction must be smaller than 0.9")

    target = int(len(text) * (1.0 - val_fraction))
    boundaries = [idx + 2 for idx in range(len(text)) if text.startswith("\n\n", idx)]
    if boundaries:
        cut = min(boundaries, key=lambda pos: abs(pos - target))
    else:
        cut = target

    train_text, val_text = text[:cut].strip(), text[cut:].strip()
    if not train_text:
        raise DataError(
            "Training split is empty. Add more text or lower --val-fraction."
        )
    if not val_text:
        raise DataError(
            "Validation split is empty. Add more text or lower --val-fraction."
        )
    return train_text, val_text


def duplicate_lines_report(text: str, sample_limit: int = 5) -> dict:
    """Report duplicate non-blank lines without modifying the text."""
    seen: set[str] = set()
    duplicates: list[str] = []
    duplicate_chars = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        if line in seen:
            duplicate_chars += len(line)
            if len(duplicates) < sample_limit:
                duplicates.append(line)
        else:
            seen.add(line)
    return {
        "duplicate_lines": _count_duplicates(text),
        "duplicate_chars": duplicate_chars,
        "sample": duplicates,
    }


def _count_duplicates(text: str) -> int:
    seen: set[str] = set()
    count = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        if line in seen:
            count += 1
        else:
            seen.add(line)
    return count


def dedupe_lines(text: str) -> tuple[str, int]:
    """Remove repeated non-blank lines, preserving first occurrence order."""
    seen: set[str] = set()
    kept: list[str] = []
    removed = 0
    for line in text.splitlines():
        if not line.strip():
            kept.append(line)
            continue
        if line in seen:
            removed += 1
            continue
        seen.add(line)
        kept.append(line)
    return "\n".join(kept), removed


def encode_text(tokenizer, text: str) -> torch.Tensor:
    ids = tokenizer.encode(text)
    if not ids:
        raise DataError("Tokenizer produced no tokens for the given text")
    return torch.tensor(ids, dtype=torch.long)


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of (input, next-token target) sequences."""
    if data.numel() < block_size + 1:
        raise DataError(
            f"Dataset has {data.numel()} tokens but block_size={block_size} "
            f"requires at least {block_size + 1}"
        )
    max_start = data.numel() - block_size - 1
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    x = torch.stack([data[int(i) : int(i) + block_size] for i in starts])
    y = torch.stack([data[int(i) + 1 : int(i) + 1 + block_size] for i in starts])
    return x.to(device), y.to(device)
