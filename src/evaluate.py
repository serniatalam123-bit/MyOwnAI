"""Evaluate a checkpoint on held-out text: cross-entropy loss and perplexity."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

import torch

from . import data as data_mod
from .config import resolve_device
from .generate import load_for_inference


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_path: str | Path,
    device: str = "auto",
    batch_size: int = 8,
    max_batches: Optional[int] = None,
) -> dict:
    model, tokenizer, payload, torch_device = load_for_inference(
        checkpoint_path, device
    )
    text = data_mod.read_text_file(data_path)
    tokens = data_mod.encode_text(tokenizer, text)
    block_size = model.config.block_size

    if tokens.numel() < block_size + 1:
        raise data_mod.DataError(
            f"Evaluation text has {tokens.numel()} tokens; need at least "
            f"{block_size + 1} for block_size={block_size}"
        )

    model.eval()
    total_loss = 0.0
    total_batches = 0
    starts = list(range(0, tokens.numel() - block_size, block_size))
    with torch.no_grad():
        for offset in range(0, len(starts), max(1, batch_size)):
            if max_batches is not None and total_batches >= max_batches:
                break
            chunk = starts[offset : offset + max(1, batch_size)]
            x = torch.stack(
                [tokens[start : start + block_size] for start in chunk]
            ).to(torch_device)
            y = torch.stack(
                [tokens[start + 1 : start + 1 + block_size] for start in chunk]
            ).to(torch_device)
            _, loss = model(x, y)
            total_loss += float(loss.item())
            total_batches += 1

    mean_loss = total_loss / max(1, total_batches)
    return {
        "checkpoint": str(checkpoint_path),
        "data": str(data_path),
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20)),
        "batches": total_batches,
        "block_size": block_size,
        "step": payload.get("step"),
        "device": str(torch_device),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a MyOwnAI checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Held-out UTF-8 text file")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="Print JSON only")
    args = parser.parse_args(argv)

    try:
        result = evaluate_checkpoint(
            args.checkpoint,
            args.data,
            device=args.device,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Checkpoint : {result['checkpoint']} (step {result['step']})")
        print(f"Data       : {result['data']}")
        print(f"Loss       : {result['loss']:.4f}")
        print(f"Perplexity : {result['perplexity']:.2f}")
        print(f"Batches    : {result['batches']} x {result['block_size']} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
