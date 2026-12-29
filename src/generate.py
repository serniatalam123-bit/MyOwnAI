"""Local text generation from a MyOwnAI checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

import torch

from .checkpoint import (
    build_model_from_checkpoint,
    load_checkpoint,
    tokenizer_from_checkpoint,
)
from .config import resolve_device, set_seed


def load_for_inference(
    checkpoint_path: str | Path, device: str = "auto"
) -> tuple[Any, Any, dict[str, Any], torch.device]:
    """Load model + tokenizer from a checkpoint produced by this project."""
    torch_device = resolve_device(device)
    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    model = build_model_from_checkpoint(payload, device=torch_device)
    tokenizer = tokenizer_from_checkpoint(payload)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({tokenizer.vocab_size}) does not match the "
            f"checkpoint model ({model.config.vocab_size})"
        )
    return model, tokenizer, payload, torch_device


def generate_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    seed: Optional[int] = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Generate a continuation. Returns both the continuation and the full text."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0 and 2")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive or None")
    if seed is not None:
        set_seed(seed)

    torch_device = torch.device(device)
    prompt = prompt or ""
    # An empty prompt cannot be encoded; seed generation with a newline instead.
    encoded = tokenizer.encode(prompt) if prompt else tokenizer.encode("\n")
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long, device=torch_device)
    idx = model.crop_context(idx)

    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    generated_ids = out[0, idx.size(1) :].tolist()
    continuation = tokenizer.decode(generated_ids)
    return {
        "prompt": prompt,
        "text": continuation,
        "full_text": tokenizer.decode(out[0].tolist()),
        "generated_tokens": len(generated_ids),
        "device": str(torch_device),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text with MyOwnAI.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40, help="0 disables top-k")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    top_k = None if args.top_k == 0 else args.top_k
    try:
        model, tokenizer, payload, device = load_for_inference(
            args.checkpoint, args.device
        )
        result = generate_text(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            seed=args.seed,
            device=device,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("-" * 72)
    print(f"Checkpoint: {args.checkpoint} (step {payload.get('step')})")
    print(f"Device: {result['device']} | generated {result['generated_tokens']} tokens")
    print("-" * 72)
    print(result["full_text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
