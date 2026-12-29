"""Train the tiny Transformer from scratch on a local text corpus."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch

from . import data as data_mod
from .checkpoint import (
    build_model_from_checkpoint,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from .config import (
    DEFAULT_DATA,
    DEFAULT_OUT_DIR,
    ModelConfig,
    TrainConfig,
    ensure_dir,
    get_lr,
    resolve_device,
    set_seed,
)
from .model import GPT
from .tokenizer import build_tokenizer, save_tokenizer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train MyOwnAI from randomly initialized weights (no pretrained models)."
    )
    parser.add_argument("--data", nargs="+", default=[DEFAULT_DATA], help="UTF-8 text file(s)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: artifacts, or artifacts/smoke for --smoke)",
    )
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    parser.add_argument("--bpe-vocab-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short CPU-friendly run: 20 steps, frequent evaluation and checkpointing",
    )
    return parser


def _evaluate(
    model: GPT,
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    batches: int,
) -> Optional[float]:
    if data.numel() < block_size + 1:
        return None
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(batches):
            x, y = data_mod.get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            if loss is not None:
                losses.append(float(loss.item()))
    model.train()
    if not losses:
        return None
    return sum(losses) / len(losses)


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.smoke:
        args.max_steps = min(args.max_steps, 20) if args.max_steps != 100 else 20
        args.eval_interval = min(args.eval_interval, 5)
        args.checkpoint_interval = min(args.checkpoint_interval, 10)
        args.eval_batches = min(args.eval_batches, 2)

    if args.out_dir is None:
        args.out_dir = str(Path(DEFAULT_OUT_DIR) / "smoke") if args.smoke else DEFAULT_OUT_DIR
    out_dir = ensure_dir(args.out_dir)
    log_path = Path(args.log_file) if args.log_file else out_dir / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    device = resolve_device(args.device)
    set_seed(args.seed)

    log("=" * 72)
    log(f"MyOwnAI training | device={device} | seed={args.seed}")
    log("=" * 72)

    try:
        corpus, file_stats = data_mod.load_corpus(args.data)
    except data_mod.DataError as exc:
        log(f"ERROR: {exc}")
        log_file.close()
        return 2

    stats = data_mod.corpus_stats(corpus)
    log(f"Corpus: {stats}")
    for item in file_stats:
        log(f"  - {item['path']}: {item['chars']} chars")

    duplicates = data_mod.duplicate_lines_report(corpus)
    if duplicates["duplicate_lines"]:
        log(
            f"Note: {duplicates['duplicate_lines']} duplicate line(s) detected "
            f"({duplicates['duplicate_chars']} chars). Nothing was removed automatically."
        )

    try:
        train_text, val_text = data_mod.split_train_val(
            corpus, val_fraction=args.val_fraction, seed=args.seed
        )
    except data_mod.DataError as exc:
        log(f"ERROR: {exc}")
        log_file.close()
        return 2

    resume_payload: Optional[dict[str, Any]] = None
    if args.resume:
        try:
            resume_payload = load_checkpoint(args.resume, map_location="cpu")
        except Exception as exc:
            log(f"ERROR: could not resume: {exc}")
            log_file.close()
            return 2

    if resume_payload is not None:
        from .checkpoint import tokenizer_from_checkpoint

        try:
            tokenizer = tokenizer_from_checkpoint(resume_payload)
            model_config = ModelConfig.from_dict(resume_payload["model_config"])
        except Exception as exc:
            log(f"ERROR: could not restore the checkpoint tokenizer/config: {exc}")
            log_file.close()
            return 2
        log(f"Resuming tokenizer and architecture from {args.resume}")
    else:
        try:
            tokenizer = build_tokenizer(
                args.tokenizer, train_text, bpe_vocab_size=args.bpe_vocab_size
            )
        except Exception as exc:
            log(f"ERROR: tokenizer training failed: {exc}")
            log_file.close()
            return 2
        model_config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )

    tokenizer_path = save_tokenizer(tokenizer, out_dir / "tokenizer.json")
    log(f"Tokenizer: {tokenizer.kind} | vocab_size={tokenizer.vocab_size} -> {tokenizer_path}")

    try:
        train_data = data_mod.encode_text(tokenizer, train_text)
        val_data = data_mod.encode_text(tokenizer, val_text) if val_text else torch.empty(0, dtype=torch.long)
    except data_mod.DataError as exc:
        log(f"ERROR: {exc}")
        log_file.close()
        return 2

    log(
        f"Split: train={train_data.numel()} tokens | val={val_data.numel()} tokens "
        f"| block_size={model_config.block_size}"
    )
    if train_data.numel() < model_config.block_size + 1:
        log(
            "ERROR: training split is too small for one context window. "
            f"Need at least {model_config.block_size + 1} tokens; got {train_data.numel()}. "
            "Add more text or lower --block-size."
        )
        log_file.close()
        return 2
    if val_data.numel() < model_config.block_size + 1:
        log("Warning: validation split is too small for evaluation; val loss will be skipped.")

    model = GPT(model_config).to(device)
    params_total = sum(p.numel() for p in model.parameters())
    log(
        f"Model: {model_config.n_layer} layers, {model_config.n_head} heads, "
        f"d_model={model_config.n_embd}, params={params_total:,} "
        f"(non-embedding {model.count_parameters():,})"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    start_step = 0
    if resume_payload is not None:
        try:
            model.load_state_dict(resume_payload["model_state"], strict=True)
            if resume_payload.get("optimizer_state"):
                optimizer.load_state_dict(resume_payload["optimizer_state"])
            start_step = int(resume_payload["step"])
            restore_rng_state(resume_payload.get("rng_state"))
        except Exception as exc:
            log(f"ERROR: could not restore training state: {exc}")
            log_file.close()
            return 2
        log(f"Resumed at step {start_step}")

    train_config = TrainConfig(
        data_paths=[str(p) for p in args.data],
        out_dir=str(out_dir),
        tokenizer_kind=tokenizer.kind,
        bpe_vocab_size=args.bpe_vocab_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        device=str(device),
        checkpoint_interval=args.checkpoint_interval,
        model=model_config,
    )

    def checkpoint(step: int, tag: Optional[str] = None) -> Path:
        """Refresh model.pt and optionally keep a named snapshot."""
        kwargs = dict(
            model=model,
            optimizer=optimizer,
            step=step,
            model_config=model_config,
            tokenizer_state=tokenizer.to_state(),
            train_config=train_config,
            metrics={"train_loss": last_train_loss, "val_loss": last_val_loss},
        )
        latest = out_dir / "model.pt"
        save_checkpoint(latest, **kwargs)
        if tag:
            save_checkpoint(
                out_dir / "checkpoints" / f"{tag}_{step:06d}.pt", **kwargs
            )
        return latest

    history: list[dict[str, Any]] = []
    last_train_loss: Optional[float] = None
    last_val_loss: Optional[float] = None
    model.train()
    step = start_step
    started = time.time()
    interrupted = False

    log(f"Training for {args.max_steps} steps (batch={args.batch_size}, lr={args.learning_rate})")
    try:
        while step < args.max_steps:
            lr = get_lr(step, args.learning_rate, args.warmup_steps, args.max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = data_mod.get_batch(
                train_data, args.batch_size, model_config.block_size, device
            )
            _, loss = model(x, y)
            assert loss is not None
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step += 1

            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                checkpoint(step, tag="nonfinite")
                raise RuntimeError(
                    f"Non-finite loss at step {step}. A checkpoint was saved for inspection; "
                    "try a lower learning rate."
                )
            last_train_loss = loss_value

            if step == 1 or step % args.log_interval == 0:
                elapsed = time.time() - started
                log(
                    f"step {step:5d}/{args.max_steps} | loss {loss_value:.4f} "
                    f"| lr {lr:.2e} | {elapsed:6.1f}s | {device}"
                )

            if step % args.eval_interval == 0 or step == args.max_steps:
                val_loss = _evaluate(
                    model,
                    val_data,
                    args.batch_size,
                    model_config.block_size,
                    device,
                    args.eval_batches,
                )
                last_val_loss = val_loss
                if val_loss is not None:
                    log(
                        f"  eval step {step}: val_loss {val_loss:.4f} "
                        f"| perplexity {math.exp(min(val_loss, 20)):.2f}"
                    )
                history.append(
                    {
                        "step": step,
                        "train_loss": last_train_loss,
                        "val_loss": val_loss,
                        "lr": lr,
                        "elapsed_s": round(time.time() - started, 2),
                    }
                )

            if step % args.checkpoint_interval == 0 and step != args.max_steps:
                path = checkpoint(step, tag="step")
                log(f"  checkpoint saved: {path}")

    except KeyboardInterrupt:
        interrupted = True
        log("\nInterrupted by user; saving the current checkpoint.")
    except RuntimeError as exc:
        log(f"ERROR: {exc}")
        log_file.close()
        return 2

    final_path = checkpoint(step)
    elapsed = time.time() - started
    summary = {
        "steps_completed": step,
        "start_step": start_step,
        "train_loss": last_train_loss,
        "val_loss": last_val_loss,
        "val_perplexity": math.exp(min(last_val_loss, 20)) if last_val_loss is not None else None,
        "elapsed_s": round(elapsed, 2),
        "device": str(device),
        "params_total": params_total,
        "vocab_size": model_config.vocab_size,
        "checkpoint": str(final_path),
        "tokenizer": str(tokenizer_path),
        "interrupted": interrupted,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {"model": model_config.to_dict(), "train": train_config.to_dict()},
            indent=2,
        ),
        encoding="utf-8",
    )
    log("-" * 72)
    log(f"Done at step {step} in {elapsed:.1f}s")
    log(f"Checkpoint: {final_path}")
    log(f"Tokenizer : {tokenizer_path}")
    if last_val_loss is not None:
        log(f"Validation loss: {last_val_loss:.4f}")
    else:
        log("Validation loss: not computed (validation split too small)")
    if interrupted:
        log(f"Resume with: python -m src.train --resume {final_path} --max-steps {args.max_steps}")
    log("Reminder: a completed run does not mean the model has learned useful language.")
    log_file.close()
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
