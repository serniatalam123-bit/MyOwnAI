"""Validate a text corpus and report exactly what training would see."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running this file directly: python scripts/check_data.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as data_mod
from src.config import DEFAULT_DATA
from src.tokenizer import build_tokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a MyOwnAI text corpus.")
    parser.add_argument("--data", nargs="+", default=[DEFAULT_DATA])
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        corpus, files = data_mod.load_corpus(args.data)
        train_text, val_text = data_mod.split_train_val(
            corpus, args.val_fraction, args.seed
        )
        tokenizer = build_tokenizer(args.tokenizer, train_text)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    train_tokens = len(tokenizer.encode(train_text))
    val_tokens = len(tokenizer.encode(val_text))
    report = {
        "files": files,
        "corpus": data_mod.corpus_stats(corpus),
        "duplicates": data_mod.duplicate_lines_report(corpus),
        "split": {
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        },
        "tokenizer": {
            "kind": tokenizer.kind,
            "vocab_size": tokenizer.vocab_size,
        },
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("MyOwnAI data check")
    print("-" * 56)
    for item in files:
        print(f"file       : {item['path']}")
        print(f"  chars    : {item['chars']:,}")
        print(f"  bytes    : {item['bytes']:,}")
    print(f"corpus     : {report['corpus']}")
    print(f"tokenizer  : {tokenizer.kind} (vocab {tokenizer.vocab_size})")
    print(f"train      : {len(train_text):,} chars -> {train_tokens:,} tokens")
    print(f"validation : {len(val_text):,} chars -> {val_tokens:,} tokens")
    dupes = report["duplicates"]
    print(f"duplicates : {dupes['duplicate_lines']} line(s), {dupes['duplicate_chars']} chars")
    if dupes["sample"]:
        print("  sample   : " + " | ".join(dupes["sample"][:3]))
    print("-" * 56)
    if train_tokens < 129:
        print("WARNING: fewer than 129 training tokens; the default block_size=128 will fail.")
    if report["corpus"]["words"] < 2000:
        print("WARNING: a few thousand words validate the pipeline, not a capable model.")
    print("Nothing was modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
