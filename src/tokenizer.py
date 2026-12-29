"""Tokenizers trained from scratch on the project's own corpus.

The character tokenizer has no third-party dependency and is the default for the
first experiment. A byte-level BPE tokenizer is available when the optional
``tokenizers`` package is installed.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

TOKENIZER_FORMAT = "myownai-tokenizer"
TOKENIZER_VERSION = 1


class TokenizerError(ValueError):
    """Raised for invalid tokenizer state or unsupported text."""


class CharTokenizer:
    """A deterministic character-level tokenizer built from the training text."""

    kind = "char"

    def __init__(self, itos: list[str]) -> None:
        if not itos:
            raise TokenizerError("Tokenizer vocabulary cannot be empty")
        self.itos = list(itos)
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        if "<unk>" not in self.stoi:
            raise TokenizerError("Character tokenizer must contain an <unk> token")
        self.unk_id = self.stoi["<unk>"]

    @classmethod
    def train(cls, text: str, min_freq: int = 1) -> "CharTokenizer":
        if not text:
            raise TokenizerError("Cannot train a tokenizer on empty text")
        counts = Counter(text)
        chars = sorted(ch for ch, count in counts.items() if count >= min_freq)
        itos = ["<unk>"] + [ch for ch in chars if ch != "<unk>"]
        return cls(itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        out: list[str] = []
        for idx in ids:
            idx = int(idx)
            if 0 <= idx < len(self.itos):
                token = self.itos[idx]
                out.append("" if token == "<unk>" else token)
            else:
                out.append("")
        return "".join(out)

    def to_state(self) -> dict[str, Any]:
        return {"kind": self.kind, "itos": self.itos}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "CharTokenizer":
        itos = state.get("itos")
        if not isinstance(itos, list) or not all(isinstance(t, str) for t in itos):
            raise TokenizerError("Invalid character tokenizer state")
        return cls(itos)


class BPETokenizer:
    """Byte-level BPE tokenizer trained locally with the optional ``tokenizers`` package."""

    kind = "bpe"

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def train(
        cls, text: str, vocab_size: int = 512, min_frequency: int = 2
    ) -> "BPETokenizer":
        if not text:
            raise TokenizerError("Cannot train a tokenizer on empty text")
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise TokenizerError(
                "BPE mode requires the optional 'tokenizers' package. "
                "Install it with: python -m pip install tokenizers"
            ) from exc

        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<unk>"],
            min_frequency=min_frequency,
            show_progress=False,
        )
        tokenizer.train_from_iterator([text], trainer=trainer)
        return cls(tokenizer)

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text).ids)

    def decode(self, ids: Iterable[int]) -> str:
        return self._tokenizer.decode([int(i) for i in ids])

    def to_state(self) -> dict[str, Any]:
        return {"kind": self.kind, "tokenizer_json": self._tokenizer.to_str()}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "BPETokenizer":
        payload = state.get("tokenizer_json")
        if not isinstance(payload, str):
            raise TokenizerError("Invalid BPE tokenizer state")
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover
            raise TokenizerError(
                "This checkpoint uses a BPE tokenizer, but the 'tokenizers' "
                "package is not installed."
            ) from exc
        return cls(Tokenizer.from_str(payload))


def build_tokenizer(
    kind: str, text: str, bpe_vocab_size: int = 512
) -> CharTokenizer | BPETokenizer:
    if kind == "char":
        return CharTokenizer.train(text)
    if kind == "bpe":
        return BPETokenizer.train(text, vocab_size=bpe_vocab_size)
    raise TokenizerError(f"Unknown tokenizer kind: {kind!r}")


def tokenizer_from_state(state: dict[str, Any]) -> CharTokenizer | BPETokenizer:
    kind = state.get("kind")
    if kind == "char":
        return CharTokenizer.from_state(state)
    if kind == "bpe":
        return BPETokenizer.from_state(state)
    raise TokenizerError(f"Unknown tokenizer kind in state: {kind!r}")


def save_tokenizer(tokenizer: CharTokenizer | BPETokenizer, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": TOKENIZER_FORMAT,
        "version": TOKENIZER_VERSION,
        **tokenizer.to_state(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_tokenizer(path: str | Path) -> CharTokenizer | BPETokenizer:
    path = Path(path)
    if not path.exists():
        raise TokenizerError(f"Tokenizer file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TokenizerError(f"Could not read tokenizer file {path}: {exc}") from exc
    if payload.get("format") != TOKENIZER_FORMAT:
        raise TokenizerError(f"Unrecognized tokenizer format in {path}")
    return tokenizer_from_state(payload)
