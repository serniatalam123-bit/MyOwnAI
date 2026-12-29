"""Configuration objects and small shared helpers for MyOwnAI."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = str(PROJECT_ROOT / "data" / "raw" / "training.example.txt")
DEFAULT_OUT_DIR = str(PROJECT_ROOT / "artifacts")


@dataclass
class ModelConfig:
    """Architecture of the decoder-only Transformer.

    ``vocab_size`` is filled in from the tokenizer before the model is built.
    """

    vocab_size: int = 0
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 0:
            raise ValueError("vocab_size must be >= 0")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.n_layer <= 0:
            raise ValueError("n_layer must be > 0")
        if self.n_head <= 0:
            raise ValueError("n_head must be > 0")
        if self.n_embd <= 0:
            raise ValueError("n_embd must be > 0")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


@dataclass
class TrainConfig:
    """Everything needed to reproduce a training run."""

    data_paths: list[str] = field(default_factory=lambda: [DEFAULT_DATA])
    out_dir: str = DEFAULT_OUT_DIR
    tokenizer_kind: str = "char"  # "char" or "bpe"
    bpe_vocab_size: int = 512
    val_fraction: float = 0.1
    seed: int = 1337
    batch_size: int = 8
    max_steps: int = 100
    eval_interval: int = 25
    eval_batches: int = 10
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 10
    device: str = "auto"
    checkpoint_interval: int = 50
    resume_from: str | None = None
    log_file: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        if not 0.0 <= self.val_fraction < 0.9:
            raise ValueError("val_fraction must be in [0, 0.9)")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be > 0")
        if self.eval_interval <= 0:
            raise ValueError("eval_interval must be > 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.tokenizer_kind not in {"char", "bpe"}:
            raise ValueError("tokenizer_kind must be 'char' or 'bpe'")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        payload = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        if isinstance(payload.get("model"), dict):
            payload["model"] = ModelConfig.from_dict(payload["model"])
        return cls(**payload)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda``/``mps`` to a concrete torch device."""
    requested = (requested or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this machine")
    if requested == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available on this machine")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, base_lr: float, warmup_steps: int, max_steps: int) -> float:
    """Linear warmup followed by cosine decay to 10% of the base rate."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
