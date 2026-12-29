"""Checkpoint save/load with a documented, versioned, local-only format."""

from __future__ import annotations

import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .config import ModelConfig
from .model import GPT
from .tokenizer import tokenizer_from_state

CHECKPOINT_FORMAT = "myownai-checkpoint"
CHECKPOINT_VERSION = 1
REQUIRED_KEYS = ("format", "version", "model_state", "model_config", "tokenizer", "step")


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, foreign, or corrupted."""


def _to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def save_checkpoint(
    path: str | Path,
    *,
    model: GPT,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int,
    model_config: ModelConfig,
    tokenizer_state: dict[str, Any],
    train_config: Optional[Any] = None,
    metrics: Optional[dict[str, Any]] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """Atomically write a checkpoint. Only this project's own checkpoints are supported."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model_state": _to_cpu(model.state_dict()),
        "optimizer_state": _to_cpu(optimizer.state_dict()) if optimizer else None,
        "step": int(step),
        "model_config": model_config.to_dict(),
        "tokenizer": tokenizer_state,
        "train_config": train_config.to_dict() if train_config is not None else None,
        "metrics": _to_cpu(metrics or {}),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rng_state": capture_rng_state(),
    }
    if extra:
        payload.update(extra)

    tmp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"Checkpoint not found: {path}")
    if not path.is_file():
        raise CheckpointError(f"Checkpoint path is not a file: {path}")
    try:
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:  # pragma: no cover - very old PyTorch
            payload = torch.load(path, map_location=map_location)
    except Exception as exc:
        raise CheckpointError(
            f"Could not load checkpoint {path}. It may be corrupted or was not "
            f"created by this project. ({exc})"
        ) from exc

    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"Unrecognized checkpoint format in {path}; refusing to load it."
        )
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise CheckpointError(f"Checkpoint {path} is missing keys: {missing}")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint version {payload.get('version')!r} "
            f"(expected {CHECKPOINT_VERSION})"
        )
    return payload


def build_model_from_checkpoint(
    payload: dict[str, Any], device: str | torch.device = "cpu"
) -> GPT:
    config = ModelConfig.from_dict(payload["model_config"])
    model = GPT(config)
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"Checkpoint weights do not match config: {exc}") from exc
    model.to(device)
    model.eval()
    return model


def tokenizer_from_checkpoint(payload: dict[str, Any]):
    state = payload.get("tokenizer")
    if not isinstance(state, dict):
        raise CheckpointError("Checkpoint has no tokenizer state")
    return tokenizer_from_state(state)


def capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        # Stored as plain primitives so torch.load(weights_only=True) accepts it.
        "numpy": [
            numpy_state[0],
            numpy_state[1].tolist(),
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Optional[dict[str, Any]]) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        name, keys, pos, has_gauss, cached = state["numpy"]
        np.random.set_state(
            (name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached)
        )
        torch.set_rng_state(state["torch"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except (KeyError, TypeError, ValueError):
        # RNG restoration is best-effort; training can continue without it.
        pass
