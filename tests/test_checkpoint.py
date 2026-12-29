from __future__ import annotations

import torch
import pytest

from src.checkpoint import (
    CHECKPOINT_FORMAT,
    CheckpointError,
    build_model_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
    tokenizer_from_checkpoint,
)
from src.config import ModelConfig, set_seed
from src.model import GPT
from src.tokenizer import CharTokenizer

SAMPLE = "the quick brown fox jumps over the lazy dog. " * 5


def make_checkpoint(tmp_path):
    set_seed(0)
    tokenizer = CharTokenizer.train(SAMPLE)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1, n_head=2, n_embd=8
    )
    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save_checkpoint(
        tmp_path / "model.pt",
        model=model,
        optimizer=optimizer,
        step=3,
        model_config=config,
        tokenizer_state=tokenizer.to_state(),
        metrics={"train_loss": 1.5},
    )
    return path, model, config, tokenizer


def test_checkpoint_roundtrip_restores_weights(tmp_path):
    path, model, config, tokenizer = make_checkpoint(tmp_path)
    payload = load_checkpoint(path)
    assert payload["format"] == CHECKPOINT_FORMAT
    assert payload["step"] == 3
    assert payload["metrics"]["train_loss"] == 1.5
    assert payload["optimizer_state"] is not None

    rebuilt = build_model_from_checkpoint(payload, device="cpu")
    x = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        expected, _ = model(x)
        actual, _ = rebuilt(x)
    assert torch.allclose(expected, actual, atol=1e-6)
    assert rebuilt.training is False


def test_checkpoint_preserves_tokenizer(tmp_path):
    path, _, _, tokenizer = make_checkpoint(tmp_path)
    payload = load_checkpoint(path)
    restored = tokenizer_from_checkpoint(payload)
    assert restored.itos == tokenizer.itos
    assert restored.decode(restored.encode(SAMPLE)) == SAMPLE


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt")


def test_foreign_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "foreign.pt"
    torch.save({"model_state": {}}, path)
    with pytest.raises(CheckpointError, match="format"):
        load_checkpoint(path)


def test_corrupt_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "corrupt.pt"
    path.write_bytes(b"not a torch file")
    with pytest.raises(CheckpointError):
        load_checkpoint(path)


def test_architecture_mismatch_is_rejected(tmp_path):
    path, _, config, _ = make_checkpoint(tmp_path)
    payload = load_checkpoint(path)
    payload["model_config"]["n_embd"] = 16
    with pytest.raises(CheckpointError, match="weights"):
        build_model_from_checkpoint(payload)


def test_checkpoint_is_written_atomically(tmp_path):
    path, _, _, _ = make_checkpoint(tmp_path)
    assert path.exists()
    assert not (tmp_path / "model.pt.tmp").exists()
