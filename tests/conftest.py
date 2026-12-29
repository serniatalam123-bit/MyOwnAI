from __future__ import annotations

import pytest

from src.checkpoint import save_checkpoint
from src.config import ModelConfig, set_seed
from src.model import GPT
from src.tokenizer import CharTokenizer

SAMPLE = "hello world. this is a tiny local corpus for tests. " * 20


@pytest.fixture()
def checkpoint_path(tmp_path):
    """A small, valid checkpoint produced by the project's own code."""
    set_seed(0)
    tokenizer = CharTokenizer.train(SAMPLE)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1, n_head=2, n_embd=8
    )
    model = GPT(config)
    return save_checkpoint(
        tmp_path / "model.pt",
        model=model,
        step=7,
        model_config=config,
        tokenizer_state=tokenizer.to_state(),
    )
