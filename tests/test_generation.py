from __future__ import annotations

import pytest
import torch

from src.config import ModelConfig, set_seed
from src.generate import generate_text
from src.model import GPT
from src.tokenizer import CharTokenizer

SAMPLE = "hello world. this is a small local language model. " * 10


@pytest.fixture()
def model_and_tokenizer():
    set_seed(0)
    tokenizer = CharTokenizer.train(SAMPLE)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    return GPT(config), tokenizer


def test_generation_respects_max_new_tokens(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    result = generate_text(
        model, tokenizer, "hello", max_new_tokens=12, temperature=0.0
    )
    assert result["generated_tokens"] == 12
    assert isinstance(result["text"], str)
    assert result["full_text"].startswith("hello")


def test_greedy_generation_is_deterministic(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    a = generate_text(model, tokenizer, "hello", max_new_tokens=10, temperature=0.0)
    b = generate_text(model, tokenizer, "hello", max_new_tokens=10, temperature=0.0)
    assert a["text"] == b["text"]


def test_seeded_sampling_is_reproducible(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    a = generate_text(
        model, tokenizer, "hello", max_new_tokens=10, temperature=1.0, seed=123
    )
    b = generate_text(
        model, tokenizer, "hello", max_new_tokens=10, temperature=1.0, seed=123
    )
    assert a["text"] == b["text"]


def test_prompt_longer_than_context_is_cropped(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    long_prompt = "hello world " * 20
    result = generate_text(
        model, tokenizer, long_prompt, max_new_tokens=5, temperature=0.0
    )
    assert result["generated_tokens"] == 5
    # The prompt is cropped to the most recent block_size tokens before generation.
    assert len(result["full_text"]) <= model.config.block_size + 5


def test_empty_prompt_is_handled(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    result = generate_text(model, tokenizer, "", max_new_tokens=4, temperature=0.0)
    assert result["generated_tokens"] == 4


def test_invalid_generation_settings_raise(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    with pytest.raises(ValueError):
        generate_text(model, tokenizer, "hi", max_new_tokens=-1)
    with pytest.raises(ValueError):
        generate_text(model, tokenizer, "hi", temperature=3.0)
    with pytest.raises(ValueError):
        generate_text(model, tokenizer, "hi", top_k=0)


def test_zero_new_tokens_returns_prompt(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    result = generate_text(model, tokenizer, "hello", max_new_tokens=0)
    assert result["generated_tokens"] == 0
    assert result["text"] == ""
