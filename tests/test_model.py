from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.config import ModelConfig, set_seed
from src.model import GPT


def tiny_config(**overrides) -> ModelConfig:
    values = dict(
        vocab_size=32,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    values.update(overrides)
    return ModelConfig(**values)


def test_config_rejects_indivisible_heads():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(vocab_size=10, n_embd=15, n_head=2)


def test_forward_shapes_and_finite_loss():
    set_seed(0)
    model = GPT(tiny_config())
    x = torch.randint(0, 32, (3, 16))
    y = torch.randint(0, 32, (3, 16))
    logits, loss = model(x, y)
    assert logits.shape == (3, 16, 32)
    assert loss is not None
    assert torch.isfinite(loss)


def test_loss_without_targets_is_none():
    model = GPT(tiny_config())
    logits, loss = model(torch.randint(0, 32, (1, 8)))
    assert logits.shape == (1, 8, 32)
    assert loss is None


def test_causal_mask_blocks_future_tokens():
    set_seed(0)
    model = GPT(tiny_config())
    model.eval()
    x1 = torch.randint(0, 32, (1, 16))
    x2 = x1.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 32

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-6)
    assert not torch.allclose(logits1[:, -1], logits2[:, -1], atol=1e-6)


def test_parameters_are_randomly_initialized():
    set_seed(1)
    a = GPT(tiny_config())
    set_seed(2)
    b = GPT(tiny_config())
    assert not torch.equal(a.wte.weight, b.wte.weight)
    assert not torch.equal(a.blocks[0].attn.c_attn.weight, b.blocks[0].attn.c_attn.weight)


def test_loss_backpropagates():
    set_seed(0)
    model = GPT(tiny_config())
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))
    _, loss = model(x, y)
    assert loss is not None
    loss.backward()
    grad = model.wte.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_sequence_longer_than_block_size_is_rejected():
    model = GPT(tiny_config(block_size=8))
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_parameter_count_excludes_embeddings():
    model = GPT(tiny_config())
    total = sum(p.numel() for p in model.parameters())
    assert model.count_parameters(non_embedding=False) == total
    assert model.count_parameters(non_embedding=True) < total


def test_generate_respects_token_limit():
    set_seed(0)
    model = GPT(tiny_config())
    prompt = torch.randint(0, 32, (1, 5))
    out = model.generate(prompt, max_new_tokens=7, temperature=0.0)
    assert out.shape == (1, 12)


def test_generate_rejects_bad_parameters():
    model = GPT(tiny_config())
    prompt = torch.randint(0, 32, (1, 5))
    with pytest.raises(ValueError):
        model.generate(prompt, max_new_tokens=-1)
    with pytest.raises(ValueError):
        model.generate(prompt, max_new_tokens=1, temperature=-0.1)
    with pytest.raises(ValueError):
        model.generate(prompt, max_new_tokens=1, top_k=0)


def test_crop_context_keeps_recent_tokens():
    model = GPT(tiny_config(block_size=8))
    idx = torch.arange(20).unsqueeze(0)
    cropped = model.crop_context(idx)
    assert cropped.shape == (1, 8)
    assert torch.equal(cropped[0], idx[0, -8:])


def test_model_describe_reports_parameter_count():
    model = GPT(tiny_config())
    info = model.describe()
    assert info["parameters_total"] > info["parameters_non_embedding"] > 0
    assert math.isfinite(float(info["parameters_total"]))


def test_no_pretrained_download_paths():
    src_dir = Path(__file__).resolve().parents[1] / "src"
    forbidden = ("from_pretrained", "torch.hub", "huggingface", "openai.", "anthropic")
    for path in sorted(src_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in text, f"{path.name} references {token!r}"
