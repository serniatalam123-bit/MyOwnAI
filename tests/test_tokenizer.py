from __future__ import annotations

import pytest

from src.tokenizer import (
    CharTokenizer,
    TokenizerError,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_state,
)

SAMPLE = "Hello, world!\nThis is a tiny corpus: 12345 — with unicode: héllo, 世界."


def test_char_roundtrip():
    tokenizer = CharTokenizer.train(SAMPLE)
    ids = tokenizer.encode(SAMPLE)
    assert tokenizer.decode(ids) == SAMPLE
    assert tokenizer.vocab_size == len(set(SAMPLE)) + 1  # + <unk>


def test_char_unknown_character_maps_to_unk():
    tokenizer = CharTokenizer.train("abc")
    ids = tokenizer.encode("a?c")
    assert ids[1] == tokenizer.unk_id
    assert tokenizer.decode(ids) == "ac"


def test_char_vocab_is_deterministic():
    a = CharTokenizer.train(SAMPLE)
    b = CharTokenizer.train(SAMPLE)
    assert a.itos == b.itos
    assert a.itos[0] == "<unk>"


def test_char_empty_training_text_raises():
    with pytest.raises(TokenizerError):
        CharTokenizer.train("")


def test_save_and_load_roundtrip(tmp_path):
    tokenizer = CharTokenizer.train(SAMPLE)
    path = save_tokenizer(tokenizer, tmp_path / "tokenizer.json")
    loaded = load_tokenizer(path)
    assert loaded.itos == tokenizer.itos
    assert loaded.decode(loaded.encode(SAMPLE)) == SAMPLE


def test_state_roundtrip():
    tokenizer = CharTokenizer.train(SAMPLE)
    restored = tokenizer_from_state(tokenizer.to_state())
    assert restored.itos == tokenizer.itos


def test_missing_tokenizer_file_raises(tmp_path):
    with pytest.raises(TokenizerError, match="not found"):
        load_tokenizer(tmp_path / "nope.json")


def test_invalid_tokenizer_file_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(TokenizerError):
        load_tokenizer(path)
