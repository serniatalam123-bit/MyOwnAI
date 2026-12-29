from __future__ import annotations

import torch
import pytest

from src.data import (
    DataError,
    corpus_stats,
    dedupe_lines,
    duplicate_lines_report,
    get_batch,
    load_corpus,
    normalize_text,
    read_text_file,
    split_train_val,
)


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataError, match="not found"):
        read_text_file(tmp_path / "missing.txt")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(DataError, match="empty"):
        read_text_file(path)


def test_non_utf8_raises(tmp_path):
    path = tmp_path / "latin1.txt"
    path.write_bytes("caf\xe9".encode("latin-1"))
    with pytest.raises(DataError, match="UTF-8"):
        read_text_file(path)


def test_line_endings_normalized(tmp_path):
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"one\r\ntwo\rthree\r\n")
    assert read_text_file(path) == "one\ntwo\nthree\n"
    assert normalize_text("a\r\nb\rc") == "a\nb\nc"


def test_corpus_stats_and_duplicates(tmp_path):
    text = "alpha\nbeta\nalpha\nbeta\ngamma\n"
    path = tmp_path / "corpus.txt"
    path.write_text(text, encoding="utf-8")
    loaded, stats = load_corpus([path])
    assert loaded == text
    assert stats[0]["chars"] == len(text)

    report = duplicate_lines_report(text)
    assert report["duplicate_lines"] == 2
    assert "alpha" in report["sample"]

    deduped, removed = dedupe_lines(text)
    assert removed == 2
    assert deduped.count("alpha") == 1


def test_split_is_deterministic_and_disjoint():
    text = "\n\n".join(f"Paragraph {i} has some words in it." for i in range(20))
    train_a, val_a = split_train_val(text, 0.25, seed=7)
    train_b, val_b = split_train_val(text, 0.25, seed=7)
    assert (train_a, val_a) == (train_b, val_b)
    assert train_a and val_a
    assert val_a not in train_a
    assert text.index(val_a) >= len(train_a) - 2


def test_split_rejects_empty_text():
    with pytest.raises(DataError):
        split_train_val("   ", val_fraction=0.5)


def test_split_rejects_invalid_fraction():
    with pytest.raises(DataError):
        split_train_val("some text", val_fraction=0.95)


def test_zero_val_fraction_returns_all_text():
    train, val = split_train_val("some text", val_fraction=0.0)
    assert train == "some text"
    assert val == ""


def test_get_batch_shapes_and_shift():
    data = torch.arange(200, dtype=torch.long)
    x, y = get_batch(data, batch_size=4, block_size=16)
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_get_batch_rejects_short_data():
    with pytest.raises(DataError, match="block_size"):
        get_batch(torch.arange(8), batch_size=2, block_size=16)
