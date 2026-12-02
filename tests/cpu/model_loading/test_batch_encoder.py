#!/usr/bin/env python3
"""The raw-text batch encoder: a stock fast tokenizer encodes through ``encode_batch_fast`` with the ids ``__call__``
gives, anything else keeps ``__call__``, and a probe mismatch raises."""

import functools
import pickle

import pytest
from datasets import Dataset

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend as tb
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

TEXTS = [
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥  ",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "<|im_start|>user\nspecial tokens in raw text<|im_end|>",
    "word " * 3000,
    " ",
]


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def _call_ids(tokenizer, texts):
    return tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]


def test_stock_fast_tokenizer_takes_the_fast_path(tokenizer):
    encode = tb.build_batch_encoder(tokenizer)
    assert encode.func is tb._encode_batch_fast
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


def test_fast_path_follows_split_special_tokens(tokenizer):
    encode = tb.build_batch_encoder(tokenizer)
    tokenizer.split_special_tokens = True
    try:
        assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)
    finally:
        tokenizer.split_special_tokens = False
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


def test_fast_path_ignores_backend_truncation_left_by_another_call(tokenizer):
    """``__call__`` with truncation leaves it set on the backend; the fast path resets it as ``__call__`` would."""
    encode = tb.build_batch_encoder(tokenizer)
    tokenizer(TEXTS[0], truncation=True, max_length=4)
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


def test_subclass_overriding_encode_keeps_call(tokenizer):
    class Override(type(tokenizer)):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    tokenizer.__class__ = Override
    try:
        assert "overrides _encode_plus" in tb._fast_encode_blocker(tokenizer)
        assert tb.build_batch_encoder(tokenizer).func is tb._encode_batch_call
    finally:
        tokenizer.__class__ = Override.__bases__[0]


def test_non_fast_tokenizer_keeps_call():
    assert "not a fast" in tb._fast_encode_blocker(object())


def test_call_path_calls_once_per_text():
    """A tokenizer off the fast path may take only a string, as the per-row map gave it."""

    class StringOnly:
        def __call__(self, text, add_special_tokens=True, truncation=False):
            assert isinstance(text, str)
            return {"input_ids": [len(word) for word in text.split()]}

    encode = tb.build_batch_encoder(StringOnly())
    assert encode.func is tb._encode_batch_call
    assert encode(["a bb", "ccc"]) == [[1, 2], [3]]


def test_probe_mismatch_raises(tokenizer, monkeypatch):
    def off_by_one(tok, texts):
        return [[*ids, 0] for ids in _call_ids(tok, texts)]

    monkeypatch.setattr(tb, "_encode_batch_fast", off_by_one)
    with pytest.raises(ValueError, match="encode_batch_fast diverges"):
        tb.build_batch_encoder(tokenizer)


def _text_config(pack_sequences: bool) -> PreprocessingConfig:
    packing = {"pack_sequences": True, "packing_strategy": "bfd"} if pack_sequences else {}
    return PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        text_field="text",
        append_eos=True,
        max_length=64,
        num_proc=1,
        **packing,
    )


@pytest.mark.parametrize("pack_sequences", [True, False])
def test_text_bake_drops_empty_rows_in_the_map(tokenizer, pack_sequences):
    texts = ["first document", "", None, "second document " * 40, "third"]
    dataset = Dataset.from_dict({"text": texts})
    tokenized = tokenize_dataset(dataset, tokenizer, _text_config(pack_sequences))
    kept = [text for text in texts if text]
    expected = [ids + [tokenizer.eos_token_id] for ids in _call_ids(tokenizer, kept)]
    if not pack_sequences:
        expected = [ids if len(ids) <= 64 else [*ids[:63], tokenizer.eos_token_id] for ids in expected]
    assert tokenized["input_ids"] == expected
    # The pack drops attention_mask, so only an unpacked bake carries one.
    assert ("attention_mask" in tokenized.column_names) is (not pack_sequences)
    if not pack_sequences:
        assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]


def test_text_bake_with_every_row_empty_raises(tokenizer):
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    with pytest.raises(ValueError, match="Every example"):
        tokenize_dataset(dataset, tokenizer, _text_config(pack_sequences=True))


def test_encoder_pickles_for_map_workers(tokenizer):
    encode = pickle.loads(pickle.dumps(tb.build_batch_encoder(tokenizer)))
    assert isinstance(encode, functools.partial)
    assert encode(TEXTS[:3]) == _call_ids(tokenizer, TEXTS[:3])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
