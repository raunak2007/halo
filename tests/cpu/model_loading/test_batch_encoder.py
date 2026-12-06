#!/usr/bin/env python3
"""The batch encoders: a stock fast tokenizer encodes through ``encode_batch_fast`` with the ids ``__call__`` gives,
anything else keeps ``__call__``, and a probe mismatch raises; a chat bake's batched rows equal the per-row ones."""

import dataclasses
import functools
import pickle

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data import chat_render
from halo.data.chat_render import build_rendered_encoder, tokenize_rendered
from halo.data.pipeline.text_rows import build_chat_batch_processor, build_chat_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend as tb
from tests.common.models import MINISTRAL_3_3B, QWEN3_0_6B, ZAYA_8B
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


@pytest.fixture(autouse=True)
def _encode_batch_fast_by_default(monkeypatch):
    """These tests cover ``encode_batch_fast``; the gigatoken path is tested below with the variable unset."""
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENCODE", "0")


def test_stock_fast_tokenizer_takes_the_fast_path(tokenizer):
    encode = tb.build_batch_encoder(tokenizer)
    assert encode.func is tb._encode_batch_fast
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


needs_gigatoken = pytest.mark.skipif(tb.gigatoken is None, reason="the gigatoken extra is not installed")


@needs_gigatoken
def test_stock_fast_tokenizer_takes_gigatoken_where_installed(tokenizer, monkeypatch):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    encode = tb.build_batch_encoder(tokenizer)
    assert isinstance(encode, tb._GigatokenBatchEncoder)
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


@needs_gigatoken
def test_gigatoken_encoder_pickles_and_rebuilds(tokenizer, monkeypatch):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    encode = pickle.loads(pickle.dumps(tb.build_batch_encoder(tokenizer)))
    assert encode._native is None
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


@needs_gigatoken
def test_gigatoken_encoder_follows_split_special_tokens(tokenizer, monkeypatch):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    encode = tb.build_batch_encoder(tokenizer)
    tokenizer.split_special_tokens = True
    try:
        assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)
    finally:
        tokenizer.split_special_tokens = False
    assert encode(TEXTS) == _call_ids(tokenizer, TEXTS)


@needs_gigatoken
def test_gigatoken_that_diverges_keeps_encode_batch_fast(tokenizer, monkeypatch):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")

    class Diverging:
        def __init__(self, _tokenizer):
            pass

        def encode(self, text):
            return np.array([0], dtype=np.uint32)

    monkeypatch.setattr(tb.gigatoken, "Tokenizer", Diverging)
    assert tb.build_batch_encoder(tokenizer).func is tb._encode_batch_fast


@needs_gigatoken
@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_gigatoken_arrow_rows_equal_the_list_rows(tokenizer, monkeypatch, split_special_tokens):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    encode = tb.build_batch_encoder(tokenizer)
    tokenizer.split_special_tokens = split_special_tokens
    try:
        rows = encode.encode_with_eos(TEXTS, 7).to_pylist()
        assert rows == [[*ids, 7] for ids in _call_ids(tokenizer, TEXTS)]
        assert encode.encode_with_eos([], 7).to_pylist() == []
    finally:
        tokenizer.split_special_tokens = False


@needs_gigatoken
@pytest.mark.parametrize("num_proc", [1, 3])
@pytest.mark.parametrize("dropped", [["", None], [None], [""]])
def test_native_text_bake_writes_the_map_rows(tokenizer, monkeypatch, tmp_path, num_proc, dropped):
    """A packed gigatoken bake in one call over the column bakes the rows, order and features of the map, nulls and
    empty documents dropped whether or not the other kind is present."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    texts = [f"document {index} " * (index % 50 + 1) for index in range(300)] + [*dropped, "last"]
    dataset = Dataset.from_dict({"text": texts})
    config = dataclasses.replace(_text_config(pack_sequences=True), num_proc=num_proc)
    mapped = tokenize_dataset(dataset, tokenizer, config)
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    calls = []
    original = tokenization.native_text_bake
    monkeypatch.setattr(tokenization, "native_text_bake", lambda *a, **k: calls.append(1) or original(*a, **k))
    native = tokenize_dataset(dataset, tokenizer, config)
    assert calls
    assert native.features == mapped.features
    assert native["input_ids"] == mapped["input_ids"]


@needs_gigatoken
@pytest.mark.parametrize("threads", [1, 4, 64])
def test_arrow_strings_encode_as_the_list_rows(tokenizer, monkeypatch, threads):
    """Rows from an Arrow array's buffers, a sliced one and a large_string one included, equal the list path's."""
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    encode = tb.build_batch_encoder(tokenizer)
    texts = [f"{text} {index}" for index in range(40) for text in TEXTS]
    expected = encode.encode_with_eos(texts[3:], 7).to_pylist()
    for strings in (pa.array(texts)[3:], pa.array(texts[3:], type=pa.large_string())):
        assert encode.encode_strings_with_eos(strings, 7, threads).to_pylist() == expected


@needs_gigatoken
def test_native_text_bake_keeps_the_map_for_a_selected_view(tokenizer, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    dataset = Dataset.from_dict({"text": ["one", "two", "three"]}).select([2, 0])
    rows = tokenize_dataset(dataset, tokenizer, _text_config(pack_sequences=True))["input_ids"]
    assert rows == [[*ids, tokenizer.eos_token_id] for ids in _call_ids(tokenizer, ["three", "one"])]


@needs_gigatoken
def test_gigatoken_skips_a_bake_that_adds_special_tokens(tokenizer, monkeypatch):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE")
    assert not isinstance(tb.build_batch_encoder(tokenizer, add_special_tokens=True), tb._GigatokenBatchEncoder)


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
    def off_by_one(tok, texts, add_special_tokens):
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


# A tokenizer that owns nothing (Qwen3), one whose post-processor prepends BOS (Ministral) and one that appends a
# suffix (Zaya): the three branches of tokenize_rendered.
SPECIALS_FAMILIES = [QWEN3_0_6B, MINISTRAL_3_3B, ZAYA_8B]
CONVERSATIONS = [
    [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}],
    [
        {"role": "user", "content": "Ünïcodé 🚀 and <|im_end|> in text"},
        {"role": "assistant", "content": " spaced  out "},
    ],
    [{"role": "user", "content": "long " * 400}, {"role": "assistant", "content": "ok"}],
    [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
    ],
]


@pytest.mark.parametrize("name", SPECIALS_FAMILIES)
def test_encoder_with_special_tokens_matches_call(name):
    tok = load_cached_tokenizer(name)
    encode = tb.build_batch_encoder(tok, add_special_tokens=True)
    assert encode(TEXTS) == tok(TEXTS, add_special_tokens=True, truncation=False)["input_ids"]


@pytest.mark.parametrize("name", SPECIALS_FAMILIES)
def test_rendered_encoder_matches_tokenize_rendered(name):
    tok = load_cached_tokenizer(name)
    texts = [tok.apply_chat_template(messages, tokenize=False) for messages in CONVERSATIONS]
    expected = [dict(tokenize_rendered(tok, text, truncation=False, padding=False)) for text in texts]
    encode = build_rendered_encoder(tok)
    assert encode.func is chat_render._tokenize_rendered_batch
    assert encode(texts) == expected


def test_rendered_encoder_keeps_call_for_other_model_inputs(tokenizer, monkeypatch):
    monkeypatch.setattr(tokenizer, "model_input_names", ["input_ids", "token_type_ids", "attention_mask"])
    assert build_rendered_encoder(tokenizer).func is chat_render._tokenize_rendered_each


@pytest.mark.parametrize("name", SPECIALS_FAMILIES)
def test_chat_batch_processor_emits_the_row_processor_rows(name):
    """Same rows, the over-length one as the same rejection row, the open last turn closed the same way."""
    tok = load_cached_tokenizer(name)
    eos_token_ids = frozenset({tok.eos_token_id})
    knobs = {"tokenizer": tok, "max_length": 256, "conversation_field": "messages", "eos_token_ids": eos_token_ids}
    rows = [{"messages": messages, "id": index} for index, messages in enumerate(CONVERSATIONS)]
    process_row = build_chat_row_processor(**knobs)
    expected = [dict(process_row(row)) for row in rows]
    columns = {"messages": [row["messages"] for row in rows], "id": [row["id"] for row in rows]}
    batch = build_chat_batch_processor(**knobs)(columns)
    assert [dict(zip(batch, values, strict=True)) for values in zip(*batch.values(), strict=True)] == expected
    assert expected[2]["attention_mask"] == [0], "precondition: the long row is over max_length"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
