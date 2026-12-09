"""A rank file for a vocabulary that numbers added tokens among its ranks: those rows are left empty, and Halo's
gigatoken extension fills them with the added tokens at load."""

import base64
import json
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from halo.model_loading import deferred_tokenizer as dt
from halo.model_loading import patched_gigatoken as pg
from halo.model_loading import tokenizer_backend as tb

SPECIALS = ["<unk>", "<s>", "</s>"]


def _byte_chars() -> list[str]:
    """The byte-level alphabet in byte order."""
    by_byte = {byte: char for char, byte in dt._byte_level_decoder().items()}
    return [by_byte[b] for b in range(256)]


def _snapshot(root: Path, *, leading: bool = True, trailing: tuple[str, ...] = (), gap: bool = False) -> Path:
    """A byte-level BPE tokenizer.json: with ``leading``, SPECIALS at ids 0-2 (Mistral's layout, in the vocabulary
    too), then the 256 bytes, "hi" and "his"; ``trailing`` added tokens after the ranks, outside the vocabulary;
    ``gap`` drops the byte 0x00's row. Its tokenizer_config.json lists no added tokens, as Mistral's does not."""
    first = len(SPECIALS) if leading else 0
    vocab = {char: first + b for b, char in enumerate(_byte_chars())}
    vocab |= {"hi": first + 256, "his": first + 257}
    if leading:
        vocab |= {content: i for i, content in enumerate(SPECIALS)}
    if gap:
        del vocab[_byte_chars()[0]]
    added = [(i, content) for i, content in enumerate(SPECIALS)] if leading else []
    added += [(first + 258 + i, content) for i, content in enumerate(trailing)]
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": i,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for i, content in added
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [["h", "i"], ["hi", "s"]],
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    (root / "tokenizer_config.json").write_text("{}")
    return root


def _rows(ranks: bytes) -> list[tuple[bytes, int]]:
    return [(base64.b64decode(token), int(rank)) for token, rank in (line.split(b" ") for line in ranks.splitlines())]


def test_added_tokens_among_the_ranks_get_empty_rows(tmp_path):
    ranks = dt.byte_level_rank_file(_snapshot(tmp_path, trailing=("[INST]",)))
    rows = _rows(ranks)
    assert rows[:3] == [(b"", 0), (b"", 1), (b"", 2)]
    assert rows[3:6] == [(b"\x00", 3), (b"\x01", 4), (b"\x02", 5)]
    assert rows[-2:] == [(b"hi", 259), (b"his", 260)]  # the trailing added token gets no row
    assert [rank for _, rank in rows] == list(range(261))
    assert dt.rank_file_holes(ranks) == 3


def test_a_vocabulary_with_its_added_tokens_after_the_ranks_has_no_empty_rows(tmp_path):
    ranks = dt.byte_level_rank_file(_snapshot(tmp_path, leading=False, trailing=("<|endoftext|>",)))
    rows = _rows(ranks)
    assert rows[0] == (b"\x00", 0) and rows[-1] == (b"his", 257) and len(rows) == 258
    assert dt.rank_file_holes(ranks) == 0


def test_an_id_that_is_neither_a_rank_nor_an_added_token_raises(tmp_path):
    with pytest.raises(ValueError, match="id 3 is neither a rank nor an added token"):
        dt.byte_level_rank_file(_snapshot(tmp_path, gap=True))


@pytest.mark.skipif(
    pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION) is None
    or tb.gigatoken is None
    or dt.installed_libraries().get("gigatoken") != pg.PATCHED_FROM_VERSION,
    reason="the patched gigatoken extension applies only to its gigatoken release on Linux x86-64",
)
def test_the_extension_fills_the_empty_rows_with_the_added_tokens(tmp_path):
    """Through the added-tokens config the snapshot's own config lacks, the rank file, its merge pairs and its encoder
    tables give the tokenizer.json's ids, specials at their rank ids included."""
    snapshot = _snapshot(tmp_path, trailing=("[INST]",))
    ext = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    ranks = tmp_path / "ranks.tiktoken"
    ranks.write_bytes(dt.byte_level_rank_file(snapshot))
    added = dt.added_tokens_config(snapshot)
    assert added is not None
    config = tmp_path / "added.json"
    config.write_bytes(added)
    ranked = ext.BPETokenizer.from_tiktoken_model(str(ranks), str(config), "gpt2")
    pairs = tmp_path / "ranks.pairs"
    pairs.write_bytes(ranked._merge_pairs()[: 261 * 8])
    paired = ext.BPETokenizer.from_tiktoken_model_with_pairs(str(ranks), str(pairs), str(config), "gpt2")
    tables = tmp_path / "ranks.tables"
    tables.write_bytes(paired._encoder_tables(261))
    built = ext.BPETokenizer.from_encoder_tables(str(tables), str(pairs), str(config), "gpt2")
    reference = PreTrainedTokenizerFast(tokenizer_file=str(snapshot / "tokenizer.json"))
    for text in ["<s>his</s>[INST]hi <unk>", "this hi\nhis", ""]:
        want = reference(text, add_special_tokens=False)["input_ids"]
        for name, encoder in (("ranks", ranked), ("pairs", paired), ("tables", built)):
            assert encoder.encode(text).tolist() == want, (name, text)
    assert reference("<s></s><unk>[INST]", add_special_tokens=False)["input_ids"] == [1, 2, 0, 261]
