"""An audit's added-tokens config: written for a snapshot whose tokenizer_config.json leaves added tokens to its
tokenizer.json, and read by the rank-file builds in place of the snapshot's config."""

import base64
import hashlib
import json
import time
from pathlib import Path

import pytest

from halo.model_loading import deferred_tokenizer as dt
from halo.model_loading import patched_gigatoken as pg
from halo.model_loading import tokenizer_backend as tb

ADDED = [
    {
        "id": 7,
        "content": "<|end_of_text|>",
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    },
    {
        "id": 5,
        "content": "<|begin_of_text|>",
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    },
]


def _snapshot(root: Path, decoder: dict | None) -> Path:
    root.mkdir()
    (root / "tokenizer.json").write_text(json.dumps({"added_tokens": ADDED, "model": {"type": "BPE", "vocab": {}}}))
    config = {"eos_token": "<|end_of_text|>"} | ({} if decoder is None else {"added_tokens_decoder": decoder})
    (root / "tokenizer_config.json").write_text(json.dumps(config))
    return root


def _audit(**fields) -> dt.AuditedTokenizer:
    base = {
        "snapshot": "s",
        "libraries": {},
        "tokenizer_class": "TokenizersBackend",
        "eos_token": "<|end_of_text|>",
        "eos_token_id": 7,
        "pad_token": None,
        "length": 8,
        "probes": [],
        "probe_ids_sha256": "",
        "ranks": "s.tiktoken",
        "ranks_sha256": "",
        "ranks_scheme": "o200k",
    }
    return dt.AuditedTokenizer(**(base | fields))


def test_a_config_without_the_added_tokens_gets_them_from_the_tokenizer_json(tmp_path):
    written = dt.added_tokens_config(_snapshot(tmp_path / "snap", None))
    assert written is not None
    decoder = json.loads(written)["added_tokens_decoder"]
    assert list(decoder) == ["5", "7"], "not in id order"
    assert decoder["7"]["content"] == "<|end_of_text|>" and decoder["7"]["special"] is True
    assert all("id" not in token for token in decoder.values())
    assert dt.added_tokens_config(tmp_path / "snap") == written, "not deterministic"


def test_a_config_that_lists_every_added_token_needs_none(tmp_path):
    listed = {str(token["id"]): {"content": token["content"]} for token in ADDED}
    assert dt.added_tokens_config(_snapshot(tmp_path / "full", listed)) is None
    partial = {"5": {"content": "<|begin_of_text|>"}}
    assert dt.added_tokens_config(_snapshot(tmp_path / "partial", partial)) is not None
    wrong = listed | {"7": {"content": "<|eot|>"}}
    assert dt.added_tokens_config(_snapshot(tmp_path / "wrong", wrong)) is not None


def test_an_old_entry_without_added_tokens_still_loads():
    assert _audit().added_tokens is None


class _Recording:
    """An extension whose builds record the config they were given."""

    def __init__(self) -> None:
        self.configs: list[str] = []
        recording = self

        class BPETokenizer:
            @staticmethod
            def from_tiktoken_model(ranks, config, scheme):
                recording.configs.append(config)
                return "built"

        self.BPETokenizer = BPETokenizer


@pytest.fixture
def ranks_dir(tmp_path, monkeypatch) -> Path:
    directory = tmp_path / "ranks"
    directory.mkdir()
    (directory / "s.tiktoken").write_bytes(b"IQ== 0\n")
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", directory)
    return directory


def test_the_rank_file_build_reads_the_recorded_added_tokens(tmp_path, ranks_dir):
    snapshot = _snapshot(tmp_path / "snap", None)
    added = dt.added_tokens_config(snapshot)
    (ranks_dir / "s.added.json").write_bytes(added)
    ranks_sha = hashlib.sha256(b"IQ== 0\n").hexdigest()
    audit = _audit(
        ranks_sha256=ranks_sha, added_tokens="s.added.json", added_tokens_sha256=hashlib.sha256(added).hexdigest()
    )
    extension = _Recording()
    assert tb._audited_backend(str(snapshot), audit, extension) == "built"
    assert extension.configs == [str(ranks_dir / "s.added.json")]

    plain = _Recording()
    assert tb._audited_backend(str(snapshot), _audit(ranks_sha256=ranks_sha), plain) == "built"
    assert plain.configs == [str(snapshot / "tokenizer_config.json")], "an entry without one reads the snapshot's"


def test_an_added_tokens_file_that_is_not_the_recorded_one_is_not_built_from(tmp_path, ranks_dir):
    snapshot = _snapshot(tmp_path / "snap", None)
    (ranks_dir / "s.added.json").write_bytes(b'{"added_tokens_decoder": {}}\n')
    audit = _audit(
        ranks_sha256=hashlib.sha256(b"IQ== 0\n").hexdigest(), added_tokens="s.added.json", added_tokens_sha256="0" * 64
    )
    extension = _Recording()
    assert tb._audited_backend(str(snapshot), audit, extension) is None
    assert extension.configs == []
    missing = _audit(ranks_sha256="", added_tokens="absent.added.json", added_tokens_sha256="0" * 64)
    assert tb._audited_backend(str(snapshot), missing, extension) is None


@pytest.mark.skipif(
    pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION) is None
    or tb.gigatoken is None
    or dt.installed_libraries().get("gigatoken") != pg.PATCHED_FROM_VERSION,
    reason="the patched gigatoken extension applies only to its gigatoken release on Linux x86-64",
)
def test_rank_file_build_adds_many_special_tokens_at_once(tmp_path: Path):
    """2,048 added tokens, Muse Glimmer's count, each resolve to their id, and the build adds them in one automaton
    build: one per token took over a second for 2,048."""
    ext = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    ranks = tmp_path / "bytes.tiktoken"
    ranks.write_text("".join(f"{base64.b64encode(bytes([b])).decode()} {b}\n" for b in range(256)))
    config = tmp_path / "added.json"
    specials = {str(256 + i): {"content": f"<|reserved_special_token_{i}|>", "special": True} for i in range(2048)}
    config.write_text(json.dumps({"added_tokens_decoder": specials}))
    start = time.perf_counter()
    tokenizer = ext.BPETokenizer.from_tiktoken_model(str(ranks), str(config), "o200k")
    seconds = time.perf_counter() - start
    ids = tokenizer.encode(
        "a<|reserved_special_token_0|><|reserved_special_token_2047|><|reserved_special_token_204|>"
    )
    assert ids.tolist() == [ord("a"), 256, 256 + 2047, 256 + 204]
    assert seconds < 0.3, f"adding 2,048 special tokens took {seconds:.2f}s"
