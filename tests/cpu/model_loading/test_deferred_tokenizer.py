"""An audited snapshot's tokenizer is a stand-in that bakes raw text as the loaded tokenizer would, without loading it,
and loads it for any other use; a snapshot, library or encoder off the audit loads the tokenizer as before."""

import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from halo.data.pipeline.map_cache_key import rank_stable_dataset_id
from halo.data.preprocessed import prepare_dataset_tool as tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading
from halo.data.sources.loading import load_local_parquet
from halo.model_loading import deferred_tokenizer as dt
from halo.model_loading import early_text_encode, glibc_heap
from halo.model_loading import patched_gigatoken as pg
from halo.model_loading import tokenizer_backend as tb
from tests.common.models import GEMMA4_26B_A4B, QWEN3_0_6B
from tests.common.tokenizers import skip_uncached

pytestmark = pytest.mark.skipif(tb.gigatoken is None, reason="the gigatoken extra is not installed")

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json")
TEXTS = [
    "The quick brown fox. 12345",
    "Ünïcodé — “quotes” 🚀",
    "",
    None,
    "<|im_start|>user\nhi<|im_end|>",
    "word " * 500,
]


@pytest.fixture(autouse=True)
def no_offered_encodes(monkeypatch):
    """Each test starts with no early encode offered and no decode prefetched, and leaves none behind."""
    monkeypatch.setattr(early_text_encode, "offered_encodes", {})
    monkeypatch.setattr(loading, "_prefetched", {})


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory) -> Path:
    """A local copy of Qwen3-0.6B's tokenizer files, as the kit's snapshot of a row's model holds them."""
    root = tmp_path_factory.mktemp("snapshot")
    for name in TOKENIZER_FILES:
        cached = try_to_load_from_cache(QWEN3_0_6B, name)
        if isinstance(cached, str):
            shutil.copy(cached, root / name)
    if not (root / "tokenizer.json").exists():
        skip_uncached(QWEN3_0_6B, "tokenizer")
    return root


@pytest.fixture
def audited(snapshot, tmp_path, monkeypatch) -> dt.AuditedTokenizer:
    """The snapshot audited under the installed libraries, in an audit file of this test's own."""
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    audit = tmp_path / "audited_tokenizers.json"
    audit.write_text(json.dumps(dt.record_audited_tokenizer(tokenizer, snapshot, tb._equivalence_probes(tokenizer))))
    monkeypatch.setattr(dt, "AUDITED_TOKENIZERS_FILE", audit)
    found = dt.find_audited_tokenizer(snapshot)
    assert found is not None
    return found


def _config(snapshot: Path, **overrides) -> PreprocessingConfig:
    fields = {"mode": "text", "text_field": "text", "max_length": 64, "pack_sequences": True, "append_eos": True}
    return PreprocessingConfig(model_name_or_path=str(snapshot), **{**fields, **overrides})


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE", raising=False)
    texts = [TEXTS[index % len(TEXTS)] for index in range(240)]
    path = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": pa.array(texts, pa.string())}), path)
    return load_local_parquet(str(path))["train"]


def test_the_snapshot_digest_skips_weights_and_follows_every_other_file(snapshot, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(snapshot, copy)
    digest = dt.snapshot_sha256(copy)
    (copy / "model.safetensors").write_bytes(b"weights")
    assert dt.snapshot_sha256(copy) == digest
    (copy / "special_tokens_map.json").write_text("{}")
    assert dt.snapshot_sha256(copy) != digest
    assert dt.snapshot_sha256(tmp_path / "absent") is None


def test_an_unaudited_snapshot_or_other_libraries_find_no_audit(snapshot, audited, tmp_path, monkeypatch):
    other = tmp_path / "other"
    shutil.copytree(snapshot, other)
    (other / "added_tokens.json").write_text("{}")
    assert dt.find_audited_tokenizer(other) is None
    monkeypatch.setattr(dt, "installed_libraries", lambda: {**audited.libraries, "transformers": "0.0.0"})
    assert dt.find_audited_tokenizer(snapshot) is None


def test_an_audited_text_bake_gets_a_stand_in_that_bakes_the_loaded_tokenizers_rows(snapshot, audited, dataset):
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer
    assert deferred._loaded is None
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert deferred._loaded is None, "the bake loaded the tokenizer"
    loaded = AutoTokenizer.from_pretrained(snapshot)
    want = [ids + [loaded.eos_token_id] for ids in loaded([t for t in dataset["text"] if t])["input_ids"]]
    assert rows["input_ids"] == want


def test_the_stand_in_loads_the_tokenizer_for_anything_else(snapshot, audited):
    deferred = tool.load_tokenizer(_config(snapshot))
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert len(deferred) == len(loaded)
    assert (deferred.eos_token, deferred.eos_token_id, deferred.pad_token) == (
        loaded.eos_token,
        loaded.eos_token_id,
        loaded.pad_token or loaded.eos_token,
    )
    assert isinstance(deferred, PreTrainedTokenizerBase)
    assert deferred("hello there")["input_ids"] == loaded("hello there")["input_ids"]
    assert deferred.get_vocab() == loaded.get_vocab()


@pytest.mark.parametrize("overrides", [{"append_eos": False}, {"pack_sequences": False}])
def test_a_bake_off_the_audited_path_loads_the_tokenizer(snapshot, audited, dataset, overrides):
    config = _config(snapshot, **overrides)
    deferred = tool.load_tokenizer(config)
    rows = tokenize_dataset(dataset, deferred, config, "train")
    assert deferred._loaded is not None
    expected = tokenize_dataset(dataset, AutoTokenizer.from_pretrained(snapshot), config, "train")
    assert rows["input_ids"] == expected["input_ids"]


def test_an_encoder_off_the_audit_loads_the_tokenizer(snapshot, audited, monkeypatch):
    """Built here, by the installed gigatoken (no patched build to put it on a thread), the encoder is checked before
    the load returns."""
    monkeypatch.setattr(tb, "load_patched_gigatoken", lambda version: None)
    monkeypatch.setattr(dt.AuditedTokenizer, "matches_probe_ids", lambda self, ids: False)
    assert type(tool.load_tokenizer(_config(snapshot))) is not dt.DeferredTokenizer


@pytest.mark.parametrize("overrides", [{"mode": "chat"}, {"pad_token": "<|im_end|>"}, {"chat_template": "{{ x }}"}])
def test_overrides_and_other_modes_load_the_tokenizer(snapshot, audited, overrides, monkeypatch):
    monkeypatch.setattr(tool, "start_gigatoken_process", lambda *args: None)
    assert type(tool.load_tokenizer(_config(snapshot, **overrides))) is not dt.DeferredTokenizer


@pytest.fixture
def ranked(snapshot, audited, tmp_path, monkeypatch) -> dt.AuditedTokenizer:
    """The audit with a rank file of the snapshot's vocabulary for gigatoken's qwen2 scheme, in a directory of its own."""
    ranks_dir = tmp_path / "ranks"
    ranks_dir.mkdir()
    ranks = dt.byte_level_rank_file(snapshot)
    (ranks_dir / "snapshot.tiktoken").write_bytes(ranks)
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", ranks_dir)
    entries = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    digest = hashlib.sha256(ranks).hexdigest()
    entries[audited.snapshot] |= {"ranks": "snapshot.tiktoken", "ranks_sha256": digest, "ranks_scheme": "qwen2"}
    dt.AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries))
    return dt.find_audited_tokenizer(snapshot)


def test_a_recorded_rank_file_builds_the_encoder_and_bakes_the_same_rows(snapshot, ranked, dataset, monkeypatch):
    built = []
    backend = tb._audited_backend
    monkeypatch.setattr(tb, "_audited_backend", lambda *args: built.append(backend(*args)) or built[-1])
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer
    assert deferred.native_encoder() is not None
    assert built and built[0] is not None, "the rank file was not used"
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert rows["input_ids"] == [
        ids + [loaded.eos_token_id] for ids in loaded([t for t in dataset["text"] if t])["input_ids"]
    ]


def test_a_rank_file_other_than_the_recorded_one_is_not_used(snapshot, ranked, dataset):
    (tb.TOKENIZER_RANKS_DIR / "snapshot.tiktoken").write_bytes(b"AA== 0\n")
    assert tb._audited_backend(str(snapshot), ranked, tb.gigatoken.gigatoken_rs) is None
    deferred = tool.load_tokenizer(_config(snapshot))  # from the tokenizer.json instead
    assert type(deferred) is dt.DeferredTokenizer
    loaded = AutoTokenizer.from_pretrained(snapshot)
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert rows["input_ids"] == [
        ids + [loaded.eos_token_id] for ids in loaded([t for t in dataset["text"] if t])["input_ids"]
    ]


def test_the_load_starts_the_bake_encode_and_the_bake_takes_it(snapshot, audited, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(loading, "_WINDOWED_COLUMN_BYTES", 0)  # the text column decodes over a mapping of the file
    texts = ["Hello world.", "", "Second doc, with numbers 12345.", "Ünïcodé — 🚀"] * 50
    parquet_file = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": texts}), parquet_file)
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer
    assert early_text_encode.offered_encodes["text"].native() is deferred.native_encoder()
    dataset = load_local_parquet(str(parquet_file))["train"]
    started = early_text_encode.offered_encodes["text"]
    assert started._thread is not None, "the load did not start the encode"
    mappings = [weakref.ref(held) for held in started._held]
    assert dataset.cache_files == [] and not list((tmp_path / "cache").glob("halo-parquet-*")), (
        "a cache file was written"
    )
    offered, early_text_encode.offered_encodes = early_text_encode.offered_encodes, {}
    from_file = load_local_parquet(str(parquet_file))["train"]  # nothing offered: read back from the cache file
    early_text_encode.offered_encodes = offered
    assert from_file.cache_files and dataset.features == from_file.features
    assert dataset.data.table.equals(from_file.data.table)
    assert rank_stable_dataset_id(dataset) == rank_stable_dataset_id(from_file)
    taken = []
    take = started.take
    monkeypatch.setattr(started, "take", lambda *args: taken.append(take(*args)) or taken[-1])
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert taken and taken[0] is not None, "the bake did not take the early encode"
    assert "text" not in early_text_encode.offered_encodes
    if (os.cpu_count() or 1) > 1:  # one CPU decodes the whole group, over no mapping
        assert mappings, "the encode held no file mapping"
    if started._releaser is not None:
        started._releaser.join()
    assert all(mapping() is None for mapping in mappings), "the take kept the file mapped"
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert rows["input_ids"] == [ids + [loaded.eos_token_id] for ids in loaded([t for t in texts if t])["input_ids"]]


@pytest.mark.parametrize("overrides", [{}, {"pack_sequences": False}], ids=["declined-take", "not-taken"])
def test_a_bake_that_does_not_take_the_early_encode_releases_its_mapping(snapshot, tmp_path, monkeypatch, overrides):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(loading, "_WINDOWED_COLUMN_BYTES", 0)
    texts = ["Hello world.", "", "Second doc, with numbers 12345."] * 50
    parquet_file = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": texts}), parquet_file)
    rows = pa.chunked_array([pa.array([[0]] * len(texts))])
    encode = early_text_encode.EarlyTextEncode("text", object, 0, lambda _: rows)  # an encoder no bake holds
    early_text_encode.offer_early_text_encode(encode)
    dataset = load_local_parquet(str(parquet_file))["train"]
    mappings = [weakref.ref(held) for held in encode._held]
    if (os.cpu_count() or 1) > 1:
        assert mappings, "the encode held no file mapping"
    config = _config(snapshot, **overrides)
    tokenize_dataset(dataset, AutoTokenizer.from_pretrained(snapshot), config, "train")
    if encode._releaser is not None:  # a declined take releases on a thread of its own
        encode._releaser.join()
    assert all(mapping() is None for mapping in mappings), "the bake left the file mapped"


def _count_decodes(monkeypatch) -> list[str]:
    """Log each row-group decode the loader runs, by who ran it."""
    calls: list[str] = []
    read = loading._read_row_group

    def counted(path, parquet, index, reserve=0, hold=None):
        calls.append("prefetch" if reserve else "load")
        return read(path, parquet, index, reserve, hold)

    monkeypatch.setattr(loading, "_read_row_group", counted)
    return calls


def test_a_prefetched_decode_is_taken_by_the_load_and_gives_the_same_dataset(snapshot, audited, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    texts = ["Hello world.", "", "Second doc, with numbers 12345.", "Ünïcodé — 🚀"] * 50
    parquet_file = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": texts, "n": list(range(len(texts)))}), parquet_file)
    calls = _count_decodes(monkeypatch)
    loading.prefetch_local_parquet(str(parquet_file))
    deferred = tool.load_tokenizer(_config(snapshot))
    dataset = load_local_parquet(str(parquet_file))["train"]
    assert calls == ["prefetch"], "the load decoded the file again"
    assert not loading._prefetched
    offered, early_text_encode.offered_encodes = early_text_encode.offered_encodes, {}
    from_file = load_local_parquet(str(parquet_file))["train"]
    early_text_encode.offered_encodes = offered
    assert dataset.data.table.equals(from_file.data.table)
    assert rank_stable_dataset_id(dataset) == rank_stable_dataset_id(from_file)
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert rows["input_ids"] == [ids + [loaded.eos_token_id] for ids in loaded([t for t in texts if t])["input_ids"]]


def test_a_prefetch_of_a_file_changed_since_is_not_taken(snapshot, audited, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    parquet_file = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": ["old text"] * 10}), parquet_file)
    calls = _count_decodes(monkeypatch)
    loading.prefetch_local_parquet(str(parquet_file))
    next(iter(loading._prefetched.values()))[1].result()
    pq.write_table(pa.table({"text": ["new text, longer than the old"] * 12}), parquet_file)
    tool.load_tokenizer(_config(snapshot))
    dataset = load_local_parquet(str(parquet_file))["train"]
    assert calls == ["prefetch", "load"]
    assert dataset["text"] == ["new text, longer than the old"] * 12
    assert not loading._prefetched, "the load kept the stale prefetch"


def test_a_prefetch_the_load_does_not_take_is_dropped(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    parquet_file = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": ["some text"] * 10}), parquet_file)
    loading.prefetch_local_parquet(str(parquet_file))
    loading.prefetch_local_parquet(str(tmp_path / "absent.parquet"))
    loading.prefetch_local_parquet(str(tmp_path))
    assert len(loading._prefetched) == 1
    dataset = load_local_parquet(str(parquet_file))["train"]  # nothing offered: the cache-file path
    assert dataset["text"] == ["some text"] * 10 and dataset.cache_files
    assert not loading._prefetched


def test_an_early_encode_of_another_file_or_encoder_is_not_taken():
    column = pa.chunked_array([pa.array(["a", "bb"])])
    native, rows = object(), pa.chunked_array([pa.array([[1, 0], [2, 0]])])
    encode = early_text_encode.EarlyTextEncode("text", lambda: native, 0, lambda _: rows)
    encode.start("one.arrow", column)
    assert encode.take("other.arrow", column, native, 0) is None
    assert encode.take("one.arrow", column, object(), 0) is None
    assert encode.take("one.arrow", column, native, 1) is None
    assert encode.take("one.arrow", pa.chunked_array([pa.array(["a", "bbb"])]), native, 0) is None
    assert encode.take("one.arrow", column, native, 0) is rows


def test_an_early_encode_of_a_table_in_memory_is_taken_only_for_its_own_buffers():
    column = pa.chunked_array([pa.array(["a", "bb"])])
    native, rows = object(), pa.chunked_array([pa.array([[1, 0], [2, 0]])])
    encode = early_text_encode.EarlyTextEncode("text", lambda: native, 0, lambda _: rows)
    encode.start(None, column)
    assert encode.take("one.arrow", column, native, 0) is None
    assert encode.take(None, pa.chunked_array([pa.array(["a", "bb"])]), native, 0) is None  # same strings, a copy
    assert encode.take(None, column, native, 0) is rows


def test_the_heap_is_padded_and_restored_where_glibc_allows():
    padded = glibc_heap.pad_glibc_heap()
    glibc_heap.restore_glibc_heap()
    assert isinstance(padded, bool)


needs_patched_extension = pytest.mark.skipif(
    pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION) is None
    or tb.gigatoken is None
    or dt.installed_libraries().get("gigatoken") != pg.PATCHED_FROM_VERSION,
    reason="the patched gigatoken extension applies only to its gigatoken release on Linux x86-64",
)


def _steps_inside(build) -> int:
    """This thread's loop steps strictly between the start and the end of ``build`` on another thread. The switch
    interval is raised so the interpreter never preempts that thread: it gives the GIL up only where ``build`` releases
    it, so a build that holds it leaves no step inside."""
    span: list[float] = []
    stamps: list[float] = []

    def timed() -> None:
        span.append(time.perf_counter())
        build()
        span.append(time.perf_counter())

    interval = sys.getswitchinterval()
    sys.setswitchinterval(60.0)
    try:
        worker = threading.Thread(target=timed)
        worker.start()
        while worker.is_alive():
            stamps.append(time.perf_counter())
            time.sleep(0)  # hands the GIL over whenever the other thread wants it
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    return sum(span[0] < stamp < span[1] for stamp in stamps)


@needs_patched_extension
def test_the_patched_extension_builds_from_a_rank_file_with_the_gil_released(snapshot, ranked):
    ranks = str(tb.TOKENIZER_RANKS_DIR / ranked.ranks)
    config = str(snapshot / "tokenizer_config.json")
    patched = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    installed = tb.gigatoken.gigatoken_rs
    assert _steps_inside(lambda: installed.BPETokenizer.from_tiktoken_model(ranks, config, "qwen2")) == 0
    assert _steps_inside(lambda: patched.BPETokenizer.from_tiktoken_model(ranks, config, "qwen2")) > 100


@needs_patched_extension
def test_a_ranked_audit_builds_on_a_thread_and_bakes_the_loaded_tokenizers_rows(snapshot, ranked, dataset):
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer
    assert isinstance(deferred.native_encoder(), pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION).BPETokenizer)
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert deferred._loaded is None, "the bake loaded the tokenizer"
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert rows["input_ids"] == [
        ids + [loaded.eos_token_id] for ids in loaded([t for t in dataset["text"] if t])["input_ids"]
    ]


@needs_patched_extension
def test_a_thread_built_encoder_off_the_audit_leaves_the_bake_to_the_loaded_tokenizer(
    snapshot, ranked, dataset, monkeypatch
):
    monkeypatch.setattr(dt.AuditedTokenizer, "matches_probe_ids", lambda self, ids: False)
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer and deferred.native_encoder() is None
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert deferred._loaded is not None
    expected = tokenize_dataset(dataset, AutoTokenizer.from_pretrained(snapshot), _config(snapshot), "train")
    assert rows["input_ids"] == expected["input_ids"]


@needs_patched_extension
def test_a_rank_less_thread_built_encoder_off_the_audit_leaves_the_bake_to_the_loaded_tokenizer(
    snapshot, audited, dataset, monkeypatch
):
    """Built on a thread from the tokenizer.json, the encoder is checked after the load returns: the stand-in then
    has none, and the bake loads the tokenizer."""
    assert tb.audited_gigatoken_builds_on_a_thread(audited)
    monkeypatch.setattr(dt.AuditedTokenizer, "matches_probe_ids", lambda self, ids: False)
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer and deferred.native_encoder() is None
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert deferred._loaded is not None
    expected = tokenize_dataset(dataset, AutoTokenizer.from_pretrained(snapshot), _config(snapshot), "train")
    assert rows["input_ids"] == expected["input_ids"]


def _record_builds(monkeypatch) -> list[str]:
    """Log each encoder build started and each snapshot hashed by ``load_tokenizer``, in order."""
    events: list[str] = []
    start, find = tool.start_audited_gigatoken, tool.find_audited_tokenizer

    def started(model_dir, audited):
        events.append(f"build {audited.snapshot}")
        return start(model_dir, audited)

    def found(model_dir):
        events.append("hash")
        return find(model_dir)

    monkeypatch.setattr(tool, "start_audited_gigatoken", started)
    monkeypatch.setattr(tool, "find_audited_tokenizer", found)
    return events


@needs_patched_extension
def test_the_sole_installed_audit_starts_building_before_the_snapshot_is_hashed(
    snapshot, ranked, dataset, monkeypatch
):
    events = _record_builds(monkeypatch)
    deferred = tool.load_tokenizer(_config(snapshot))
    assert events[0] == f"build {ranked.snapshot}", "the build started after the hash"
    rows = tokenize_dataset(dataset, deferred, _config(snapshot), "train")
    assert events == [f"build {ranked.snapshot}", "hash"], "the build started twice, or the hash did not run"
    assert deferred._loaded is None
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert rows["input_ids"] == [
        ids + [loaded.eos_token_id] for ids in loaded([t for t in dataset["text"] if t])["input_ids"]
    ]


def _other_snapshot(snapshot: Path, tmp_path: Path) -> Path:
    """A snapshot no audit records, whose tokenizer's EOS token is not the audited one's."""
    other = tmp_path / "other"
    shutil.copytree(snapshot, other)
    config = json.loads((other / "tokenizer_config.json").read_text())
    config["eos_token"] = "<|endoftext|>"
    (other / "tokenizer_config.json").write_text(json.dumps(config))
    return other


@needs_patched_extension
def test_an_early_build_for_another_snapshot_is_dropped_and_the_tokenizer_loaded(
    snapshot, ranked, dataset, tmp_path, monkeypatch
):
    other = _other_snapshot(snapshot, tmp_path)
    events = _record_builds(monkeypatch)
    processes = []
    monkeypatch.setattr(tool, "start_gigatoken_process", lambda *args: processes.append(args))
    tokenizer = tool.load_tokenizer(_config(other))
    rows = tokenize_dataset(dataset, tokenizer, _config(other), "train")
    assert events == [f"build {ranked.snapshot}", "hash"]
    assert tokenizer.native_encoder() is None and tokenizer._loaded is not None
    assert processes == [(str(other), "text")], "the snapshot did not load as an unaudited one"
    assert "text" not in early_text_encode.offered_encodes
    expected = tokenize_dataset(dataset, AutoTokenizer.from_pretrained(other), _config(other), "train")
    assert rows["input_ids"] == expected["input_ids"]


def _gate_the_hash(monkeypatch) -> threading.Event:
    """Hold each snapshot hash ``load_tokenizer`` starts until the returned event is set."""
    gate = threading.Event()
    find = tool.find_audited_tokenizer

    def held(model_dir):
        assert gate.wait(30), "the hash was never let through"
        return find(model_dir)

    monkeypatch.setattr(tool, "find_audited_tokenizer", held)
    return gate


@needs_patched_extension
def test_the_load_returns_before_the_snapshot_is_hashed_and_the_bake_waits_for_it(
    snapshot, ranked, dataset, monkeypatch
):
    gate = _gate_the_hash(monkeypatch)
    deferred = tool.load_tokenizer(_config(snapshot))
    assert type(deferred) is dt.DeferredTokenizer
    assert not deferred._audit.done(), "the load waited for the hash"
    baked = []
    bake = threading.Thread(target=lambda: baked.append(tokenize_dataset(dataset, deferred, _config(snapshot))))
    bake.start()
    bake.join(0.3)
    assert bake.is_alive() and not baked, "the bake went ahead of the hash"
    gate.set()
    bake.join(60)
    assert deferred._loaded is None, "the bake loaded the tokenizer"
    loaded = AutoTokenizer.from_pretrained(snapshot)
    assert baked[0]["input_ids"] == [
        ids + [loaded.eos_token_id] for ids in loaded([t for t in dataset["text"] if t])["input_ids"]
    ]


@needs_patched_extension
@pytest.mark.parametrize("audited_snapshot", [True, False])
def test_a_fact_read_before_the_hash_is_done_is_the_snapshots_own(
    snapshot, ranked, tmp_path, monkeypatch, audited_snapshot
):
    model_dir = snapshot if audited_snapshot else _other_snapshot(snapshot, tmp_path)
    monkeypatch.setattr(tool, "start_gigatoken_process", lambda *args: None)
    gate = _gate_the_hash(monkeypatch)
    deferred = tool.load_tokenizer(_config(model_dir))
    read = []

    def facts():
        read.append(
            (
                len(deferred),
                deferred.eos_token,
                deferred.eos_token_id,
                deferred.pad_token,
                deferred.split_special_tokens,
            )
        )

    reader = threading.Thread(target=facts)
    reader.start()
    reader.join(0.3)
    assert reader.is_alive() and not read, "a fact was served before the hash was done"
    gate.set()
    reader.join(60)
    loaded = AutoTokenizer.from_pretrained(model_dir)
    assert read == [(len(loaded), loaded.eos_token, loaded.eos_token_id, loaded.pad_token or loaded.eos_token, False)]
    assert (deferred._loaded is None) is audited_snapshot
    if not audited_snapshot:
        assert loaded.eos_token != ranked.eos_token, "the other snapshot does not tell the facts apart"


@needs_patched_extension
def test_a_hash_that_fails_fails_the_bake(snapshot, ranked, dataset, monkeypatch):
    def failed(model_dir):
        raise OSError("unreadable snapshot")

    monkeypatch.setattr(tool, "find_audited_tokenizer", failed)
    deferred = tool.load_tokenizer(_config(snapshot))
    with pytest.raises(OSError, match="unreadable snapshot"):
        tokenize_dataset(dataset, deferred, _config(snapshot), "train")


def test_several_audits_under_the_installed_libraries_start_no_early_build(snapshot, ranked, monkeypatch):
    assert dt.sole_installed_audit() == ranked
    entries = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    entries["0" * 64] = entries[ranked.snapshot]
    dt.AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries))
    assert dt.sole_installed_audit() is None
    events = _record_builds(monkeypatch)
    assert type(tool.load_tokenizer(_config(snapshot))) is dt.DeferredTokenizer
    assert events == ["hash", f"build {ranked.snapshot}"]
    monkeypatch.setattr(dt, "installed_libraries", lambda: {**ranked.libraries, "transformers": "0.0.0"})
    assert dt.sole_installed_audit() is None


def test_the_patched_extension_is_refused_off_its_release_or_when_switched_off(monkeypatch):
    pg.load_patched_gigatoken.cache_clear()
    monkeypatch.setenv("HALO_PATCHED_GIGATOKEN", "0")
    assert pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION) is None
    monkeypatch.delenv("HALO_PATCHED_GIGATOKEN")
    pg.load_patched_gigatoken.cache_clear()
    assert pg.load_patched_gigatoken("0.9.1") is None
    pg.load_patched_gigatoken.cache_clear()


@needs_patched_extension
def test_the_rust_eos_pass_gives_the_installed_gigatokens_ids_on_a_sliced_column(snapshot, ranked):
    ranks = str(tb.TOKENIZER_RANKS_DIR / ranked.ranks)
    config = str(snapshot / "tokenizer_config.json")
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    patched = extension.BPETokenizer.from_tiktoken_model(ranks, config, "qwen2")
    installed = tb.gigatoken.Tokenizer(snapshot)
    texts = [text for text in TEXTS if text] * 50
    strings = pa.array(["skipped"] * 7 + texts, pa.string()).slice(7)
    offsets = np.frombuffer(strings.buffers()[1], dtype=np.int32)[strings.offset : strings.offset + len(strings) + 1]
    rows = tb._encode_offsets_with_eos(patched, strings, offsets, 151645, threads=3)
    assert rows is not None and rows.type == pa.list_(pa.int32())
    assert rows.to_pylist() == [installed.encode(text).tolist() + [151645] for text in texts]


@needs_patched_extension
def test_the_chunked_eos_pass_writes_the_int64_passs_ids_as_int32_chunks(snapshot, ranked):
    """The chunked pass gives the int64 pass's rows, as int32 values and row offsets per chunk, with no row cut."""
    ranks = str(tb.TOKENIZER_RANKS_DIR / ranked.ranks)
    config = str(snapshot / "tokenizer_config.json")
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    patched = extension.BPETokenizer.from_tiktoken_model(ranks, config, "qwen2")
    rng = np.random.default_rng(1)
    words = np.array(["alpha", "beta", "gamma", "δέλτα", "12345", "🚀", "the", "fox.", "\n\n"])
    big = " ".join(rng.choice(words, size=700_000))
    texts = (
        [text for text in TEXTS if text] * 2000 + [big, "after", big[:2_500_001]] + [text for text in TEXTS if text]
    )
    strings = pa.array(texts, pa.string())
    offsets = np.frombuffer(strings.buffers()[1], dtype=np.int32)[: len(strings) + 1].astype(np.int64)
    data = np.frombuffer(strings.buffers()[2], dtype=np.uint8)
    wide_values, wide_offsets = patched._encode_offsets_with_eos(offsets, data, 151645)
    pieces = patched._encode_offsets_with_eos_chunks(offsets, data, 151645)
    assert len(pieces) > 1
    assert all(values.dtype == np.int32 and row_offsets.dtype == np.int32 for values, row_offsets in pieces)
    assert all(row_offsets[0] == 0 and row_offsets[-1] == len(values) for values, row_offsets in pieces)
    assert np.array_equal(np.concatenate([values for values, _ in pieces]), wide_values)
    starts = np.cumsum([0] + [len(values) for values, _ in pieces[:-1]])
    joined = np.concatenate(
        [[0]] + [row_offsets[1:] + start for (_, row_offsets), start in zip(pieces, starts, strict=True)]
    )
    assert np.array_equal(joined, wide_offsets)
    assert patched._encode_offsets_with_eos_chunks(offsets, data, 2**31) is None


@needs_patched_extension
def test_the_rust_eos_pass_keeps_a_document_split_across_chunks_whole(snapshot, ranked):
    """Documents of a few MB each span several chunks of the parallel encode; each still gets its ids and one EOS."""
    ranks = str(tb.TOKENIZER_RANKS_DIR / ranked.ranks)
    config = str(snapshot / "tokenizer_config.json")
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    patched = extension.BPETokenizer.from_tiktoken_model(ranks, config, "qwen2")
    installed = tb.gigatoken.Tokenizer(snapshot)
    rng = np.random.default_rng(0)
    words = np.array(["alpha", "beta", "gamma", "δέλτα", "12345", "🚀", "the", "fox."])
    big = [" ".join(rng.choice(words, size=n)) for n in (900_000, 5)]
    texts = [big[0], "short one", big[1], big[0][:3_000_001], "last"]
    strings = pa.array(texts, pa.string())
    offsets = np.frombuffer(strings.buffers()[1], dtype=np.int32)[: len(strings) + 1]
    rows = tb._encode_offsets_with_eos(patched, strings, offsets, 151645, threads=4)
    assert rows is not None
    assert rows.to_pylist() == [installed.encode(text).tolist() + [151645] for text in texts]


def _rank_count(ranks: Path) -> int:
    return sum(1 for line in ranks.read_bytes().splitlines() if line.strip())


@pytest.fixture
def paired(snapshot, ranked) -> dt.AuditedTokenizer:
    """The ranked audit with the merge pairs the patched extension writes from its rank file."""
    ranks = tb.TOKENIZER_RANKS_DIR / ranked.ranks
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    built = extension.BPETokenizer.from_tiktoken_model(str(ranks), str(snapshot / "tokenizer_config.json"), "qwen2")
    pairs = built._merge_pairs()[: _rank_count(ranks) * 8]
    (tb.TOKENIZER_RANKS_DIR / "snapshot.pairs").write_bytes(pairs)
    entries = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    entries[ranked.snapshot] |= {
        "merge_pairs": "snapshot.pairs",
        "merge_pairs_sha256": hashlib.sha256(pairs).hexdigest(),
    }
    dt.AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries))
    return dt.find_audited_tokenizer(snapshot)


@needs_patched_extension
def test_merge_pairs_build_the_rank_files_encoder_with_the_gil_released(snapshot, ranked, paired):
    ranks = str(tb.TOKENIZER_RANKS_DIR / ranked.ranks)
    config = str(snapshot / "tokenizer_config.json")
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    rebuilt = extension.BPETokenizer.from_tiktoken_model(ranks, config, "qwen2")
    read = tb._audited_backend(str(snapshot), paired, extension)
    assert read is not None and read._merge_pairs() == rebuilt._merge_pairs()
    texts = [text for text in TEXTS if text] + paired.probes
    assert [read.encode(t).tolist() for t in texts] == [rebuilt.encode(t).tolist() for t in texts]
    assert paired.matches_probe_ids([read.encode(p).tolist() for p in paired.probes])
    pairs = str(tb.TOKENIZER_RANKS_DIR / paired.merge_pairs)
    assert (
        _steps_inside(lambda: extension.BPETokenizer.from_tiktoken_model_with_pairs(ranks, pairs, config, "qwen2")) > 0
    )


@needs_patched_extension
def test_merge_pairs_are_read_only_when_they_are_the_recorded_file_and_the_extension_reads_them(paired):
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    assert tb._audited_merge_pairs(paired, extension) == tb.TOKENIZER_RANKS_DIR / paired.merge_pairs
    assert tb._audited_merge_pairs(paired, tb.gigatoken.gigatoken_rs) is None
    edited = dataclasses.replace(paired, merge_pairs_sha256="0" * 64)
    assert tb._audited_merge_pairs(edited, extension) is None


@needs_patched_extension
def test_merge_pairs_that_do_not_join_to_their_tokens_are_refused(snapshot, ranked, paired):
    pairs = tb.TOKENIZER_RANKS_DIR / paired.merge_pairs
    raw = bytearray(pairs.read_bytes())
    last = len(raw) // 8 - 1  # the last rank, a long token: ids 0 and 0 do not join to it
    raw[last * 8 : last * 8 + 8] = bytes(8)
    pairs.write_bytes(bytes(raw))
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    ranks = str(tb.TOKENIZER_RANKS_DIR / ranked.ranks)
    with pytest.raises(Exception, match="merge pair"):
        extension.BPETokenizer.from_tiktoken_model_with_pairs(
            ranks, str(pairs), str(snapshot / "tokenizer_config.json"), "qwen2"
        )


def _shipped_qwen_audit(recorded: str) -> dt.AuditedTokenizer:
    """The shipped audit, if it records ``recorded`` for a qwen2-scheme rank file: the vocabulary of this module's
    snapshot, whose tokenizer_config.json the shipped files are checked against. Skips otherwise, as on a track whose
    shipped audit is another model's."""
    (audited,) = (
        dt.AuditedTokenizer(snapshot=key, **entry)
        for key, entry in json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text()).items()
    )
    if audited.ranks_scheme != "qwen2" or getattr(audited, recorded) is None:
        pytest.skip(f"the shipped audit records no {recorded} of a qwen2 rank file")
    return audited


@needs_patched_extension
def test_the_shipped_merge_pairs_are_the_shipped_rank_files(snapshot):
    audited = _shipped_qwen_audit("merge_pairs")
    ranks = dt.TOKENIZER_RANKS_DIR / audited.ranks
    pairs = (dt.TOKENIZER_RANKS_DIR / audited.merge_pairs).read_bytes()
    assert hashlib.sha256(pairs).hexdigest() == audited.merge_pairs_sha256
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    built = extension.BPETokenizer.from_tiktoken_model(str(ranks), str(snapshot / "tokenizer_config.json"), "qwen2")
    assert built._merge_pairs()[: _rank_count(ranks) * 8] == pairs


@pytest.fixture
def tabled(snapshot, ranked, paired) -> dt.AuditedTokenizer:
    """The paired audit with the encoder tables the patched extension writes from its rank-file build."""
    ranks = tb.TOKENIZER_RANKS_DIR / ranked.ranks
    pairs = tb.TOKENIZER_RANKS_DIR / paired.merge_pairs
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    config = str(snapshot / "tokenizer_config.json")
    built = extension.BPETokenizer.from_tiktoken_model_with_pairs(str(ranks), str(pairs), config, "qwen2")
    tables = built._encoder_tables(_rank_count(ranks))
    (tb.TOKENIZER_RANKS_DIR / "snapshot.tables").write_bytes(tables)
    entries = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    entries[ranked.snapshot] |= {
        "encoder_tables": "snapshot.tables",
        "encoder_tables_sha256": hashlib.sha256(tables).hexdigest(),
    }
    dt.AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries))
    return dt.find_audited_tokenizer(snapshot)


@needs_patched_extension
def test_encoder_tables_build_the_paired_encoder_without_the_rank_file(snapshot, ranked, paired, tabled):
    ranks = tb.TOKENIZER_RANKS_DIR / ranked.ranks
    config = str(snapshot / "tokenizer_config.json")
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    pairs = str(tb.TOKENIZER_RANKS_DIR / paired.merge_pairs)
    rebuilt = extension.BPETokenizer.from_tiktoken_model_with_pairs(str(ranks), pairs, config, "qwen2")
    ranks.unlink()  # the tables build never reads it
    read = tb._audited_backend(str(snapshot), tabled, extension)
    assert read is not None and read._seed_state_digest() == rebuilt._seed_state_digest()
    assert read._merge_pairs() == rebuilt._merge_pairs()
    texts = [text for text in TEXTS if text] + tabled.probes
    assert [read.encode(t).tolist() for t in texts] == [rebuilt.encode(t).tolist() for t in texts]
    assert tabled.matches_probe_ids([read.encode(p).tolist() for p in tabled.probes])
    tables = str(tb.TOKENIZER_RANKS_DIR / tabled.encoder_tables)
    assert _steps_inside(lambda: extension.BPETokenizer.from_encoder_tables(tables, pairs, config, "qwen2")) > 0


@needs_patched_extension
def test_encoder_tables_are_read_only_when_they_are_the_recorded_file_and_the_extension_reads_them(tabled):
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    assert tb._audited_encoder_tables(tabled, extension) == tb.TOKENIZER_RANKS_DIR / tabled.encoder_tables
    assert tb._audited_encoder_tables(tabled, tb.gigatoken.gigatoken_rs) is None
    edited = dataclasses.replace(tabled, encoder_tables_sha256="0" * 64)
    assert tb._audited_encoder_tables(edited, extension) is None


@needs_patched_extension
def test_truncated_encoder_tables_are_refused(snapshot, paired, tabled):
    tables = tb.TOKENIZER_RANKS_DIR / tabled.encoder_tables
    tables.write_bytes(tables.read_bytes()[:-1])
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    pairs = str(tb.TOKENIZER_RANKS_DIR / paired.merge_pairs)
    with pytest.raises(Exception, match="encoder tables"):
        extension.BPETokenizer.from_encoder_tables(
            str(tables), pairs, str(snapshot / "tokenizer_config.json"), "qwen2"
        )


@needs_patched_extension
def test_the_shipped_encoder_tables_are_the_shipped_rank_files(snapshot):
    audited = _shipped_qwen_audit("encoder_tables")
    ranks = dt.TOKENIZER_RANKS_DIR / audited.ranks
    pairs = dt.TOKENIZER_RANKS_DIR / audited.merge_pairs
    tables = (dt.TOKENIZER_RANKS_DIR / audited.encoder_tables).read_bytes()
    assert hashlib.sha256(tables).hexdigest() == audited.encoder_tables_sha256
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    config = str(snapshot / "tokenizer_config.json")
    built = extension.BPETokenizer.from_tiktoken_model_with_pairs(str(ranks), str(pairs), config, "qwen2")
    assert built._encoder_tables(_rank_count(ranks)) == tables


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


class _SentencePiece:
    """A stand-in SentencePieceTokenizer class of a patched extension that has the Rust EOS pass."""

    def _encode_offsets_with_eos(self, offsets, data, eos_id):
        raise AssertionError("not called")


def _extension(*, eos_pass: bool) -> types.SimpleNamespace:
    """A stand-in extension whose tokenizer.json loads report the bytes they were given."""
    sentencepiece = _SentencePiece if eos_pass else object
    return types.SimpleNamespace(load_hf_json=lambda data: ("built", data), SentencePieceTokenizer=sentencepiece)


def test_an_audit_with_no_rank_file_builds_from_the_tokenizer_json_only_where_the_extension_has_the_eos_pass(
    snapshot, audited, monkeypatch
):
    assert audited.ranks is None
    patched = _extension(eos_pass=True)
    assert tb._audited_backend(str(snapshot), audited, patched) == (
        "built",
        (snapshot / "tokenizer.json").read_bytes(),
    )
    assert tb._audited_backend(str(snapshot), audited, _extension(eos_pass=False)) is None
    assert tb._audited_backend(str(snapshot), audited, tb.gigatoken.gigatoken_rs) is None
    monkeypatch.setattr(tb, "load_patched_gigatoken", lambda version: patched)
    assert tb.audited_gigatoken_builds_on_a_thread(audited)
    monkeypatch.setattr(tb, "load_patched_gigatoken", lambda version: _extension(eos_pass=False))
    assert not tb.audited_gigatoken_builds_on_a_thread(audited)
    assert tb.start_audited_gigatoken(str(snapshot), audited).done(), "built on a thread without a patched build"


@needs_patched_extension
def test_the_patched_extension_loads_a_tokenizer_json_with_the_gil_released(snapshot):
    data = (snapshot / "tokenizer.json").read_bytes()
    patched = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    assert tb._builds_json_backend(patched), "the patched build lacks the SentencePiece EOS pass"
    assert _steps_inside(lambda: tb.gigatoken.gigatoken_rs.load_hf_json(data)) == 0
    assert _steps_inside(lambda: patched.load_hf_json(data)) > 100


@pytest.fixture(scope="module")
def gemma_snapshot(tmp_path_factory) -> Path:
    """A local copy of Gemma 4 26B-A4B's tokenizer files: a SentencePiece (byte-fallback BPE) model."""
    root = tmp_path_factory.mktemp("gemma")
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json", "chat_template.jinja"):
        cached = try_to_load_from_cache(GEMMA4_26B_A4B, name)
        if isinstance(cached, str):
            shutil.copy(cached, root / name)
    if not (root / "tokenizer.json").exists():
        skip_uncached(GEMMA4_26B_A4B, "tokenizer")
    return root


@needs_patched_extension
def test_a_sentencepiece_audit_builds_on_a_thread_and_its_rust_eos_pass_bakes_the_loaded_tokenizers_rows(
    gemma_snapshot, tmp_path, monkeypatch
):
    tokenizer = AutoTokenizer.from_pretrained(gemma_snapshot)
    audit = tmp_path / "audited_tokenizers.json"
    audit.write_text(
        json.dumps(dt.record_audited_tokenizer(tokenizer, gemma_snapshot, tb._equivalence_probes(tokenizer)))
    )
    monkeypatch.setattr(dt, "AUDITED_TOKENIZERS_FILE", audit)
    audited = dt.find_audited_tokenizer(gemma_snapshot)
    assert audited is not None and audited.ranks is None
    built = tb.start_audited_gigatoken(str(gemma_snapshot), audited)
    native = built.result()
    assert isinstance(native, pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION).SentencePieceTokenizer)
    rng = np.random.default_rng(0)
    words = np.array(["alpha", "beta", "  gamma", "δέλτα", "12345", "🚀", "<start_of_turn>", "\n\n", "fox."])
    texts = [text for text in TEXTS if text] + [" ".join(rng.choice(words, size=n)) for n in (600_000, 3)]
    eos_id = tokenizer.eos_token_id
    rows = tb.audited_gigatoken_encoder(tokenizer, native).encode_strings_with_eos(pa.array(texts), eos_id, 4)
    assert rows.type == pa.list_(pa.int32())
    assert rows.to_pylist() == [ids + [eos_id] for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


@needs_patched_extension
def test_the_sentencepiece_chunked_eos_pass_writes_the_int64_passs_ids_as_int32_chunks(gemma_snapshot):
    """The SentencePiece chunked pass gives its int64 pass's rows, as int32 values and row offsets per chunk, with
    the fragments of a document split across chunks joined into one row."""
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    native = extension.load_hf_json((gemma_snapshot / "tokenizer.json").read_bytes())
    assert isinstance(native, extension.SentencePieceTokenizer)
    rng = np.random.default_rng(1)
    words = np.array(["alpha", "beta", "  gamma", "δέλτα", "12345", "🚀", "<start_of_turn>", "\n\n", "fox."])
    big = " ".join(rng.choice(words, size=700_000))
    texts = (
        [text for text in TEXTS if text] * 2000 + [big, "after", big[:2_500_001]] + [text for text in TEXTS if text]
    )
    strings = pa.array(texts, pa.string())
    offsets = np.frombuffer(strings.buffers()[1], dtype=np.int32)[: len(strings) + 1].astype(np.int64)
    data = np.frombuffer(strings.buffers()[2], dtype=np.uint8)
    eos_id = 1
    wide_values, wide_offsets = native._encode_offsets_with_eos(offsets, data, eos_id)
    pieces = native._encode_offsets_with_eos_chunks(offsets, data, eos_id)
    assert len(pieces) > 1
    assert all(values.dtype == np.int32 and row_offsets.dtype == np.int32 for values, row_offsets in pieces)
    assert all(row_offsets[0] == 0 and row_offsets[-1] == len(values) for values, row_offsets in pieces)
    assert np.array_equal(np.concatenate([values for values, _ in pieces]), wide_values)
    starts = np.cumsum([0] + [len(values) for values, _ in pieces[:-1]])
    joined = np.concatenate(
        [[0]] + [row_offsets[1:] + start for (_, row_offsets), start in zip(pieces, starts, strict=True)]
    )
    assert np.array_equal(joined, wide_offsets)
    assert native._encode_offsets_with_eos_chunks(offsets, data, 2**31) is None


# A prebuilt encoder: the patched extension's tokenizer.json build of a rank-less byte-level BPE, written out whole.

_PATCHED_BPE = getattr(pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION), "BPETokenizer", None)
needs_prebuilt_encoder = pytest.mark.skipif(
    not hasattr(_PATCHED_BPE, "from_bpe_snapshot"),
    reason="the patched gigatoken extension here does not read a prebuilt encoder",
)


def _record_prebuilt(model_dir: Path, audited: dt.AuditedTokenizer, ranks_dir: Path) -> dt.AuditedTokenizer:
    """``audited`` with the prebuilt encoder the patched extension writes from ``model_dir``'s tokenizer.json."""
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    prebuilt = extension.load_hf_json((model_dir / "tokenizer.json").read_bytes())._bpe_snapshot()
    (ranks_dir / "snapshot.bpe").write_bytes(prebuilt)
    entries = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    entries[audited.snapshot] |= {
        "prebuilt_encoder": "snapshot.bpe",
        "prebuilt_encoder_sha256": hashlib.sha256(prebuilt).hexdigest(),
    }
    dt.AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries))
    return dt.find_audited_tokenizer(model_dir)


@pytest.fixture
def prebuilt(snapshot, audited, tmp_path, monkeypatch) -> dt.AuditedTokenizer:
    """The rank-less audit with the prebuilt encoder of the snapshot's tokenizer.json, in a directory of its own."""
    ranks_dir = tmp_path / "ranks"
    ranks_dir.mkdir()
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", ranks_dir)
    return _record_prebuilt(snapshot, audited, ranks_dir)


def _no_json_build(model_dir, extension):
    raise AssertionError("built from the tokenizer.json")


@needs_patched_extension
@needs_prebuilt_encoder
def test_a_prebuilt_encoder_builds_the_tokenizer_json_encoder_without_the_json(snapshot, prebuilt, monkeypatch):
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    from_json = extension.load_hf_json((snapshot / "tokenizer.json").read_bytes())
    monkeypatch.setattr(tb, "_json_backend", _no_json_build)
    read = tb._audited_backend(str(snapshot), prebuilt, extension)
    assert isinstance(read, extension.BPETokenizer)
    assert read._seed_state_digest() == from_json._seed_state_digest()
    assert read._bpe_snapshot() == from_json._bpe_snapshot()
    texts = [text for text in TEXTS if text] + prebuilt.probes
    assert [read.encode(t).tolist() for t in texts] == [from_json.encode(t).tolist() for t in texts]
    assert prebuilt.matches_probe_ids([read.encode(p).tolist() for p in prebuilt.probes])
    path = str(tb.TOKENIZER_RANKS_DIR / prebuilt.prebuilt_encoder)
    assert _steps_inside(lambda: extension.BPETokenizer.from_bpe_snapshot(path)) > 0


class _PrebuiltReader:
    """A stand-in BPETokenizer class of a patched extension that reads a prebuilt encoder."""

    @staticmethod
    def from_bpe_snapshot(path):
        return ("prebuilt", Path(path).read_bytes())


def test_a_prebuilt_encoder_is_read_only_when_it_is_the_recorded_file_and_the_extension_reads_it(
    snapshot, audited, tmp_path, monkeypatch
):
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", tmp_path)
    (tmp_path / "snapshot.bpe").write_bytes(b"HALOBPE1 recorded")
    digest = hashlib.sha256(b"HALOBPE1 recorded").hexdigest()
    recorded = dataclasses.replace(audited, prebuilt_encoder="snapshot.bpe", prebuilt_encoder_sha256=digest)
    reading = types.SimpleNamespace(**vars(_extension(eos_pass=True)), BPETokenizer=_PrebuiltReader)
    from_json = ("built", (snapshot / "tokenizer.json").read_bytes())
    assert tb._audited_backend(str(snapshot), recorded, reading) == ("prebuilt", b"HALOBPE1 recorded")
    # An extension that does not read it, an edited or missing file, or no record: the tokenizer.json build.
    assert tb._audited_backend(str(snapshot), recorded, _extension(eos_pass=True)) == from_json
    edited = dataclasses.replace(recorded, prebuilt_encoder_sha256="0" * 64)
    assert tb._audited_backend(str(snapshot), edited, reading) == from_json
    assert tb._audited_backend(str(snapshot), audited, reading) == from_json
    (tmp_path / "snapshot.bpe").unlink()
    assert tb._audited_backend(str(snapshot), recorded, reading) == from_json


@needs_patched_extension
@needs_prebuilt_encoder
def test_a_damaged_prebuilt_encoder_is_refused(prebuilt):
    path = tb.TOKENIZER_RANKS_DIR / prebuilt.prebuilt_encoder
    path.write_bytes(path.read_bytes()[:-1])
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    with pytest.raises(ValueError, match="not a BPE snapshot: truncated"):
        extension.BPETokenizer.from_bpe_snapshot(str(path))


_PATCHED = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
needs_prebuilt_sentencepiece = pytest.mark.skipif(
    not hasattr(getattr(_PATCHED, "SentencePieceTokenizer", None), "from_sentencepiece_snapshot"),
    reason="the patched gigatoken extension here does not read a prebuilt SentencePiece model",
)


def _record_prebuilt_sentencepiece(
    model_dir: Path, audited: dt.AuditedTokenizer, ranks_dir: Path
) -> dt.AuditedTokenizer:
    """``audited`` with the prebuilt SentencePiece model the patched extension writes from ``model_dir``'s
    tokenizer.json."""
    prebuilt = _PATCHED._sentencepiece_snapshot((model_dir / "tokenizer.json").read_bytes())
    (ranks_dir / "snapshot.spm").write_bytes(prebuilt)
    entries = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    entries[audited.snapshot] |= {
        "prebuilt_encoder": "snapshot.spm",
        "prebuilt_encoder_sha256": hashlib.sha256(prebuilt).hexdigest(),
    }
    dt.AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries))
    return dt.find_audited_tokenizer(model_dir)


@needs_patched_extension
@needs_prebuilt_sentencepiece
def test_gemmas_prebuilt_model_builds_on_a_thread_and_bakes_the_loaded_tokenizers_rows(
    gemma_snapshot, tmp_path, monkeypatch
):
    tokenizer = AutoTokenizer.from_pretrained(gemma_snapshot)
    audit = tmp_path / "audited_tokenizers.json"
    audit.write_text(
        json.dumps(dt.record_audited_tokenizer(tokenizer, gemma_snapshot, tb._equivalence_probes(tokenizer)))
    )
    monkeypatch.setattr(dt, "AUDITED_TOKENIZERS_FILE", audit)
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", tmp_path)
    audited = _record_prebuilt_sentencepiece(gemma_snapshot, dt.find_audited_tokenizer(gemma_snapshot), tmp_path)
    assert audited.ranks is None and audited.prebuilt_encoder == "snapshot.spm"
    from_json = _PATCHED.load_hf_json((gemma_snapshot / "tokenizer.json").read_bytes())
    path = str(tmp_path / "snapshot.spm")
    read = _PATCHED.SentencePieceTokenizer.from_sentencepiece_snapshot(path)
    assert read._state_digest() == from_json._state_digest()
    assert _steps_inside(lambda: _PATCHED.SentencePieceTokenizer.from_sentencepiece_snapshot(path)) > 0
    assert tb.audited_gigatoken_builds_on_a_thread(audited)
    monkeypatch.setattr(tb, "_json_backend", _no_json_build)
    native = tb.start_audited_gigatoken(str(gemma_snapshot), audited).result()
    assert isinstance(native, _PATCHED.SentencePieceTokenizer)
    rng = np.random.default_rng(0)
    words = np.array(
        ["alpha", "beta", "  gamma", "δέλτα", "12345", "🚀", "<start_of_turn>", "\n\n", "fox.", "a>  </b"]
    )
    texts = [text for text in TEXTS if text] + [" ".join(rng.choice(words, size=n)) for n in (600_000, 3)]
    eos_id = tokenizer.eos_token_id
    rows = tb.audited_gigatoken_encoder(tokenizer, native).encode_strings_with_eos(pa.array(texts), eos_id, 4)
    assert rows.to_pylist() == [ids + [eos_id] for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


class _PrebuiltSentencePieceReader(_SentencePiece):
    """A stand-in SentencePieceTokenizer class of a patched extension that reads a prebuilt SentencePiece model."""

    @staticmethod
    def from_sentencepiece_snapshot(path):
        return ("prebuilt sentencepiece", Path(path).read_bytes())


def test_a_prebuilt_encoder_is_read_by_the_reader_of_its_kind(snapshot, audited, tmp_path, monkeypatch):
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", tmp_path)
    reading = types.SimpleNamespace(
        load_hf_json=lambda data: ("built", data),
        BPETokenizer=_PrebuiltReader,
        SentencePieceTokenizer=_PrebuiltSentencePieceReader,
    )
    from_json = ("built", (snapshot / "tokenizer.json").read_bytes())
    for content, read in (
        (b"HALOBPE1 bpe", ("prebuilt", b"HALOBPE1 bpe")),
        (b"HALOSPM1 spm", ("prebuilt sentencepiece", b"HALOSPM1 spm")),
        (b"HALOXXX1 unknown", from_json),
    ):
        (tmp_path / "snapshot.prebuilt").write_bytes(content)
        recorded = dataclasses.replace(
            audited, prebuilt_encoder="snapshot.prebuilt", prebuilt_encoder_sha256=hashlib.sha256(content).hexdigest()
        )
        assert tb._audited_backend(str(snapshot), recorded, reading) == read, content
    # An extension that reads byte-level files only leaves a SentencePiece file to the tokenizer.json.
    (tmp_path / "snapshot.prebuilt").write_bytes(b"HALOSPM1 spm")
    digest = hashlib.sha256(b"HALOSPM1 spm").hexdigest()
    recorded = dataclasses.replace(audited, prebuilt_encoder="snapshot.prebuilt", prebuilt_encoder_sha256=digest)
    bpe_only = types.SimpleNamespace(**vars(_extension(eos_pass=True)), BPETokenizer=_PrebuiltReader)
    assert tb._audited_backend(str(snapshot), recorded, bpe_only) == from_json


def _audit_script() -> types.ModuleType:
    path = Path(__file__).parents[3] / "scripts" / "before_training" / "audit_tokenizer.py"
    spec = importlib.util.spec_from_file_location("audit_tokenizer_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_patched_extension
@needs_prebuilt_encoder
def test_the_audit_writes_the_prebuilt_encoder_of_the_tokenizer_json_build(snapshot):
    extension = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    prebuilt, rebuilt = _audit_script()._prebuilt_encoder(str(snapshot))
    from_json = extension.load_hf_json((snapshot / "tokenizer.json").read_bytes())
    assert prebuilt[:8] == b"HALOBPE1" and prebuilt == from_json._bpe_snapshot()
    assert rebuilt._seed_state_digest() == from_json._seed_state_digest()


@needs_patched_extension
@needs_prebuilt_sentencepiece
def test_the_audit_writes_the_prebuilt_model_of_a_sentencepiece_tokenizer_json(gemma_snapshot):
    prebuilt, rebuilt = _audit_script()._prebuilt_encoder(str(gemma_snapshot))
    data = (gemma_snapshot / "tokenizer.json").read_bytes()
    assert prebuilt[:8] == b"HALOSPM1" and prebuilt == _PATCHED._sentencepiece_snapshot(data)
    assert rebuilt._state_digest() == _PATCHED.load_hf_json(data)._state_digest()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
