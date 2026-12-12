"""The spawned gigatoken process encodes a text bake exactly as this process would, or declines and leaves it here."""

import os
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_local_parquet
from halo.model_loading import gigatoken_process as gp
from halo.model_loading import tokenizer_backend as tb
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

pytestmark = pytest.mark.skipif(gp.gigatoken is None, reason="the gigatoken extra is not installed")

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


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE", raising=False)
    texts = [f"{TEXTS[index % len(TEXTS)]} {index}" for index in range(400)] + ["", None, "last"]
    path = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": pa.array(texts, pa.string())}), path, row_group_size=150)
    return load_local_parquet(str(path))["train"]


def _config() -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        text_field="text",
        append_eos=True,
        max_length=64,
        num_proc=1,
        pack_sequences=True,
        packing_strategy="bfd",
    )


def _exited(process: gp.GigatokenProcess) -> bool:
    try:
        process.child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        return False
    return True


@pytest.mark.parametrize("texts", [["a", "bb", "ccc"], ["a", "", "ccc"], ["a", None, "ccc"], [], ["", ""], ["only"]])
@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_kept_strings_drops_exactly_the_null_and_empty_documents(texts, kind):
    column = pa.chunked_array([pa.array(["x", *texts], kind)[1:]], type=kind)  # sliced: a nonzero offset
    assert gp.kept_strings(column).to_pylist() == [text for text in texts if text]


@pytest.mark.parametrize("limit", [5, 6])
def test_kept_strings_widens_a_column_past_the_string_array_limit(monkeypatch, limit):
    # Three chunks, the middle one sliced, holding 6 bytes of text: one int32-offset array cannot take more than the
    # limit, so a column past it must come back as large_string with the same documents.
    column = pa.chunked_array([pa.array(["ab", ""]), pa.array(["x", "cd", None])[1:], pa.array(["ef"])])
    monkeypatch.setattr(gp, "STRING_ARRAY_TEXT_LIMIT", limit)
    kept = gp.kept_strings(column)
    assert kept.to_pylist() == ["ab", "cd", "ef"]
    assert kept.type == (pa.large_string() if limit < 6 else pa.string())


@pytest.mark.parametrize("preset", [None, "4096"])
def test_the_process_heap_is_padded_unless_the_environment_says_otherwise(monkeypatch, preset):
    if preset is None:
        monkeypatch.delenv("MALLOC_TOP_PAD_", raising=False)
    else:
        monkeypatch.setenv("MALLOC_TOP_PAD_", preset)
    monkeypatch.delenv("MALLOC_TRIM_THRESHOLD_", raising=False)
    seen = {}

    def popen(args, **kwargs):
        seen.update(kwargs["env"])
        raise OSError("not started")

    monkeypatch.setattr(gp.subprocess, "Popen", popen)
    with pytest.raises(OSError):
        gp.GigatokenProcess.start("unused")
    assert seen["MALLOC_TOP_PAD_"] == (preset or str(256 << 20))
    assert seen["MALLOC_TRIM_THRESHOLD_"] == str(1 << 30)


def test_a_process_bake_writes_the_in_process_rows(tokenizer, dataset, monkeypatch):
    here = tokenize_dataset(dataset, tokenizer, _config())
    calls = []
    original = gp.GigatokenProcess.encode_file_column_with_eos
    monkeypatch.setattr(
        gp.GigatokenProcess, "encode_file_column_with_eos", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    gp.start_gigatoken_process(tokenizer.name_or_path)
    process = gp.started_processes[tokenizer.name_or_path]
    there = tokenize_dataset(dataset, tokenizer, _config())
    assert calls, "the bake did not go through the process"
    assert there.features == here.features
    assert there["input_ids"] == here["input_ids"]
    assert tokenizer.name_or_path not in gp.started_processes
    assert _exited(process)


def test_a_bake_whose_file_was_prefetched_writes_the_in_process_rows(tokenizer, dataset, monkeypatch, tmp_path):
    here = tokenize_dataset(dataset, tokenizer, _config())
    gp.start_gigatoken_process(tokenizer.name_or_path, "text")
    process = gp.started_processes[tokenizer.name_or_path]
    tb.send_gigatoken_probes(tokenizer)  # as load_tokenizer sends them, before the load offers the file
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "fresh"))  # a new cache file, offered as it is loaded
    reloaded = load_local_parquet(str(tmp_path / "texts.parquet"))["train"]
    assert process._prefetching
    calls = []
    original = gp.GigatokenProcess.encode_file_column_with_eos
    monkeypatch.setattr(
        gp.GigatokenProcess, "encode_file_column_with_eos", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    there = tokenize_dataset(reloaded, tokenizer, _config())
    assert calls, "the bake did not go through the process"
    assert there["input_ids"] == here["input_ids"]
    assert _exited(process)


@pytest.mark.parametrize("prefetched_field", ["text", "missing"])
def test_a_prefetched_column_is_still_checked_against_the_bake(tokenizer, dataset, prefetched_field):
    process = gp.GigatokenProcess.start(tokenizer.name_or_path, prefetched_field)
    try:
        path = dataset.cache_files[0]["filename"]
        process.prefetch(path)
        other = pa.chunked_array([pa.array(["not", "the", "file"])])
        assert process.encode_file_column_with_eos(path, "text", gp.column_digest(other), 7, 4) is None
        column = dataset.data.table.column("text")
        rows = process.encode_file_column_with_eos(path, "text", gp.column_digest(column), 7, 4)
        expected = tb._GigatokenBatchEncoder(tokenizer).encode_strings_with_eos(gp.kept_strings(column), 7, 4)
        assert rows.to_pylist() == expected.to_pylist()
    finally:
        process.close()
    assert _exited(process)


def test_the_process_runs_below_the_parents_priority(tokenizer):
    process = gp.GigatokenProcess.start(tokenizer.name_or_path)
    try:
        assert process.encode(["warm"]) is not None  # past start-up, where the process lowers its priority
        parent = os.getpriority(os.PRIO_PROCESS, 0)
        assert os.getpriority(os.PRIO_PROCESS, process.child.pid) == min(parent + gp._PROCESS_NICENESS, 19)
    finally:
        process.close()
    assert _exited(process)


@pytest.mark.parametrize("asked", [TEXTS[:3], TEXTS[3:]])
def test_early_probes_are_collected_by_the_next_encode(tokenizer, asked):
    process = gp.GigatokenProcess.start(tokenizer.name_or_path)
    try:
        process.send_probes(TEXTS[:3])
        want = tokenizer(asked, add_special_tokens=False)["input_ids"]
        assert process.encode(asked) == want  # the sent texts' answer, or the new texts asked after it
        assert process.encode(TEXTS) == tokenizer(TEXTS, add_special_tokens=False)["input_ids"]
    finally:
        process.close()
    assert _exited(process)


def test_a_column_that_is_not_the_files_is_declined(tokenizer, dataset):
    process = gp.GigatokenProcess.start(tokenizer.name_or_path)
    try:
        path = dataset.cache_files[0]["filename"]
        other = pa.chunked_array([pa.array(["not", "the", "file"])])
        assert process.encode_file_column_with_eos(path, "text", gp.column_digest(other), 7, 4) is None
        column = dataset.data.table.column("text")
        rows = process.encode_file_column_with_eos(path, "text", gp.column_digest(column), 7, 4)
        expected = tb._GigatokenBatchEncoder(tokenizer).encode_strings_with_eos(gp.kept_strings(column), 7, 4)
        assert rows.to_pylist() == expected.to_pylist()
    finally:
        process.close()
    assert _exited(process)


def test_a_process_that_diverges_is_closed_and_the_encode_stays_here(tokenizer, monkeypatch):
    monkeypatch.delenv("HALO_NATIVE_TEXT_ENCODE", raising=False)
    gp.start_gigatoken_process(tokenizer.name_or_path)
    process = gp.started_processes[tokenizer.name_or_path]
    monkeypatch.setattr(gp.GigatokenProcess, "encode", lambda self, texts: [[0] for _ in texts])
    encode = tb.build_batch_encoder(tokenizer)
    assert isinstance(encode, tb._GigatokenBatchEncoder) and encode._process is None
    assert _exited(process)
    assert encode(TEXTS) == tokenizer(TEXTS, add_special_tokens=False, truncation=False)["input_ids"]


def test_a_process_that_cannot_load_its_tokenizer_answers_none(tmp_path):
    process = gp.GigatokenProcess.start(str(tmp_path / "missing"))
    try:
        assert process.encode(["text"]) is None
    finally:
        process.close()
    assert _exited(process)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
