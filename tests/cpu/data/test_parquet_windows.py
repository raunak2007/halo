"""The windowed Parquet string-column decode returns what pyarrow's own reader returns, or declines."""

import random
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources import loading, parquet_windows
from halo.data.sources.parquet_windows import read_string_column_in_windows


def _texts(rows, nulls):
    rng = random.Random(rows)
    words = ["tokens", "naïve", "日本語", "", "a" * 300, "the quick brown fox", "\n\t"]
    return [
        None if nulls and index % 7 == 3 else " ".join(rng.choices(words, k=rng.randint(0, 40)))
        for index in range(rows)
    ]


@pytest.mark.parametrize("compression", ["snappy", "zstd", "none"])
@pytest.mark.parametrize("dictionary", [True, False])
@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("nulls", [True, False])
def test_windows_decode_to_the_column(tmp_path, compression, dictionary, version, nulls):
    path = tmp_path / "t.parquet"
    table = pa.table({"id": pa.array(range(20000)), "text": pa.array(_texts(20000, nulls), pa.string())})
    pq.write_table(
        table,
        path,
        compression=compression,
        use_dictionary=dictionary,
        data_page_version=version,
        data_page_size=4096,
        row_group_size=12000,
    )
    parquet = pq.ParquetFile(path)
    source = pa.memory_map(str(path)).read_buffer()
    for group in range(parquet.num_row_groups):
        expected = parquet.read_row_group(group).column("text")
        got = read_string_column_in_windows(source, parquet, group, 1, threads=4, window_rows=500)
        assert got.num_chunks > 1 if nulls else got.num_chunks == 1  # null-free windows are joined into one
        assert got.equals(expected)


@pytest.mark.parametrize("texts", [["", ""], ["a", "", "bc"], [], ["x" * 5000]])
def test_concatenation_keeps_empty_and_sliced_windows(texts):
    arrays = [pa.array(["drop", *texts, "end"], pa.string())[1:], pa.array([], pa.string()), pa.array(["", "z"])]
    with ThreadPoolExecutor(2) as pool:
        joined = parquet_windows._concatenate(arrays, pool)
    assert joined.to_pylist() == [*texts, "end", "", "z"]
    with ThreadPoolExecutor(2) as pool:
        assert parquet_windows._concatenate([pa.array(["a", None])], pool) is None


@pytest.mark.parametrize(("threads", "window_rows", "windows"), [(4, 500, 24), (4, 1500, 8), (3, 20000, 3)])
def test_windows_come_in_whole_rounds_of_the_threads(tmp_path, monkeypatch, threads, window_rows, windows):
    path = tmp_path / "t.parquet"
    table = pa.table({"text": pa.array(_texts(12000, False), pa.string())})
    pq.write_table(table, path, use_dictionary=False, data_page_size=1024, write_batch_size=50, row_group_size=12000)
    parquet = pq.ParquetFile(path)
    decoded = []
    original = parquet_windows._decode_window
    monkeypatch.setattr(parquet_windows, "_decode_window", lambda *a: decoded.append(1) or original(*a))
    source = pa.memory_map(str(path)).read_buffer()
    got = read_string_column_in_windows(source, parquet, 0, 0, threads=threads, window_rows=window_rows)
    assert len(decoded) == windows
    assert got.equals(parquet.read_row_group(0).column("text"))


def test_a_non_string_or_nested_column_is_declined(tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"n": [1, 2], "l": [["a"], ["b", "c"]]}), path)
    parquet = pq.ParquetFile(path)
    source = pa.memory_map(str(path)).read_buffer()
    for leaf in range(parquet.metadata.num_columns):
        with pytest.raises(ValueError):
            read_string_column_in_windows(source, parquet, 0, leaf, threads=2)


def test_the_loader_reads_large_text_in_windows_as_the_reader_does(tmp_path, monkeypatch):
    monkeypatch.setattr(loading, "_WINDOWED_COLUMN_BYTES", 0)
    calls = []
    real = loading.read_string_column_in_windows
    monkeypatch.setattr(loading, "read_string_column_in_windows", lambda *a, **k: calls.append(1) or real(*a, **k))
    path = tmp_path / "t.parquet"
    table = pa.table({"text": pa.array(_texts(9000, True), pa.string()), "score": pa.array([0.5] * 9000)})
    pq.write_table(table, path, data_page_size=2048, row_group_size=4000)
    parquet = pq.ParquetFile(path)
    for group in range(parquet.num_row_groups):
        assert loading._read_row_group(str(path), parquet, group).equals(parquet.read_row_group(group))
    assert calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
