"""The windowed Parquet string-column decode returns what pyarrow's own reader returns, or declines."""

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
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
    monkeypatch.setattr(parquet_windows, "native_extension", lambda: None)  # count pyarrow's windows
    decoded = []
    original = parquet_windows._decode_window
    monkeypatch.setattr(parquet_windows, "_decode_window", lambda *a: decoded.append(1) or original(*a))
    source = pa.memory_map(str(path)).read_buffer()
    got = read_string_column_in_windows(source, parquet, 0, 0, threads=threads, window_rows=window_rows)
    assert len(decoded) == windows
    assert got.equals(parquet.read_row_group(0).column("text"))


native_decode = getattr(parquet_windows.native_extension(), "_decode_string_pages", None)
needs_native_decode = pytest.mark.skipif(native_decode is None, reason="Halo's gigatoken extension does not load here")


@needs_native_decode
@pytest.mark.parametrize("compression", ["snappy", "zstd", "none"])
@pytest.mark.parametrize("dictionary", [True, False])
@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("nulls", [True, False])
@pytest.mark.parametrize("required", [True, False])
def test_the_extension_decodes_the_chunks_it_takes_as_the_reader_does(
    tmp_path, monkeypatch, compression, dictionary, version, nulls, required
):
    if required and nulls:
        return
    path = tmp_path / "t.parquet"
    field = pa.field("text", pa.string(), nullable=not required)
    table = pa.table({"text": pa.array(_texts(20000, nulls), pa.string())}, schema=pa.schema([field]))
    pq.write_table(
        table,
        path,
        compression=compression,
        use_dictionary=dictionary,
        dictionary_pagesize_limit=4096,  # the dictionary fills early and the writer falls back to PLAIN pages
        data_page_version=version,
        data_page_size=4096,
    )
    parquet = pq.ParquetFile(path)
    taken = []
    real = parquet_windows._native_decode
    monkeypatch.setattr(parquet_windows, "_native_decode", lambda *a: taken.append(real(*a)) or taken[-1])
    source = pa.memory_map(str(path)).read_buffer()
    got = read_string_column_in_windows(source, parquet, 0, 0, threads=4, window_rows=500)
    assert got.equals(parquet.read_row_group(0).column("text"))
    assert (taken[0] is not None) == (compression != "zstd" and version == "1.0" and not nulls)


@needs_native_decode
def test_the_extension_declines_pages_that_are_not_what_their_headers_say():
    def page(*values):
        return b"".join(len(value).to_bytes(4, "little") + value for value in values)

    def decode(body, rows, kind=1):
        data = np.frombuffer(body, np.uint8)
        return native_decode(data, np.array([kind, 0, len(body), len(body), rows], np.int64), 0, False)

    offsets, values = decode(page(b"ok", b"", "日本".encode()), 3)
    assert offsets.tolist() == [0, 2, 2, 8] and bytes(values) == "ok日本".encode()
    assert decode(page(b"ok", b"\xff"), 2) is None  # not UTF-8
    assert decode(page(b"ok"), 2) is None  # fewer values than the header counts
    assert decode(page(b"ok", b"no"), 1) is None  # bytes past the counted values
    assert decode(page(b"ok")[:-1], 1) is None  # truncated
    assert decode(page(b"ok"), 1, kind=0) is None  # a dictionary page with no data pages
    assert native_decode(np.zeros(4, np.uint8), np.array([1, 0, 4, 4, 1], np.int64), 7, False) is None  # codec


@needs_native_decode
@pytest.mark.parametrize(("pieces", "dictionary", "expected"), [(3, False, 3), (1, False, 1), (3, True, 3)])
def test_the_extension_hands_over_each_piece_as_it_decodes(tmp_path, monkeypatch, pieces, dictionary, expected):
    monkeypatch.setenv("HALO_DECODE_PIECES", str(pieces))
    path = tmp_path / "t.parquet"
    pq.write_table(
        pa.table({"text": pa.array(_texts(20000, False), pa.string())}),
        path,
        use_dictionary=dictionary,
        dictionary_pagesize_limit=4096,  # dictionary pages first, then PLAIN pages: some runs read the dictionary
        data_page_size=4096,
    )
    parquet = pq.ParquetFile(path)
    source = pa.memory_map(str(path)).read_buffer()
    fed = []
    got = read_string_column_in_windows(source, parquet, 0, 0, threads=4, on_piece=fed.append)
    assert got.equals(parquet.read_row_group(0).column("text"))
    assert len(fed) == got.num_chunks == expected
    for piece, chunk in zip(fed, got.chunks, strict=True):  # the arrays handed over are the result's, in order
        assert [b.address for b in piece.buffers() if b] == [b.address for b in chunk.buffers() if b]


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
