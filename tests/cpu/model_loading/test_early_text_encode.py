"""An early text encode holds the file mapping its column was decoded from until the bake takes it, and no longer."""

import gc
import mmap
import os
import weakref

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources import loading
from halo.data.sources.loading import load_local_parquet
from halo.model_loading import early_text_encode
from halo.model_loading.early_text_encode import EarlyTextEncode

COLUMN = pa.chunked_array([pa.array(["a", "bb"])])
ROWS = pa.chunked_array([pa.array([[1, 0], [2, 0]])])
NATIVE = object()


class _Mapping:
    """Stands in for a file mapping: anything a weak reference can watch."""


@pytest.fixture(autouse=True)
def no_offered_encodes(monkeypatch):
    """Each test starts with no early encode offered and no decode prefetched, and leaves none behind."""
    monkeypatch.setattr(early_text_encode, "offered_encodes", {})
    monkeypatch.setattr(loading, "_prefetched", {})


def _encode() -> EarlyTextEncode:
    return EarlyTextEncode("text", lambda: NATIVE, 0, lambda _: ROWS)


def _started() -> tuple[EarlyTextEncode, weakref.ref]:
    """An encode started on ``COLUMN`` in memory, holding a mapping nothing else references."""
    encode, mapping = _encode(), _Mapping()
    encode.start(None, COLUMN, [mapping])
    return encode, weakref.ref(mapping)


def _join_release(encode: EarlyTextEncode) -> None:
    """Wait for the thread a take released the held mapping on, if it started one."""
    if encode._releaser is not None:
        encode._releaser.join()


def test_the_mapping_is_held_until_the_take_and_released_after():
    encode, mapping = _started()
    assert mapping() is not None
    assert encode.take(None, COLUMN, NATIVE, 0) is ROWS
    assert encode._releaser is not None, "the take did not release the mapping on a thread"
    _join_release(encode)
    assert mapping() is None


@pytest.mark.parametrize(
    "take",
    [
        lambda encode: encode.take("one.arrow", COLUMN, NATIVE, 0),
        lambda encode: encode.take(None, pa.chunked_array([pa.array(["a", "bb"])]), NATIVE, 0),
        lambda encode: encode.take(None, COLUMN, object(), 0),
        lambda encode: encode.take(None, COLUMN, NATIVE, 1),
    ],
    ids=["other-file", "other-buffers", "other-encoder", "other-eos"],
)
def test_a_declined_take_releases_the_mapping(take):
    encode, mapping = _started()
    assert take(encode) is None
    _join_release(encode)
    assert mapping() is None


def test_a_withdrawn_or_untaken_encode_releases_the_mapping():
    withdrawn, withdrawn_mapping = _started()
    untaken, untaken_mapping = _started()
    early_text_encode.offer_early_text_encode(withdrawn)
    early_text_encode.withdraw_early_text_encode("text")
    assert withdrawn_mapping() is None and "text" not in early_text_encode.offered_encodes
    early_text_encode.offer_early_text_encode(untaken)
    early_text_encode.release_early_text_encode_holds()
    assert untaken_mapping() is None


@pytest.fixture
def windowed_parquet(tmp_path, monkeypatch) -> str:
    """A one-row-group file whose text column the loader decodes in windows over a mapping of the file."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(loading, "_WINDOWED_COLUMN_BYTES", 0)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 4)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    path = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"text": ["Hello world.", "", "Ünïcodé 🚀"] * 400, "n": range(1200)}), path)
    return str(path)


@pytest.fixture(params=["populated", "pyarrow"])
def mapping_kind(request, monkeypatch) -> list[tuple[int, int, int]]:
    """The load maps the file one way: ``populated`` with mmap's ``MAP_POPULATE`` (given a no-op stand-in where the
    platform has none, as on macOS), or ``pyarrow`` (``pa.memory_map``, as where mmap has no ``MAP_POPULATE``). Gives
    the (length, flags, prot) of each mmap the load makes."""
    if request.param == "pyarrow":
        monkeypatch.delattr(mmap, "MAP_POPULATE", raising=False)
    elif not hasattr(mmap, "MAP_POPULATE"):
        monkeypatch.setattr(mmap, "MAP_POPULATE", 0, raising=False)
    calls: list[tuple[int, int, int]] = []
    real = mmap.mmap

    def recording(fileno, length, *args, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE, **kwargs):
        calls.append((length, flags, prot))
        return real(fileno, length, *args, flags=flags, prot=prot, **kwargs)

    monkeypatch.setattr(mmap, "mmap", recording)
    return calls


def _held_mappings(encode: EarlyTextEncode, path: str) -> list[weakref.ref]:
    """Weak references to what ``encode`` holds, checked to be one mapping of the whole file at ``path``."""
    assert [type(held) for held in encode._held] == [pa.Buffer]
    assert encode._held[0].size == os.path.getsize(path)
    return [weakref.ref(held) for held in encode._held]


@pytest.mark.parametrize("prefetch", [False, True])
def test_the_load_hands_the_mapping_to_the_encode_and_the_take_releases_it(windowed_parquet, mapping_kind, prefetch):
    if prefetch:
        loading.prefetch_local_parquet(windowed_parquet)
    encode = _encode()
    early_text_encode.offer_early_text_encode(encode)
    dataset = load_local_parquet(windowed_parquet)["train"]
    assert dataset.cache_files == [], "the load did not keep the table in memory"
    mappings = _held_mappings(encode, windowed_parquet)
    assert all(mapping() is not None for mapping in mappings)
    rows = encode.take(None, dataset.data.table.column("text"), NATIVE, 0)
    assert rows is ROWS if prefetch else rows.equals(ROWS)  # a decode in this load feeds its one piece
    _join_release(encode)
    assert all(mapping() is None for mapping in mappings)


def test_a_take_declined_after_the_load_releases_the_mapping(windowed_parquet):
    encode = _encode()
    early_text_encode.offer_early_text_encode(encode)
    dataset = load_local_parquet(windowed_parquet)["train"]
    mappings = _held_mappings(encode, windowed_parquet)
    assert encode.take(None, dataset.data.table.column("text"), object(), 0) is None
    _join_release(encode)
    assert all(mapping() is None for mapping in mappings)


def test_a_prefetch_with_no_encode_offered_holds_no_mapping(windowed_parquet):
    loading.prefetch_local_parquet(windowed_parquet)
    ((_, future),) = loading._prefetched.values()
    group, hold = future.result()
    assert group.num_rows == 1200 and hold == []
    dataset = load_local_parquet(windowed_parquet)["train"]  # nothing offered: the cache-file path
    assert dataset.cache_files and not loading._prefetched


def test_the_mapping_is_populated_where_mmap_can(windowed_parquet, mapping_kind):
    hold: list[pa.Buffer] = []
    parquet = pq.ParquetFile(windowed_parquet)
    group = loading._read_row_group(windowed_parquet, parquet, 0, hold=hold)
    assert group.equals(parquet.read_row_group(0))
    assert [type(held) for held in hold] == [pa.Buffer] and hold[0].size == os.path.getsize(windowed_parquet)
    if not hasattr(mmap, "MAP_POPULATE"):
        assert mapping_kind == [], "mapped with mmap where it has no MAP_POPULATE"
        return
    ((length, flags, prot),) = mapping_kind
    assert length == 0 and prot == mmap.PROT_READ
    assert flags == mmap.MAP_SHARED | mmap.MAP_POPULATE
    mapping = weakref.ref(hold[0])
    hold.clear()
    assert mapping() is None, "the populated mapping outlived the last buffer over it"


def test_both_mappings_give_the_same_table(windowed_parquet, monkeypatch):
    parquet = pq.ParquetFile(windowed_parquet)
    populated = loading._read_row_group(windowed_parquet, parquet, 0)
    if not hasattr(mmap, "MAP_POPULATE"):
        monkeypatch.setattr(mmap, "MAP_POPULATE", 0, raising=False)
        populated = loading._read_row_group(windowed_parquet, parquet, 0)
    monkeypatch.delattr(mmap, "MAP_POPULATE")
    by_pyarrow = loading._read_row_group(windowed_parquet, parquet, 0)
    assert populated.equals(by_pyarrow) and populated.equals(parquet.read_row_group(0))


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="no /dev/fd to count descriptors in")
def test_the_load_leaves_no_file_descriptor_open(windowed_parquet, mapping_kind):
    parquet = pq.ParquetFile(windowed_parquet)
    loading._read_row_group(windowed_parquet, parquet, 0)  # pyarrow's own lazily opened descriptors, once
    gc.collect()
    before = len(os.listdir("/dev/fd"))
    hold: list[pa.Buffer] = []
    for _ in range(3):
        loading._read_row_group(windowed_parquet, parquet, 0, hold=hold)
    hold.clear()
    gc.collect()
    assert len(os.listdir("/dev/fd")) == before


PIECES = [pa.array(["a", "bb"]), pa.array(["ccc"]), pa.array(["d", "", "e"])]


def _lengths(column: pa.ChunkedArray) -> pa.Array:
    return pa.array([[len(text)] for text in column.to_pylist()])


def _fed() -> EarlyTextEncode:
    """An encode fed ``PIECES`` in order, each piece encoded to its lengths."""
    encode = EarlyTextEncode("text", lambda: NATIVE, 0, lambda column: pa.chunked_array([_lengths(column)]))
    for piece in PIECES:
        encode.feed(piece)
    return encode


def test_fed_pieces_encode_to_the_rows_of_the_whole_column_in_order():
    encode, column = _fed(), pa.chunked_array(PIECES)
    encode.start(None, column)
    assert encode.take(None, column, NATIVE, 0).to_pylist() == [[1], [2], [3], [1], [0], [1]]


@pytest.mark.parametrize(
    "column",
    [
        pa.chunked_array([pa.array(["a", "bb", "ccc", "d", "", "e"])]),  # the same text over other buffers
        pa.chunked_array(PIECES[:2]),  # a piece missing
    ],
)
def test_fed_rows_are_declined_for_a_column_that_is_not_the_pieces(column):
    encode = _fed()
    encode.start(None, column)
    assert encode.take(None, column, NATIVE, 0) is None


def test_fed_rows_are_declined_for_a_column_read_from_a_file():
    encode, column = _fed(), pa.chunked_array(PIECES)
    encode.start("cache.arrow", column)
    assert encode.take("cache.arrow", column, NATIVE, 0) is None


def test_a_failed_piece_declines_the_whole_feed():
    def encode_or_fail(column: pa.ChunkedArray) -> pa.ChunkedArray:
        if column.to_pylist() == ["ccc"]:
            raise RuntimeError("encoder failed")
        return pa.chunked_array([_lengths(column)])

    encode, column = EarlyTextEncode("text", lambda: NATIVE, 0, encode_or_fail), pa.chunked_array(PIECES)
    for piece in PIECES:
        encode.feed(piece)
    encode.start(None, column)
    assert encode.take(None, column, NATIVE, 0) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
