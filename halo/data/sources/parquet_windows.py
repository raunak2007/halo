"""Decode one large flat string column chunk of a Parquet file on several threads.

pyarrow decodes a column chunk on one thread. This cuts the chunk into windows of whole pages, gives each a one-column
footer of its own and has pyarrow's reader decode the windows in parallel; anything it does not recognize raises
``ValueError`` and the caller reads the column the ordinary way."""

from __future__ import annotations

import struct
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.env import env_int
from halo.model_loading.patched_gigatoken import native_extension

# Thrift compact protocol field types.
_I32, _I64, _BINARY, _LIST, _STRUCT = 5, 6, 8, 9, 12
# parquet.thrift enums.
_PAGE_DATA, _PAGE_DICTIONARY, _PAGE_DATA_V2 = 0, 2, 3
_BYTE_ARRAY = 6
_CONVERTED_UTF8 = 0
_REQUIRED, _OPTIONAL = 0, 1
_DICTIONARY_ENCODINGS = {2, 8}  # PLAIN_DICTIONARY, RLE_DICTIONARY
_ENCODINGS = {
    "PLAIN": 0,
    "PLAIN_DICTIONARY": 2,
    "RLE": 3,
    "BIT_PACKED": 4,
    "DELTA_BINARY_PACKED": 5,
    "DELTA_LENGTH_BYTE_ARRAY": 6,
    "DELTA_BYTE_ARRAY": 7,
    "RLE_DICTIONARY": 8,
    "BYTE_STREAM_SPLIT": 9,
}
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1, "GZIP": 2, "LZO": 3, "BROTLI": 4, "LZ4": 5, "ZSTD": 6, "LZ4_RAW": 7}


@dataclass(frozen=True, slots=True)
class _Page:
    start: int  # the page header's first byte
    end: int  # one past the page's last byte
    rows: int
    encoding: int
    kind: int = _PAGE_DATA  # the page type
    payload: int = 0  # the page's first byte past its header
    uncompressed: int = 0  # the page's size once decompressed
    values: int = 0  # the dictionary page's entries; a data page's rows
    level_encoding: int = 3  # a v1 data page's definition-level encoding (RLE)


def _varint(view: memoryview, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if at >= len(view) or shift > 63:
            raise ValueError("truncated or oversized compact integer")
        byte = view[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def _zigzag(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def _skip_or_read(view: memoryview, at: int, kind: int, depth: int) -> tuple[object, int]:
    """One compact value: integers and structs are decoded, the rest skipped (returned as None)."""
    if kind in (1, 2):  # boolean true / false, held in the type nibble
        return kind == 1, at
    if kind == 3:  # byte
        return None, at + 1
    if kind in (4, 5, 6):  # i16, i32, i64
        value, at = _varint(view, at)
        return _zigzag(value), at
    if kind == 7:  # double
        return None, at + 8
    if kind == _BINARY:
        size, at = _varint(view, at)
        return None, at + size
    if kind in (_LIST, 10):  # list, set
        header = view[at]
        at += 1
        size, element = header >> 4, header & 0x0F
        if size == 15:
            size, at = _varint(view, at)
        for _ in range(size):
            _, at = _skip_or_read(view, at, element, depth + 1)
        return None, at
    if kind == 11:  # map
        size, at = _varint(view, at)
        if size:
            kinds = view[at]
            at += 1
            for _ in range(size):
                _, at = _skip_or_read(view, at, kinds >> 4, depth + 1)
                _, at = _skip_or_read(view, at, kinds & 0x0F, depth + 1)
        return None, at
    if kind == _STRUCT:
        return _struct(view, at, depth + 1)
    raise ValueError(f"unknown compact type {kind}")


def _struct(view: memoryview, at: int, depth: int = 0) -> tuple[dict[int, object], int]:
    if depth > 8:
        raise ValueError("page header nested too deeply")
    fields: dict[int, object] = {}
    field = 0
    while True:
        if at >= len(view):
            raise ValueError("truncated page header")
        header = view[at]
        at += 1
        if header == 0:
            return fields, at
        delta, kind = header >> 4, header & 0x0F
        if delta:
            field += delta
        else:
            raw, at = _varint(view, at)
            field = _zigzag(raw)
        fields[field], at = _skip_or_read(view, at, kind, depth)


def _pages(view: memoryview, column: pq.ColumnChunkMetaData) -> tuple[_Page | None, list[_Page]]:
    """The chunk's dictionary page, if any, and its data pages, each checked to hold whole rows."""
    first = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
    end = first + column.total_compressed_size
    if not 4 <= first < end <= len(view):
        raise ValueError("column chunk outside the file")
    at, dictionary, pages = first, None, []
    while at < end:
        header, payload = _struct(view, at)
        compressed = header.get(3)
        if not isinstance(compressed, int) or compressed < 0 or payload + compressed > end:
            raise ValueError("page outside its column chunk")
        kind = header.get(1)
        if kind == _PAGE_DICTIONARY:
            if dictionary is not None or pages:
                raise ValueError("dictionary page after data pages")
            entries = header.get(7)
            dictionary = _Page(
                at,
                payload + compressed,
                0,
                entries.get(2, 0) if isinstance(entries, dict) else -1,
                kind,
                payload,
                header.get(2, -1),
                entries.get(1, -1) if isinstance(entries, dict) else -1,
            )
        elif kind == _PAGE_DATA:
            body = header.get(5)
            if not isinstance(body, dict) or not isinstance(body.get(1), int) or body[1] <= 0:
                raise ValueError("data page without a value count")
            pages.append(
                _Page(
                    at,
                    payload + compressed,
                    body[1],
                    body.get(2, 0),
                    kind,
                    payload,
                    header.get(2, -1),
                    body[1],
                    body.get(3, -1),
                )
            )
        elif kind == _PAGE_DATA_V2:
            body = header.get(8)
            if not isinstance(body, dict) or body.get(3) != body.get(1) or not body.get(3):
                raise ValueError("data page v2 whose values are not whole rows")
            pages.append(
                _Page(at, payload + compressed, body[3], body.get(4, 0), kind, payload, header.get(2, -1), body[3])
            )
        else:
            raise ValueError(f"page type {kind} in a column chunk")
        at = payload + compressed
    if sum(page.rows for page in pages) != column.num_values or column.has_dictionary_page != (dictionary is not None):
        raise ValueError("pages disagree with the column chunk's metadata")
    return dictionary, pages


# Compact-protocol writers for the window's footer.
def _w_varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _w_int(value: int) -> bytes:
    return _w_varint((value << 1) ^ (value >> 63))


def _w_binary(data: bytes) -> bytes:
    return _w_varint(len(data)) + data


def _w_list(kind: int, items: list[bytes]) -> bytes:
    head = bytes([(min(len(items), 15) << 4) | kind])
    return head + (_w_varint(len(items)) if len(items) >= 15 else b"") + b"".join(items)


def _w_struct(*fields: tuple[int, int, bytes]) -> bytes:
    out, last = bytearray(), 0
    for number, kind, payload in fields:
        if not 0 < number - last < 16:
            raise ValueError("footer fields out of order")
        out.append(((number - last) << 4) | kind)
        out += payload
        last = number
    out.append(0)
    return bytes(out)


def _footer(
    column: pq.ColumnChunkMetaData,
    name: bytes,
    nullable: bool,
    rows: int,
    data_offset: int,
    size: int,
    dictionary_offset: int | None,
) -> bytes:
    """The compact-protocol footer of a one-column, one-row-group Parquet file whose column chunk spans ``size``
    bytes from ``dictionary_offset`` (if any, else ``data_offset``), its data pages starting at ``data_offset``."""
    encodings = [_w_int(_ENCODINGS[encoding]) for encoding in column.encodings]
    first = data_offset if dictionary_offset is None else dictionary_offset
    meta = [
        (1, _I32, _w_int(_BYTE_ARRAY)),
        (2, _LIST, _w_list(_I32, encodings)),
        (3, _LIST, _w_list(_BINARY, [_w_binary(name)])),
        (4, _I32, _w_int(_CODECS[column.compression])),
        (5, _I64, _w_int(rows)),
        # An estimate: readers use the uncompressed size only to size buffers.
        (6, _I64, _w_int(max(size, column.total_uncompressed_size // max(1, column.num_values) * rows))),
        (7, _I64, _w_int(size)),
        (9, _I64, _w_int(data_offset)),
    ]
    if dictionary_offset is not None:
        meta.append((11, _I64, _w_int(dictionary_offset)))
    chunk = _w_struct((2, _I64, _w_int(first)), (3, _STRUCT, _w_struct(*meta)))
    group = _w_struct((1, _LIST, _w_list(_STRUCT, [chunk])), (2, _I64, _w_int(size)), (3, _I64, _w_int(rows)))
    schema = _w_list(
        _STRUCT,
        [
            _w_struct((4, _BINARY, _w_binary(b"schema")), (5, _I32, _w_int(1))),
            _w_struct(
                (1, _I32, _w_int(_BYTE_ARRAY)),
                (3, _I32, _w_int(_OPTIONAL if nullable else _REQUIRED)),
                (4, _BINARY, _w_binary(name)),
                (6, _I32, _w_int(_CONVERTED_UTF8)),
            ),
        ],
    )
    return _w_struct(
        (1, _I32, _w_int(1)), (2, _LIST, schema), (3, _I64, _w_int(rows)), (4, _LIST, _w_list(_STRUCT, [group]))
    )


def _decode_window(
    source: pa.Buffer,
    view: memoryview,
    column: pq.ColumnChunkMetaData,
    name: bytes,
    nullable: bool,
    dictionary: _Page | None,
    pages: list[_Page],
    field: pa.Field,
) -> pa.Array:
    """One window of pages, decoded by pyarrow's reader. A window that does not need the dictionary page reads in
    place from ``source``, the whole file, through a footer of its own; one that does is copied behind the
    dictionary page into a small file of its own, as a column chunk's pages must be contiguous."""
    rows = sum(page.rows for page in pages)
    if not any(page.encoding in _DICTIONARY_ENCODINGS for page in pages):
        size = pages[-1].end - pages[0].start
        footer = _footer(column, name, nullable, rows, pages[0].start, size, None)
        metadata = pq.read_metadata(
            pa.BufferReader(b"".join((b"PAR1", footer, struct.pack("<I", len(footer)), b"PAR1")))
        )
        table = pq.ParquetFile(pa.BufferReader(source), metadata=metadata, pre_buffer=False).read(use_threads=False)
    else:
        head = bytes(view[dictionary.start : dictionary.end])
        body = view[pages[0].start : pages[-1].end]
        footer = _footer(column, name, nullable, rows, 4 + len(head), len(head) + len(body), 4)
        window = b"".join((b"PAR1", head, body, footer, struct.pack("<I", len(footer)), b"PAR1"))
        table = pq.read_table(pa.BufferReader(window), use_threads=False)
    if table.num_columns != 1 or table.num_rows != rows:
        raise ValueError("window decoded to the wrong shape")
    array = table.column(0).combine_chunks()
    if array.type != field.type:
        raise ValueError(f"window decoded as {array.type}, not {field.type}")
    return array


def _native_decode(
    source: pa.Buffer,
    column: pq.ColumnChunkMetaData,
    dictionary: _Page | None,
    pages: list[_Page],
    optional: bool,
    threads: int,
    on_piece: Callable[[pa.Array], None] | None = None,
) -> list[pa.Array] | None:
    """The chunk decoded in one pass by Halo's gigatoken extension (``_decode_string_pages``: pages decompressed and
    their values copied into one buffer on its threads), where it loads and the chunk's pages are v1 pages of PLAIN
    values or of indices into a PLAIN dictionary, snappy-compressed or not; ``None`` otherwise, or where it declines
    (a null, invalid UTF-8, offsets past int32). It decodes on ``threads`` threads, as the windows would. Given
    ``on_piece``, the chunk decodes in :func:`decode_pieces` runs of whole pages, in order, each run's array passed to
    ``on_piece`` as soon as it is decoded, so a consumer works on it while the next decodes."""
    codec = {"UNCOMPRESSED": 0, "SNAPPY": 1}.get(column.compression)
    decode = getattr(native_extension(), "_decode_string_pages", None)
    if codec is None or decode is None:
        return None
    specs = []
    if dictionary is not None:
        if dictionary.encoding not in (0, 2) or dictionary.uncompressed < 0 or dictionary.values < 0:  # PLAIN values
            return None
        specs.append(
            (0, dictionary.payload, dictionary.end - dictionary.payload, dictionary.uncompressed, dictionary.values)
        )
    for page in pages:
        if page.kind != _PAGE_DATA or page.uncompressed < 0 or (optional and page.level_encoding != 3):
            return None
        if page.encoding == 0:
            kind = 1
        elif page.encoding in _DICTIONARY_ENCODINGS and dictionary is not None:
            kind = 2
        else:
            return None
        specs.append((kind, page.payload, page.end - page.payload, page.uncompressed, page.rows))
    data = np.frombuffer(source, np.uint8)
    runs = [specs] if on_piece is None else _page_runs(specs, decode_pieces())
    arrays = []
    for run in runs:
        built = decode(data, np.array(run, np.int64).ravel(), codec, optional, threads)
        if built is None:
            return None
        offsets, values = built
        arrays.append(pa.StringArray.from_buffers(len(offsets) - 1, pa.py_buffer(offsets), pa.py_buffer(values)))
        if on_piece is not None:
            on_piece(arrays[-1])
    return arrays


def decode_pieces() -> int:
    """How many runs of pages a column chunk decodes in for a consumer that takes it piece by piece
    (``HALO_DECODE_PIECES``, default 1): more pieces start the consumer sooner and pay more per-call overhead."""
    return max(1, env_int("HALO_DECODE_PIECES", 1))


def _page_runs(specs: list[tuple[int, int, int, int, int]], count: int) -> list[list[tuple[int, int, int, int, int]]]:
    """``specs``' data pages cut into at most ``count`` contiguous runs of about equal compressed bytes, each run led
    by the dictionary page (``specs[0]`` where its kind is 0) only if one of its pages reads the dictionary."""
    dictionary = [specs[0]] if specs and specs[0][0] == 0 else []
    pages = specs[len(dictionary) :]
    total = sum(spec[2] for spec in pages)
    runs: list[list[tuple[int, int, int, int, int]]] = [[]]
    done = 0
    for spec in pages:
        if runs[-1] and done * count >= total * len(runs):
            runs.append([])
        runs[-1].append(spec)
        done += spec[2]
    return [dictionary + run if any(spec[0] == 2 for spec in run) else run for run in runs]


def _concatenate(arrays: list[pa.Array], pool: ThreadPoolExecutor) -> pa.Array | None:
    """``arrays``, null-free string arrays, as one array whose values are copied on ``pool``'s threads; ``None`` where
    the column holds a null or overflows 32-bit offsets, which pyarrow's single-threaded concatenation then handles."""
    if any(array.null_count for array in arrays):
        return None
    offsets = [
        np.frombuffer(array.buffers()[1], np.int32)[array.offset : array.offset + len(array) + 1]
        if len(array)
        else np.zeros(1, np.int32)
        for array in arrays
    ]
    starts = np.cumsum([0, *(int(bounds[-1]) - int(bounds[0]) for bounds in offsets)])
    if starts[-1] > np.iinfo(np.int32).max:
        return None
    rows = np.cumsum([0, *(len(array) for array in arrays)])
    values = np.empty(int(starts[-1]), np.uint8)
    joined = np.zeros(int(rows[-1]) + 1, np.int32)

    def copy(index: int) -> None:
        bounds, start = offsets[index], int(starts[index])
        if starts[index + 1] > start:
            source = np.frombuffer(arrays[index].buffers()[2], np.uint8)
            values[start : int(starts[index + 1])] = source[bounds[0] : bounds[-1]]
        joined[rows[index] + 1 : rows[index + 1] + 1] = bounds[1:] - bounds[0] + start

    list(pool.map(copy, range(len(arrays))))
    return pa.StringArray.from_buffers(int(rows[-1]), pa.py_buffer(joined), pa.py_buffer(values))


def read_string_column_in_windows(
    source: pa.Buffer,
    parquet: pq.ParquetFile,
    row_group: int,
    column_index: int,
    threads: int,
    window_rows: int = 4096,
    on_piece: Callable[[pa.Array], None] | None = None,
) -> pa.ChunkedArray:
    """Column ``column_index`` of ``row_group``, a flat string column, decoded in windows of ``window_rows`` rows or
    more on ``threads`` threads and concatenated in order: the column pyarrow's own reader would return, as one chunk
    where it holds no null. Where the extension decodes the chunk, each of its pieces goes to ``on_piece`` as it is
    decoded (see :func:`_native_decode`) and is one chunk of the result."""
    view = memoryview(source).cast("B")  # pyarrow buffers export signed bytes; the parser needs 0-255
    meta = parquet.metadata
    column = meta.row_group(row_group).column(column_index)
    leaf = parquet.schema.column(column_index)
    if "." in column.path_in_schema or column.path_in_schema not in parquet.schema_arrow.names:
        raise ValueError("not a top-level column")
    field = parquet.schema_arrow.field(column.path_in_schema)
    if (
        field.type != pa.string()
        or column.physical_type != "BYTE_ARRAY"
        or leaf.max_repetition_level != 0
        or leaf.max_definition_level > 1
        or column.compression not in _CODECS
        or any(encoding not in _ENCODINGS for encoding in column.encodings)
    ):
        raise ValueError("not a flat string column")
    dictionary, pages = _pages(view, column)
    optional = leaf.max_definition_level == 1
    if (arrays := _native_decode(source, column, dictionary, pages, optional, threads, on_piece)) is not None:
        return pa.chunked_array(arrays, type=field.type)
    # A whole number of rounds of the threads, each window ending at the first page boundary past its share of rows:
    # windows of one round finish together, and fewer windows each pay less of their footer and reader.
    count = threads * max(1, column.num_values // (window_rows * threads))
    windows, current, rows = [], [], 0
    for page in pages:
        current.append(page)
        rows += page.rows
        if rows * count >= column.num_values * (len(windows) + 1):
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    name = column.path_in_schema.encode()
    nullable = leaf.max_definition_level == 1

    def decode(window: list[_Page]) -> pa.Array:
        return _decode_window(source, view, column, name, nullable, dictionary, window, field)

    with ThreadPoolExecutor(max_workers=max(1, min(threads, len(windows)))) as pool:
        arrays = list(pool.map(decode, windows))
        if sum(len(array) for array in arrays) != column.num_values:
            raise ValueError("windows decoded to the wrong number of rows")
        joined = _concatenate(arrays, pool)
    return pa.chunked_array([joined] if joined is not None else arrays, type=field.type)
